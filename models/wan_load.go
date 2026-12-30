package models

import (
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"regexp"
	"runtime"
	"slices"
	"sort"
	"strconv"
	"strings"
	"sync/atomic"
	"time"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/nn"
	"github.com/sushvibez/light/ops"
	"github.com/sushvibez/light/pth"
	"github.com/sushvibez/light/safetensors"
	"github.com/sushvibez/light/storage"
	"github.com/sushvibez/light/tensor"
)

// WanTransformerLoadOptions adjust LoadWanTransformerOpts.
type WanTransformerLoadOptions struct {
	// KeepFP8 keeps a weight-only FP8 folder's linears at 8 bits
	// (F8E4M3 times a per-tensor weight_scale, widened inside each matmul:
	// nn.Linear.F8WeightOnly; BF16 GEMMs on CUDA under 16-bit storage).
	// Without it FP8 weights are widened at load.
	KeepFP8 bool
	// Stream builds the blocks from the checkpoint per forward pass instead
	// of holding them all: the first Resident blocks stay loaded, the rest
	// are uploaded in order, Slots at a time (the next ones loading in the
	// background while one runs), and dropped after use. Device memory is
	// the resident blocks plus Slots streamed ones; each forward re-reads
	// the streamed blocks from host memory (the mapped files).
	Stream   bool
	Resident int // with Stream: blocks kept loaded (0: none)
	Slots    int // with Stream: streamed blocks held at once (default 2)
	// ConfigDir holds the config.json when the checkpoint is a single
	// .safetensors file (the Wan repo's own layout, e.g. ComfyUI's
	// wan2.2_t2v_high_noise_14B_fp8_scaled.safetensors).
	ConfigDir string
	// Config, when set, is the configuration instead of a config.json
	// (diffusers' names; defaults filled in).
	Config *WanConfig
	// HostCast, with Stream and 16-bit storage, narrows the streamed
	// blocks' F32 checkpoint weights to the storage dtype once at load,
	// into host memory (pinned on CUDA when it can be had): each forward
	// then uploads 16-bit bytes from RAM instead of re-reading (from disk,
	// when the page cache cannot hold the F32 files) and narrowing them.
	// Costs the streamed blocks' 16-bit size in host RAM; the results are
	// the same bit for bit.
	HostCast bool
	// LoRAs adapt the DiT (WanLoRA): merged into F32 weights, a side
	// path on dev for 16-bit and FP8 ones.
	LoRAs []WanLoRA
}

// wanBlockStream builds blocks first.. of a streamed model on demand.
type wanBlockStream struct {
	hf     map[string]*tensor.Tensor
	dev    device.Device
	wdt    dtype.DType // 16-bit storage dtype at load time (F32: none)
	mixed  bool
	keep8  bool
	first  int              // the first streamed block
	tables []*tensor.Tensor // the streamed blocks' scale_shift_tables (resident: small)
	cache  *nn.ExpertCache[*wanDiTBlock]
	// loadTime is the nanoseconds spent building streamed blocks;
	// castBytes the host memory HostCast holds.
	loadTime  atomic.Int64
	castBytes int64
}

// WanStreamStats are a streamed transformer's counters since it loaded.
type WanStreamStats struct {
	Loads     int64         // blocks built
	Wait      time.Duration // forward passes waiting for blocks (loads not hidden behind compute)
	Load      time.Duration // building blocks (on the loader goroutines)
	CastBytes int64         // host memory of HostCast's 16-bit copies
}

// StreamStats reports the block stream's counters (zero when not streamed).
func (m *WanTransformer) StreamStats() WanStreamStats {
	s := m.stream
	if s == nil {
		return WanStreamStats{}
	}
	return WanStreamStats{Loads: s.cache.Loads, Wait: s.cache.Wait, Load: time.Duration(s.loadTime.Load()), CastBytes: s.castBytes}
}

// Streamed reports whether blocks are streamed per forward pass, and how
// many of them stay resident.
func (m *WanTransformer) Streamed() (bool, int) {
	if m.stream == nil {
		return false, len(m.Blocks)
	}
	return true, m.stream.first
}

// blockTable is block i's scale_shift_table, resident or streamed.
func (m *WanTransformer) blockTable(i int) *tensor.Tensor {
	if i < len(m.Blocks) {
		return m.Blocks[i].Table
	}
	return m.stream.tables[i-m.stream.first]
}

// eachBlock calls f on every block in order: the resident ones, then the
// streamed ones as they arrive (the first of them already uploading while
// the resident blocks run).
func (m *WanTransformer) eachBlock(f func(i int, b *wanDiTBlock) error) error {
	s := m.stream
	if s != nil && s.first < m.Cfg.NumLayers {
		s.cache.Prefetch(seqFrom(s.first, min(m.Cfg.NumLayers, s.first+s.cache.Slots)))
	}
	for i, b := range m.Blocks {
		if err := f(i, b); err != nil {
			return err
		}
	}
	if s == nil {
		return nil
	}
	return s.cache.Each(seqFrom(s.first, m.Cfg.NumLayers), f)
}

func seqFrom(a, b int) []int {
	out := make([]int, 0, b-a)
	for i := a; i < b; i++ {
		out = append(out, i)
	}
	return out
}

// fp8ScaleOf is the per-tensor scale of FP8 weight name in hf (1 when it
// has none), leaving hf as it is.
func fp8ScaleOf(hf map[string]*tensor.Tensor, name string) (float32, error) {
	base := strings.TrimSuffix(name, ".weight")
	for _, k := range []string{base + ".weight_scale", base + ".scale_weight"} {
		s, ok := hf[k]
		if !ok {
			continue
		}
		if s.NumElements() != 1 {
			return 0, fmt.Errorf("%s has %d elements; only per-tensor FP8 scales are supported", k, s.NumElements())
		}
		s32, err := ops.Cast(s, dtype.F32)
		if err != nil {
			return 0, err
		}
		if s32, err = s32.Contiguous(); err != nil {
			return 0, err
		}
		return tensor.MustSlice[float32](s32)[0], nil
	}
	return 1, nil
}

// wanLinear fills placeholder linear l from hf's name.weight / name.bias:
// an F8E4M3 weight stays 8-bit with keep8 (F8WeightOnly, its scale), else
// it is widened (times its scale); other weights are stored at wdt (F32
// for an odd input width), computing mixed when mixed and 16-bit. The bias
// is F32. drop removes the tensors from hf afterwards.
func wanLinear(l *nn.Linear, hf map[string]*tensor.Tensor, name string, dev device.Device, wdt dtype.DType, mixed, keep8, drop bool) error {
	src, ok := hf[name+".weight"]
	if !ok {
		return fmt.Errorf("missing tensor %q", name+".weight")
	}
	if src.Rank() != 2 {
		return fmt.Errorf("%s.weight: rank %d, want 2", name, src.Rank())
	}
	if nvfp4Module(hf, name) {
		w, err := nvfp4MatrixOf(hf, name)
		if err != nil {
			return err
		}
		if w, err = w.To(dev); err != nil {
			return err
		}
		if err := l.SetNVFP4(w); err != nil {
			return fmt.Errorf("%s: %w", name, err)
		}
		l.Mixed16, src = mixed, nil
	} else if src.DType() == dtype.U8 {
		return fmt.Errorf("%s: 4-bit codes without weight_scale and weight_scale_2", name)
	}
	if src != nil && wdt != dtype.F32 && src.Dim(1)%2 != 0 {
		wdt = dtype.F32
	}
	if src != nil && src.DType() == dtype.F8E4M3 {
		sc, err := fp8ScaleOf(hf, name+".weight")
		if err != nil {
			return err
		}
		if keep8 {
			w, err := src.To(dev)
			if err != nil {
				return err
			}
			if err := l.SetWeight(w); err != nil {
				return fmt.Errorf("%s: %w", name, err)
			}
			l.F8WeightOnly, l.WScale, l.Mixed16 = true, sc, mixed
			src = nil
		} else {
			if src, err = ops.Cast(src, dtype.F32); err != nil {
				return err
			}
			if sc != 1 {
				if src, err = ops.Affine(src, float64(sc), 0); err != nil {
					return err
				}
			}
		}
	}
	if src != nil {
		w, err := tensor.Empty(wdt, src.Shape().Dims(), dev)
		if err != nil {
			return err
		}
		if err := l.SetWeight(w); err != nil {
			return fmt.Errorf("%s: %w", name, err)
		}
		tmp := map[string]*tensor.Tensor{name + ".weight": src}
		if err := copyExactCastKeep(l.W, tmp, name+".weight"); err != nil {
			return err
		}
		l.Mixed16 = mixed && wdt != dtype.F32
	}
	if l.B != nil {
		if err := copyExactCastKeep(l.B, hf, name+".bias"); err != nil {
			return err
		}
	}
	if drop {
		base := name + ".weight"
		for _, k := range []string{base, name + ".bias", name + ".weight_scale", name + ".scale_weight", name + ".weight_scale_2"} {
			delete(hf, k)
		}
	}
	return nil
}

// loadWanBlock fills block i from hf (lin and cp load one tensor each).
func loadWanBlock(b *wanDiTBlock, i int, lin func(*nn.Linear, string), cp func(*tensor.Tensor, string), table bool) {
	p := fmt.Sprintf("blocks.%d.", i)
	attn := func(a *wanAttention, q string) {
		lin(a.Q, q+".to_q")
		lin(a.K, q+".to_k")
		lin(a.V, q+".to_v")
		lin(a.Out, q+".to_out.0")
		cp(a.NormQ.Weight, q+".norm_q.weight")
		cp(a.NormK.Weight, q+".norm_k.weight")
	}
	attn(&b.Attn1, p+"attn1")
	attn(&b.Attn2, p+"attn2")
	if b.Norm2W != nil {
		cp(b.Norm2W, p+"norm2.weight")
		cp(b.Norm2B, p+"norm2.bias")
	}
	lin(b.FF1, p+"ffn.net.0.proj")
	lin(b.FF2, p+"ffn.net.2")
	if table {
		cp(b.Table, p+"scale_shift_table")
	}
}

// ReadWanConfig reads <dir>/config.json with diffusers' defaults.
func ReadWanConfig(dir string) (WanConfig, error) {
	raw, err := os.ReadFile(filepath.Join(dir, "config.json"))
	if err != nil {
		return WanConfig{}, err
	}
	cfg := WanConfig{PatchSize: []int{1, 2, 2}, InChannels: 16, FreqDim: 256, Eps: 1e-6, CrossAttnNorm: true}
	if err := json.Unmarshal(raw, &cfg); err != nil {
		return WanConfig{}, fmt.Errorf("wan config: %w", err)
	}
	return cfg, wanDefaults(&cfg)
}

// WanBlockBytes is the device size of one DiT block's weights at wbytes
// bytes a weight (BF16 2, FP8 1), biases and norms at F32.
func (c WanConfig) WanBlockBytes(wbytes int) int64 {
	D, Fd := int64(c.inner()), int64(c.FFNDim)
	w := 8*D*D + 2*D*Fd
	f32 := 8*D + Fd + D + 4*D + 6*D + 2*D // biases, norms, table
	return w*int64(wbytes) + 4*f32
}

// NumLayers is the number of DiT blocks.
func (m *WanTransformer) NumLayers() int { return m.Cfg.NumLayers }

// wanOriginalRenames maps the Wan repo's checkpoint names to diffusers'
// (diffusers' convert_wan_transformer_to_diffusers, in its order; norm2 and
// norm3 swap: the cross-attention LayerNorm is norm3 there).
var wanOriginalRenames = [][2]string{
	{"time_embedding.0", "condition_embedder.time_embedder.linear_1"},
	{"time_embedding.2", "condition_embedder.time_embedder.linear_2"},
	{"text_embedding.0", "condition_embedder.text_embedder.linear_1"},
	{"text_embedding.2", "condition_embedder.text_embedder.linear_2"},
	{"time_projection.1", "condition_embedder.time_proj"},
	{"cross_attn", "attn2"},
	{"self_attn", "attn1"},
	{".o.", ".to_out.0."},
	{".q.", ".to_q."},
	{".k.", ".to_k."},
	{".v.", ".to_v."},
	{"head.modulation", "scale_shift_table"},
	{"head.head", "proj_out"},
	{"modulation", "scale_shift_table"},
	{"ffn.0", "ffn.net.0.proj"},
	{"ffn.2", "ffn.net.2"},
	{"norm2", "norm__placeholder"},
	{"norm3", "norm2"},
	{"norm__placeholder", "norm3"},
}

// wanFromOriginal renames a checkpoint in the Wan repo's layout (an
// optional model.diffusion_model. or model. prefix, self_attn / cross_attn, head.head)
// to diffusers' names, dropping ComfyUI's scaled_fp8 marker and the FP8
// input scales (weight-only FP8 here). Diffusers-named checkpoints are left
// as they are.
func wanFromOriginal(hf map[string]*tensor.Tensor) map[string]*tensor.Tensor {
	orig := false
	for k := range hf {
		if strings.HasPrefix(k, "model.diffusion_model.") || strings.HasPrefix(k, "head.head.") || strings.Contains(k, ".self_attn.") {
			orig = true
			break
		}
	}
	if !orig {
		return hf
	}
	// Matrix-Game 4.0 saves the wrapper's state dict: every name under model.
	bare := true
	for k := range hf {
		if !strings.HasPrefix(k, "model.") || strings.HasPrefix(k, "model.diffusion_model.") {
			bare = false
			break
		}
	}
	out := make(map[string]*tensor.Tensor, len(hf))
	for k, v := range hf {
		k = strings.TrimPrefix(k, "model.diffusion_model.")
		if bare {
			k = strings.TrimPrefix(k, "model.")
		}
		if k == "scaled_fp8" || strings.HasSuffix(k, ".scale_input") {
			continue
		}
		for _, r := range wanOriginalRenames {
			k = strings.ReplaceAll(k, r[0], r[1])
		}
		out[k] = v
	}
	return out
}

// loadWanPT reads a PyTorch checkpoint of a Wan DiT in the Wan repo's
// naming, as CausVid / Self-Forcing / StreamDiffusionV2 save them (model.pt):
// the state dict under "generator", "generator_ema" or "state_dict" (the
// first present, as StreamDiffusionV2's load_generator_state_dict picks it)
// or at the top level, with an optional "model." prefix.
func loadWanPT(path string) (map[string]*tensor.Tensor, error) {
	pf, err := pth.Open(path, "")
	if err != nil {
		return nil, err
	}
	defer pf.Close()
	names := pf.Names()
	prefix := ""
	for _, p := range []string{"generator.", "generator_ema.", "state_dict."} {
		if slices.ContainsFunc(names, func(n string) bool { return strings.HasPrefix(n, p) }) {
			prefix = p
			break
		}
	}
	out := map[string]*tensor.Tensor{}
	for _, n := range names {
		if !strings.HasPrefix(n, prefix) {
			continue
		}
		t, err := pf.Get(n, device.CPU())
		if err != nil {
			return nil, err
		}
		k := strings.TrimPrefix(n, prefix)
		if !strings.HasPrefix(k, "model.diffusion_model.") {
			k = strings.TrimPrefix(k, "model.")
		}
		out[k] = t
	}
	if len(out) == 0 {
		return nil, fmt.Errorf("wan: no tensors in %s", path)
	}
	return out, nil
}

// wanCheckpoint is the tensors of a transformer folder or single
// safetensors file, under diffusers' names, and its config (single files:
// from configDir).
func wanCheckpoint(path, configDir string, given *WanConfig) (map[string]*tensor.Tensor, WanConfig, error) {
	cdir := path
	var hf map[string]*tensor.Tensor
	var err error
	if st, serr := os.Stat(path); serr == nil && !st.IsDir() {
		if configDir == "" && given == nil {
			return nil, WanConfig{}, fmt.Errorf("wan: %s is a single checkpoint file: its config.json folder is needed", path)
		}
		cdir = configDir
		if l := strings.ToLower(path); strings.HasSuffix(l, ".pt") || strings.HasSuffix(l, ".pth") {
			hf, err = loadWanPT(path)
		} else {
			hf, _, err = safetensors.LoadFiles([]string{path}, device.CPU())
		}
	} else {
		hf, err = loadCheckpointTensors(path)
	}
	if err != nil {
		return nil, WanConfig{}, err
	}
	var cfg WanConfig
	if given != nil {
		cfg = *given
		err = wanDefaults(&cfg)
	} else {
		cfg, err = ReadWanConfig(cdir)
	}
	if err != nil {
		return nil, WanConfig{}, err
	}
	return wanFromOriginal(hf), cfg, nil
}

// LoadWanTransformerOpts is LoadWanTransformer with options; dir may be a
// single .safetensors file in diffusers' or the Wan repo's naming (with
// o.ConfigDir).
func LoadWanTransformerOpts(dir string, dev device.Device, o WanTransformerLoadOptions) (*WanTransformer, error) {
	hf, cfg, err := wanCheckpoint(dir, o.ConfigDir, o.Config)
	if err != nil {
		return nil, err
	}
	wdt, mixed := nn.WeightStorage(cfg.inner())
	var side map[string]*nn.LoRA
	if wdt == dtype.F32 && !o.KeepFP8 {
		err = mergeWanLoRAs(hf, o.LoRAs, dev)
	} else {
		side, err = wanSideLoRAs(hf, o.LoRAs, dev)
	}
	if err != nil {
		return nil, err
	}
	resident := cfg.NumLayers
	if o.Stream {
		resident = max(0, min(o.Resident, cfg.NumLayers))
	}
	m, err := newWanTransformer(cfg, dev, false, resident)
	if err != nil {
		return nil, err
	}
	// The Conv3d patch embeddings (D, C, pt, ph, pw) are matmuls over patches.
	for _, k := range []string{"patch_embedding.weight", "patch_short.weight", "patch_mid.weight", "patch_long.weight"} {
		if w, ok := hf[k]; ok && w.Rank() > 2 {
			if hf[k], err = w.Reshape(w.Dim(0), w.NumElements()/w.Dim(0)); err != nil {
				return nil, err
			}
		}
	}
	if t, ok := hf["norm_out.scale_shift_table"]; ok { // Helios' name
		hf["scale_shift_table"] = t
	}
	stream := o.Stream && resident < cfg.NumLayers
	var lerr error
	cp := func(dst *tensor.Tensor, name string) {
		if lerr == nil {
			lerr = copyExactCastKeep(dst, hf, name)
			if !stream {
				delete(hf, name)
			}
		}
	}
	lin := func(l *nn.Linear, name string) {
		if lerr == nil {
			lerr = wanLinear(l, hf, name, dev, wdt, mixed, o.KeepFP8, !stream)
			l.LoRA = side[name+".weight"]
		}
	}
	lin(m.PatchEmbed, "patch_embedding")
	if cfg.HistoryPatches {
		lin(m.PatchShort, "patch_short")
		lin(m.PatchMid, "patch_mid")
		lin(m.PatchLong, "patch_long")
	}
	lin(m.TimeL1, "condition_embedder.time_embedder.linear_1")
	lin(m.TimeL2, "condition_embedder.time_embedder.linear_2")
	lin(m.TimeProj, "condition_embedder.time_proj")
	lin(m.TextL1, "condition_embedder.text_embedder.linear_1")
	lin(m.TextL2, "condition_embedder.text_embedder.linear_2")
	cp(m.OutTable, "scale_shift_table")
	lin(m.ProjOut, "proj_out")
	if cfg.InjectSampleInfo {
		cp(m.FPSEmbed, "fps_embedding.weight")
		lin(m.FPSL1, "fps_projection.net.0.proj")
		lin(m.FPSL2, "fps_projection.net.2")
	}
	for i, b := range m.Blocks {
		loadWanBlock(b, i, lin, cp, true)
	}
	if lerr != nil {
		return nil, fmt.Errorf("LoadWanTransformer: %w", lerr)
	}
	if stream {
		if err := m.streamBlocks(hf, side, dev, wdt, mixed, o); err != nil {
			return nil, err
		}
	}
	return m, nil
}

// streamBlocks sets blocks len(m.Blocks).. up to be built from hf per
// forward pass.
func (m *WanTransformer) streamBlocks(hf map[string]*tensor.Tensor, side map[string]*nn.LoRA, dev device.Device, wdt dtype.DType, mixed bool, o WanTransformerLoadOptions) error {
	slots := o.Slots
	if slots <= 0 {
		slots = 2
	}
	s := &wanBlockStream{hf: hf, dev: dev, wdt: wdt, mixed: mixed, keep8: o.KeepFP8, first: len(m.Blocks)}
	D := m.Cfg.inner()
	for i := s.first; i < m.Cfg.NumLayers; i++ {
		t, err := tensor.Zeros(dtype.F32, []int{1, 6, D}, dev)
		if err != nil {
			return err
		}
		if err := copyExactCastKeep(t, hf, fmt.Sprintf("blocks.%d.scale_shift_table", i)); err != nil {
			return err
		}
		s.tables = append(s.tables, t)
	}
	var err error
	if o.HostCast && wdt != dtype.F32 {
		var free func()
		if s.castBytes, free, err = castStreamedHost(hf, s.first, wdt, dev); err != nil {
			return err
		}
		if free != nil { // the pinned buffer goes with the stream (and the model)
			runtime.AddCleanup(s, func(f func()) { f() }, free)
		}
		if s.castBytes > 0 {
			runtime.GC() // the casts' transients
		}
	}
	s.cache, err = nn.NewExpertCache(slots, func(i int) (*wanDiTBlock, error) {
		t0 := time.Now()
		defer func() { s.loadTime.Add(int64(time.Since(t0))) }()
		var berr error
		lin, rms, zeros := wanBuilders(D, m.Cfg.Eps, dev, false, &berr)
		b := newWanBlock(m.Cfg, lin, rms, zeros, s.tables[i-s.first])
		if berr != nil {
			return nil, berr
		}
		var lerr error
		loadWanBlock(b, i, func(l *nn.Linear, name string) {
			if lerr == nil {
				lerr = wanLinear(l, hf, name, dev, s.wdt, s.mixed, s.keep8, false)
				l.LoRA = side[name+".weight"]
			}
		}, func(dst *tensor.Tensor, name string) {
			if lerr == nil {
				lerr = copyExactCastKeep(dst, hf, name)
			}
		}, false)
		if lerr != nil {
			return nil, fmt.Errorf("wan block %d: %w", i, lerr)
		}
		return b, nil
	})
	if err != nil {
		return err
	}
	m.stream = s
	// Build the first streamed block now: it checks the names and shapes,
	// and the fused path reads its weights' dtypes.
	_, err = s.cache.Get(s.first)
	return err
}

// castStreamedHost replaces the F32 2-D weights of blocks first.. in hf by
// copies narrowed to wdt in one host buffer (pinned when dev is CUDA and
// the driver grants it), as wanLinear would narrow them per load; weights
// with an odd input width stay (wanLinear keeps those at F32). It returns
// the buffer's size and, for pinned memory, the function that frees it.
func castStreamedHost(hf map[string]*tensor.Tensor, first int, wdt dtype.DType, dev device.Device) (int64, func(), error) {
	var keys []string
	var total int
	for k, t := range hf {
		m := wanBlockKey.FindStringSubmatch(k)
		if m == nil || t.DType() != dtype.F32 || t.Rank() != 2 || t.Dim(1)%2 != 0 || !strings.HasSuffix(k, ".weight") {
			continue
		}
		if i, _ := strconv.Atoi(m[1]); i < first {
			continue
		}
		keys = append(keys, k)
		total += wdt.ByteSize(t.NumElements())
	}
	if total == 0 {
		return 0, nil, nil
	}
	sort.Strings(keys)
	var buf []byte
	var free func()
	if device.IsCUDA(dev) {
		if b, f, err := tensor.AllocPinnedHost(total); err == nil && len(b) == total {
			buf, free = b, f
		}
	}
	if buf == nil {
		buf = make([]byte, total)
	}
	off := 0
	for _, k := range keys {
		src := hf[k]
		c, err := ops.Cast(src, wdt)
		if err == nil {
			c, err = c.Contiguous()
		}
		if err != nil {
			if free != nil {
				free()
			}
			return 0, nil, fmt.Errorf("%s: %w", k, err)
		}
		n := wdt.ByteSize(src.NumElements())
		copy(buf[off:off+n], c.Storage().CPUBytes()[:n])
		t, err := tensor.FromStorage(storage.WrapCPU(wdt, src.NumElements(), buf[off:off+n:off+n]), src.Shape().Dims())
		if err != nil {
			if free != nil {
				free()
			}
			return 0, nil, fmt.Errorf("%s: %w", k, err)
		}
		hf[k] = t
		off += n
	}
	return int64(total), free, nil
}

var wanBlockKey = regexp.MustCompile(`^blocks\.(\d+)\.`)
