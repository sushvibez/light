package models

import (
	"fmt"
	"runtime"
	"sort"
	"strings"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/nn"
	"github.com/sushvibez/light/ops"
	"github.com/sushvibez/light/safetensors"
	"github.com/sushvibez/light/tensor"
)

// LoadMiniMaxH3Transformer loads a diffusers MiniMaxH3Transformer3DModel (or
// MiniMaxH3ImageTransformer2DModel) folder on dev. The checkpoint's F32 modules (patch projections, timestep
// MLP, output heads) stay F32; under nn.WithWeightStorage16 the rest keep
// 16-bit storage (BF16 compute on CUDA under the Mixed scope).
func LoadMiniMaxH3Transformer(dir string, dev device.Device) (*MiniMaxH3Transformer, error) {
	return LoadMiniMaxH3TransformerOpts(dir, dev, MiniMaxH3TransformerLoadOptions{})
}

// MiniMaxH3TransformerLoadOptions fit the 33B DiT into less device memory.
type MiniMaxH3TransformerLoadOptions struct {
	// KeepFP8 keeps a weight-only FP8 checkpoint's linears at 8 bits
	// (widened inside each matmul, as WanTransformerLoadOptions.KeepFP8).
	KeepFP8 bool
	// Stream builds the blocks from the checkpoint per forward pass: the
	// first Resident stay loaded, the rest are uploaded Slots at a time
	// (default 2; the next loading while one runs) and dropped after use.
	Stream   bool
	Resident int
	Slots    int
	// HostAdaLN leaves the blocks' AdaLN projections (time_embed_dim →
	// 18 · hidden each, ~13B parameters in all) off the device: the
	// modulation rows of a whole step schedule are computed once on the
	// CPU from the checkpoint (PrecomputeAdaLN) and kept on the host; each
	// block uploads its few rows per step.
	HostAdaLN bool
}

// h3Builders are the loader's constructors for one weight placement; the
// first error sticks in *err.
type h3Builders struct {
	cfg   MiniMaxH3Config
	hf    map[string]*tensor.Tensor
	dev   device.Device
	wdt   dtype.DType
	mixed bool
	keep8 bool
	drop  bool // free each tensor from hf once loaded (nothing streams from it)
	err   *error
}

func (b h3Builders) lin(name string, in, out int, bias, f32 bool) *nn.Linear {
	if *b.err != nil {
		return nil
	}
	l, err := nn.NewLinearPlaceholder(in, out, bias, b.dev)
	if err != nil {
		*b.err = err
		return nil
	}
	w, mx := b.wdt, b.mixed
	if f32 {
		w, mx = dtype.F32, false
	}
	if err := wanLinear(l, b.hf, name, b.dev, w, mx, b.keep8 && !f32, b.drop); err != nil {
		*b.err = fmt.Errorf("minimax-h3 %s: %w", name, err)
	}
	return l
}

func (b h3Builders) rms(name string, n int, eps float64) *nn.RMSNorm {
	if *b.err != nil {
		return nil
	}
	r, err := nn.NewRMSNormWithDType(n, eps, dtype.F32, b.dev)
	if err == nil {
		err = copyExactCastKeep(r.Weight, b.hf, name)
	}
	if err != nil {
		*b.err = fmt.Errorf("minimax-h3 %s: %w", name, err)
	}
	return r
}

// splitFF is b over the hidden and gate halves of ff.net.0.proj (2·ffn, D),
// as p.up and p.gate, each with the fused weight's FP8 scale when it has
// one. hf itself is only read: the streamed blocks' background loads and
// PrecomputeAdaLN share it, and the copied halves go with the block.
func (b h3Builders) splitFF(p string) h3Builders {
	if *b.err != nil {
		return b
	}
	w, ok := b.hf[p+".net.0.proj.weight"]
	if !ok {
		*b.err = fmt.Errorf("minimax-h3: missing %s.net.0.proj.weight", p)
		return b
	}
	halves := map[string]*tensor.Tensor{}
	F := w.Dim(0) / 2
	for i, n := range []string{".up", ".gate"} {
		h, err := w.Narrow(0, i*F, F)
		if err == nil {
			h, err = h.Contiguous()
		}
		if err != nil {
			*b.err = err
			return b
		}
		halves[p+n+".weight"] = h
		if nvfp4Module(b.hf, p+".net.0.proj") { // scales by row, one global scale
			s := b.hf[p+".net.0.proj.weight_scale"]
			if s, err = s.Narrow(0, i*F, F); err == nil {
				s, err = s.Contiguous()
			}
			if err != nil {
				*b.err = err
				return b
			}
			halves[p+n+".weight_scale"], halves[p+n+".weight_scale_2"] = s, b.hf[p+".net.0.proj.weight_scale_2"]
			continue
		}
		// A weight-only FP8 checkpoint's per-tensor scale holds for both
		// halves.
		for _, sk := range []string{".weight_scale", ".scale_weight"} {
			if sc, ok := b.hf[p+".net.0.proj"+sk]; ok {
				halves[p+n+sk] = sc
			}
		}
	}
	if b.drop {
		for _, sk := range []string{".weight", ".weight_scale", ".scale_weight", ".weight_scale_2"} {
			delete(b.hf, p+".net.0.proj"+sk)
		}
	}
	b.hf = halves
	return b
}

// block builds block p, with its AdaLN projection when adaln.
func (b h3Builders) block(p string, adaln bool) *h3Block {
	cfg := b.cfg
	D, inner := cfg.Hidden, cfg.NumHeads*cfg.HeadDim
	ff := b.splitFF(p + ".ff")
	blk := &h3Block{
		Norm1: b.rms(p+".norm1.weight", D, cfg.NormEps),
		Norm2: b.rms(p+".norm2.weight", D, cfg.NormEps),
		Attn: h3Attn{
			Q: b.lin(p+".attn.to_q", D, inner, false, false), K: b.lin(p+".attn.to_k", D, inner, false, false),
			V: b.lin(p+".attn.to_v", D, inner, false, false), Out: b.lin(p+".attn.to_out.0", inner, D, false, false),
			NormQ: b.rms(p+".attn.norm_q.weight", cfg.HeadDim, cfg.QKNormEps),
			NormK: b.rms(p+".attn.norm_k.weight", cfg.HeadDim, cfg.QKNormEps),
		},
		FF: h3FF{Up: ff.lin(p+".ff.up", D, cfg.FFNDim, false, false), Gate: ff.lin(p+".ff.gate", D, cfg.FFNDim, false, false),
			Down: b.lin(p+".ff.net.2", cfg.FFNDim, D, false, false)},
	}
	if adaln {
		blk.AdaLN = b.lin(p+".adaln_proj.linear", cfg.TimeDim, 6*minimaxH3Mods*D, true, false)
	}
	return blk
}

// LoadMiniMaxH3TransformerOpts is LoadMiniMaxH3Transformer with options.
func LoadMiniMaxH3TransformerOpts(dir string, dev device.Device, o MiniMaxH3TransformerLoadOptions) (*MiniMaxH3Transformer, error) {
	cfg, err := ReadMiniMaxH3Config(dir)
	if err != nil {
		return nil, err
	}
	hf, err := loadCheckpointTensors(dir)
	if err != nil {
		return nil, err
	}
	m := &MiniMaxH3Transformer{Cfg: cfg}
	D := cfg.Hidden
	wdt, mixed := nn.WeightStorage(D)
	m.mixed = mixed && wdt != dtype.F32
	resident := cfg.NumLayers
	if o.Stream {
		resident = max(0, min(o.Resident, cfg.NumLayers))
	}
	stream := resident < cfg.NumLayers
	var lerr error
	b := h3Builders{cfg: cfg, hf: hf, dev: dev, wdt: wdt, mixed: mixed, keep8: o.KeepFP8,
		drop: !stream && !o.HostAdaLN, err: &lerr} // streaming / host AdaLN read hf later
	m.ProjIn = b.lin("proj_in", cfg.PatchDim(), D, true, true)
	if !cfg.Image() {
		m.AudioProjIn = b.lin("audio_proj_in", cfg.AudioChannels, D, true, true)
	}
	m.ContextEmbedder = b.lin("context_embedder", cfg.TextDim, D, true, false)
	m.Time1 = b.lin("time_embedder.linear_1", cfg.FreqDim, cfg.TimeHidden, true, true)
	m.Time2 = b.lin("time_embedder.linear_2", cfg.TimeHidden, cfg.TimeDim, true, true)
	for i := range cfg.NumRefiner {
		m.Refiner = append(m.Refiner, b.block(fmt.Sprintf("token_refiner.refiner_blocks.%d", i), false))
	}
	m.RefinerNorm = b.rms("token_refiner.final_norm.weight", D, cfg.FinalNormEps)
	for i := range resident {
		m.Blocks = append(m.Blocks, b.block(fmt.Sprintf("transformer_blocks.%d", i), !o.HostAdaLN))
	}
	m.NormOut = b.rms("norm_out.norm.weight", D, cfg.FinalNormEps)
	m.NormOutLin = b.lin("norm_out.linear", cfg.TimeDim, 2*D, true, false)
	if cfg.Image() {
		for i := range cfg.StepHeads {
			m.StepHeads = append(m.StepHeads, b.lin(fmt.Sprintf("pdd_proj_out.%d", i), D, cfg.PatchDim(), true, true))
		}
	} else {
		m.ProjOut = b.lin("proj_out", D, cfg.PatchDim(), true, true)
		m.AudioProjOut = b.lin("audio_proj_out", D, cfg.AudioChannels, true, true)
	}
	if lerr != nil {
		return nil, lerr
	}
	if o.HostAdaLN {
		for i := range cfg.NumLayers {
			if _, ok := hf[fmt.Sprintf("transformer_blocks.%d.adaln_proj.linear.weight", i)]; !ok {
				return nil, fmt.Errorf("minimax-h3: missing transformer_blocks.%d.adaln_proj.linear.weight", i)
			}
		}
		m.hostAda = &h3HostAdaLN{hf: hf, wdt: wdt, tables: map[string][]*tensor.Tensor{}}
	}
	if stream {
		slots := o.Slots
		if slots <= 0 {
			slots = 2
		}
		m.stream = &h3Stream{first: resident}
		// The streamed blocks' bytes, read from the files ahead of use
		// (streamReader; nil: built over the mapped pages).
		sr, err := newStreamReader(dir, dev, seqFrom(resident, cfg.NumLayers), func(i int, all map[string]safetensors.Extent) []string {
			return h3BlockTensors(all, i, !o.HostAdaLN)
		}, slots)
		if err != nil {
			return nil, fmt.Errorf("minimax-h3: %w", err)
		}
		if sr != nil {
			m.stream.reader = sr
			runtime.AddCleanup(m, func(sr *streamReader) { sr.close() }, sr)
		}
		if m.stream.cache, err = nn.NewExpertCache(slots, func(i int) (*h3Block, error) {
			var berr error
			sb := b
			sb.drop, sb.err = false, &berr
			if sr != nil {
				ts, done, err := sr.take(i)
				if err != nil {
					return nil, fmt.Errorf("minimax-h3 block %d: %w", i, err)
				}
				defer done()
				sb.hf = ts
			}
			blk := sb.block(fmt.Sprintf("transformer_blocks.%d", i), !o.HostAdaLN)
			if berr != nil {
				return nil, fmt.Errorf("minimax-h3 block %d: %w", i, berr)
			}
			if err := applyH3LoRAs(m.loras, blockLoRALinears(i, blk)); err != nil {
				return nil, fmt.Errorf("minimax-h3 block %d: %w", i, err)
			}
			return blk, nil
		}); err != nil {
			return nil, err
		}
		if _, err := m.stream.cache.Get(resident); err != nil { // checks names and shapes now
			return nil, err
		}
	}
	return m, nil
}

// h3Stream builds blocks first.. per forward pass.
type h3Stream struct {
	first  int
	cache  *nn.ExpertCache[*h3Block]
	reader *streamReader // nil: blocks built over the mapped checkpoint
}

// h3BlockTensors lists block i's tensors in all (its AdaLN projection only
// when adaln).
func h3BlockTensors(all map[string]safetensors.Extent, i int, adaln bool) []string {
	p := h3BlockPrefix(i)
	var out []string
	for n := range all {
		if strings.HasPrefix(n, p) && (adaln || !strings.HasPrefix(n, p+"adaln_proj.")) {
			out = append(out, n)
		}
	}
	sort.Strings(out)
	return out
}

// StreamRead reports how the streamed blocks are read ("" when they are
// built over the mapped checkpoint: not streamed, or LIGHT_STREAM_READ=off).
func (m *MiniMaxH3Transformer) StreamRead() string {
	if m.stream == nil || m.stream.reader == nil {
		return ""
	}
	return m.stream.reader.Mode().String()
}

// h3HostAdaLN holds the blocks' AdaLN modulation rows, per distinct
// timestep set, on the host (MiniMaxH3TransformerLoadOptions.HostAdaLN).
type h3HostAdaLN struct {
	hf     map[string]*tensor.Tensor
	wdt    dtype.DType
	tables map[string][]*tensor.Tensor // timestep-set key → per block (T, 18·D) F32 on the CPU
}

// H3TimestepKey names a timestep set in AdaLNRows.
func H3TimestepKey(ts []float32) string { return fmt.Sprint(ts) }

// HostAdaLN reports whether the AdaLN rows come from PrecomputeAdaLN.
func (m *MiniMaxH3Transformer) HostAdaLN() bool { return m.hostAda != nil }

// Streamed reports whether blocks are streamed and how many stay resident.
func (m *MiniMaxH3Transformer) Streamed() (bool, int) {
	if m.stream == nil {
		return false, len(m.Blocks)
	}
	return true, m.stream.first
}

// PrecomputeAdaLN computes on the CPU every block's AdaLN modulation rows
// for each timestep set of a schedule (one per step, as the layouts passed
// to Forward will carry them) and keeps them on the host. Each block's
// projection is read from the checkpoint once and applied to all the sets
// in one matmul, then freed. With HostAdaLN, Forward needs the rows of its
// layout's timesteps. Sets already computed are skipped.
func (m *MiniMaxH3Transformer) PrecomputeAdaLN(sets [][]float32) error {
	h := m.hostAda
	if h == nil {
		return fmt.Errorf("minimax-h3: PrecomputeAdaLN needs a transformer loaded with HostAdaLN")
	}
	if m.pi != nil {
		return nil // pi-H3's projections are small: adaProj computes the rows
	}
	var todo [][]float32
	seen := map[string]bool{}
	for _, s := range sets {
		k := H3TimestepKey(s)
		if _, ok := h.tables[k]; ok || seen[k] || len(s) == 0 {
			continue
		}
		seen[k] = true
		todo = append(todo, s)
	}
	if len(todo) == 0 {
		return nil
	}
	cfg := m.Cfg
	cpu := device.CPU()
	var all []float32
	for _, s := range todo {
		all = append(all, s...)
	}
	// SiLU(time MLP) of every set's timesteps, where the MLP lives, then
	// to the host.
	p, err := wanTimestepEmbedding(all, cfg.FreqDim, m.Time1.W.Device())
	if err != nil {
		return err
	}
	temb, err := mlpSiLU(m.Time1, m.Time2, p)
	if err != nil {
		return err
	}
	stemb, err := ops.SiLU(temb)
	if err != nil {
		return err
	}
	if stemb, err = stemb.To(cpu); err != nil {
		return err
	}
	per := make([][]*tensor.Tensor, len(todo))
	for i := range cfg.NumLayers {
		var lerr error
		b := h3Builders{cfg: cfg, hf: h.hf, dev: cpu, wdt: h.wdt, err: &lerr}
		l := b.lin(fmt.Sprintf("transformer_blocks.%d.adaln_proj.linear", i), cfg.TimeDim, 6*minimaxH3Mods*cfg.Hidden, true, false)
		if lerr != nil {
			return lerr
		}
		if err := applyH3LoRAs(m.loras, map[string]*nn.Linear{h3BlockPrefix(i) + h3AdaSuffix: l}); err != nil {
			return err
		}
		proj, err := l.Forward(stemb) // (sum of the set sizes, 18·D)
		if err != nil {
			return err
		}
		if proj, err = ops.Cast(proj, dtype.F32); err != nil {
			return err
		}
		at := 0
		for j, s := range todo {
			t, err := proj.Narrow(0, at, len(s))
			if err == nil {
				t, err = t.Contiguous()
			}
			if err != nil {
				return err
			}
			per[j] = append(per[j], t)
			at += len(s)
		}
	}
	for j, s := range todo {
		h.tables[H3TimestepKey(s)] = per[j]
	}
	return nil
}

// ClearAdaLN drops the precomputed rows.
func (m *MiniMaxH3Transformer) ClearAdaLN() {
	if m.hostAda != nil {
		m.hostAda.tables = map[string][]*tensor.Tensor{}
	}
}

// adaProj is block i's AdaLN projection (T, 18·D) for the layout's
// timesteps: its linear on stemb, or the precomputed host rows uploaded.
func (m *MiniMaxH3Transformer) adaProj(i int, b *h3Block, stemb *tensor.Tensor, l *MiniMaxH3Layout) (*tensor.Tensor, error) {
	if m.pi != nil {
		t, err := m.pi.adaRows(i, l.Timesteps)
		if err != nil {
			return nil, err
		}
		return t.To(stemb.Device())
	}
	if m.hostAda == nil {
		return b.AdaLN.Forward(stemb)
	}
	t, ok := m.hostAda.tables[H3TimestepKey(l.Timesteps)]
	if !ok {
		return nil, fmt.Errorf("minimax-h3: no AdaLN rows for timesteps %v (PrecomputeAdaLN the schedule first)", l.Timesteps)
	}
	return t[i].To(stemb.Device())
}

// eachBlock calls f on every block in order: the resident ones, then the
// streamed ones as they arrive (the first already uploading meanwhile).
func (m *MiniMaxH3Transformer) eachBlock(f func(i int, b *h3Block) error) error {
	s := m.stream
	if s != nil {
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

// AdaLNRows is the table PrecomputeAdaLN fills (nil without HostAdaLN), to
// hand to the next load of the same checkpoint with SetAdaLNRows.
func (m *MiniMaxH3Transformer) AdaLNRows() map[string][]*tensor.Tensor {
	if m.hostAda == nil {
		return nil
	}
	return m.hostAda.tables
}

// SetAdaLNRows takes the rows an earlier load computed.
func (m *MiniMaxH3Transformer) SetAdaLNRows(rows map[string][]*tensor.Tensor) {
	if m.hostAda != nil {
		m.hostAda.tables = rows
	}
}
