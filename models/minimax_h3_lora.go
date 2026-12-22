package models

import (
	"fmt"
	"regexp"
	"sort"
	"strconv"
	"strings"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/nn"
	"github.com/sushvibez/light/ops"
	"github.com/sushvibez/light/safetensors"
	"github.com/sushvibez/light/tensor"
)

// LoRAs for MiniMax-H3's DiT, in the layouts they ship in (key names and
// shapes read from the files' headers, 2026-12-03):
//   - the original module names, bare (larryvrh/MiniMax-H3-Turbo-Lora) or
//     under "diffusion_model." with .alpha (Pika-Labs/Pika-H3-Flex-Turbo-LoRA,
//     ai-toolkit): blocks.N.attn.qkv_proj (q, k, v rows in thirds),
//     attn.out_proj, mlp.fc1 (gate rows first, diffusers' order swapped),
//     mlp.fc2, adaln_proj.linear, token_refiner.blocks.N.*, final_layer.*,
//     the patch / condition / timestep projections;
//   - diffusers names (transformer_blocks.N.attn.to_q, ff.net.0.proj, ...),
//     with or without "transformer." / "transformer_ref.", and musubi-tuner's
//     "lora_unet_" spellings;
//   - pi-H3 adapters (Lakonik/pi-H3, the VAE-decoded ones): LoRAs in diffusers
//     names next to whole replacement weights for the AdaLN projections, the
//     final norm and the output heads; see h3PiAdapter.
//
// The mapping is the one of diffusers' MiniMaxH3LoraLoaderMixin
// (_convert_non_diffusers_minimax_h3_lora_to_diffusers, Apache-2.0). A key
// this does not know is an error: no part of an adapter is skipped.

// MiniMaxH3LoRA is a parsed MiniMax-H3 adapter.
type MiniMaxH3LoRA struct {
	*FluxLoRA
	Meta map[string]string // the file's safetensors metadata
	// Ref: the file's keys name transformer_ref (ref2va).
	Ref     bool
	pi      *h3PiAdapter
	anyflow h3AnyFlowAdapter
}

// Pi reports a pi-H3 adapter, which needs a MiniMaxH3PiBase and strength 1.
func (a *MiniMaxH3LoRA) Pi() bool { return a.pi != nil }

// LoadMiniMaxH3LoRA reads a MiniMax-H3 adapter (safetensors).
func LoadMiniMaxH3LoRA(path string) (*MiniMaxH3LoRA, error) {
	ts, meta, err := safetensors.LoadFiles([]string{path}, device.CPU())
	if err != nil {
		return nil, err
	}
	return ParseMiniMaxH3LoRA(ts, meta)
}

var (
	minimaxH3Arch = loraArch{"MiniMax-H3", h3KohyaToDotted, h3LoRATargets}

	reH3Block = regexp.MustCompile(`^(transformer_blocks|blocks|token_refiner\.refiner_blocks|token_refiner\.blocks)\.(\d+)\.(.+)$`)

	h3LoRATop = map[string]string{
		"proj_in": "proj_in", "audio_proj_in": "audio_proj_in", "context_embedder": "context_embedder",
		"time_embedder.linear_1": "time_embedder.linear_1", "time_embedder.linear_2": "time_embedder.linear_2",
		"norm_out.linear": "norm_out.linear", "proj_out": "proj_out", "audio_proj_out": "audio_proj_out",
		"video_patch_proj": "proj_in", "audio_patch_proj": "audio_proj_in", "condition_proj": "context_embedder",
		"time_embedder.proj_in": "time_embedder.linear_1", "time_embedder.proj_out": "time_embedder.linear_2",
		"final_layer.adaln_proj.linear": "norm_out.linear", "final_layer.video_out": "proj_out", "final_layer.audio_out": "audio_proj_out",
	}
	h3KohyaTop = kohyaTop(keySet(h3LoRATop))

	reH3BlockU = regexp.MustCompile(`^(token_refiner_refiner_blocks|token_refiner_blocks|transformer_blocks|blocks)_(\d+)_(.+)$`)
)

func h3KohyaToDotted(m string) string {
	if sm := reH3BlockU.FindStringSubmatch(m); sm != nil {
		p := strings.Replace(sm[1], "token_refiner_", "token_refiner.", 1)
		rest := strings.NewReplacer("attn_to_out_0", "attn.to_out.0", "attn_", "attn.", "mlp_fc", "mlp.fc",
			"ff_net_0_proj", "ff.net.0.proj", "ff_net_2", "ff.net.2", "adaln_proj_linear", "adaln_proj.linear").Replace(sm[3])
		return p + "." + sm[2] + "." + rest
	}
	if d, ok := h3KohyaTop[m]; ok {
		return d
	}
	return m
}

func h3LoRATargets(mod string) ([]string, []int) {
	sm := reH3Block.FindStringSubmatch(mod)
	if sm == nil {
		if d, ok := h3LoRATop[mod]; ok {
			return []string{d}, nil
		}
		return nil, nil
	}
	refiner := strings.HasPrefix(sm[1], "token_refiner")
	p := "transformer_blocks." + sm[2] + "."
	if refiner {
		p = "token_refiner.refiner_blocks." + sm[2] + "."
	}
	switch r := sm[3]; r {
	case "attn.qkv_proj":
		return []string{p + "attn.to_q", p + "attn.to_k", p + "attn.to_v"}, []int{-1}
	case "attn.out_proj":
		return []string{p + "attn.to_out.0"}, nil
	case "mlp.fc1": // [gate; value]
		return []string{p + "ff.gate", p + "ff.up"}, []int{-4}
	case "ff.net.0.proj": // diffusers' SwiGLU: [value; gate]
		return []string{p + "ff.up", p + "ff.gate"}, []int{-4}
	case "mlp.fc2":
		return []string{p + "ff.net.2"}, nil
	case "attn.to_q", "attn.to_k", "attn.to_v", "attn.to_out.0", "ff.net.2":
		return []string{p + r}, nil
	case "adaln_proj.linear":
		if !refiner {
			return []string{p + r}, nil
		}
	}
	return nil, nil
}

// ParseMiniMaxH3LoRA groups a MiniMax-H3 adapter's tensors by module; meta
// is the file's metadata.
func ParseMiniMaxH3LoRA(ts map[string]*tensor.Tensor, meta map[string]string) (*MiniMaxH3LoRA, error) {
	ad := &MiniMaxH3LoRA{Meta: meta}
	in := make(map[string]*tensor.Tensor, len(ts))
	alphas := false
	for k, v := range ts {
		switch {
		case strings.HasPrefix(k, "dwd_") || strings.Contains(k, ".dwd_"):
			return nil, fmt.Errorf("lora: %s: a pi-H3 DWD adapter predicts pixels with a refiner of its own, which Light does not have; use the pi_h3_*_adapter without dwd, decoded by the VAE", k)
		case strings.HasSuffix(k, ".default.weight") && strings.Contains(k, "qkv_proj"):
			return nil, fmt.Errorf("lora: %s: DiffSynth's per-head interleaved qkv is not supported", k)
		}
		if n, ok := strings.CutPrefix(k, "transformer_ref."); ok {
			k, ad.Ref = n, true
		}
		alphas = alphas || strings.HasSuffix(k, ".alpha")
		in[k] = v
	}
	af, err := takeH3AnyFlow(in)
	if err != nil {
		return nil, err
	}
	ad.anyflow = af
	pi, err := takeH3Pi(in)
	if err != nil {
		return nil, err
	}
	ad.pi = pi
	if ad.FluxLoRA, err = parseLoRA(in, meta, minimaxH3Arch); err != nil {
		return nil, err
	}
	if n := len(ad.Skipped); n > 0 {
		return nil, fmt.Errorf("lora: %d keys are not MiniMax-H3 LoRA weights, such as %s", n, ad.Skipped[0])
	}
	if s := meta["alpha"]; s != "" && !alphas {
		// One network alpha for the file (lightx2v's), as diffusers reads it.
		if v, err := strconv.ParseFloat(s, 64); err == nil {
			for _, m := range ad.Modules {
				m.Alpha = v
			}
		}
	}
	return ad, nil
}

// h3PiAdapter is the part of a pi-H3 adapter that replaces weights: the
// AdaLN projections over the rank-8 timestep coordinates of the AdaLN-pruned
// checkpoint (multimodalart/MiniMax-H3-Pruned), which the adapters were
// trained on, the final norm and both output heads. The LoRAs it comes with
// apply to the released checkpoint as to the pruned one: the pruning changed
// nothing but the AdaLN path, and an adapter replaces all of that except two
// constants, a MiniMaxH3PiBase. (LakonLab's load_lakonlab_adapter and
// MiniMaxH3Pruned* modules, Hansheng Chen, Apache-2.0.)
type h3PiAdapter struct {
	ada map[int]*tensor.Tensor // block → (18 · hidden, rank)
	top map[string]*tensor.Tensor
}

var (
	reH3PiAda = regexp.MustCompile(`^transformer_blocks\.(\d+)\.adaln_proj\.linear\.weight$`)
	h3PiTop   = []string{"norm_out.linear.weight", "norm_out.linear.bias", "norm_out.norm.weight",
		"proj_out.weight", "proj_out.bias", "audio_proj_out.weight", "audio_proj_out.bias"}
)

// takeH3Pi moves a pi-H3 adapter's replacement weights out of ts; nil when
// it has none.
func takeH3Pi(ts map[string]*tensor.Tensor) (*h3PiAdapter, error) {
	pi := &h3PiAdapter{ada: map[int]*tensor.Tensor{}, top: map[string]*tensor.Tensor{}}
	for k, v := range ts {
		if sm := reH3PiAda.FindStringSubmatch(strings.TrimPrefix(k, "transformer.")); sm != nil {
			i, err := strconv.Atoi(sm[1])
			if err != nil || v.Rank() != 2 {
				return nil, fmt.Errorf("lora: %s %v", k, v.Shape())
			}
			pi.ada[i] = v
			delete(ts, k)
		}
	}
	for _, n := range h3PiTop {
		for _, k := range []string{n, "transformer." + n} {
			if v := ts[k]; v != nil {
				pi.top[n] = v
				delete(ts, k)
			}
		}
	}
	if len(pi.ada) == 0 && len(pi.top) == 0 {
		return nil, nil
	}
	for _, n := range h3PiTop {
		if pi.top[n] == nil {
			return nil, fmt.Errorf("lora: a pi-H3 adapter without %s", n)
		}
	}
	return pi, nil
}

// MiniMaxH3PiBase holds the two constants of the AdaLN-pruned checkpoint a
// pi-H3 adapter is read with: the timestep coordinates, a table over t in
// [0, 1] interpolated linearly, and each block's AdaLN bias (folded_bias).
type MiniMaxH3PiBase struct {
	table []float32 // (steps + 1, rank)
	rank  int
	bias  []*tensor.Tensor // per block (18 · hidden) F32
}

// LoadMiniMaxH3PiBase reads them from a safetensors file under the pruned
// checkpoint's names (time_embedder.table, transformer_blocks.N.adaln_proj
// .folded_bias): h3/transformer/pi-h3.safetensors of nihui-szyl/h3-ncnn, or
// any shards of the checkpoint that have all of them.
func LoadMiniMaxH3PiBase(paths ...string) (*MiniMaxH3PiBase, error) {
	ts, _, err := safetensors.LoadFiles(paths, device.CPU())
	if err != nil {
		return nil, err
	}
	get := func(n string) (*tensor.Tensor, error) {
		t := ts[n]
		if t == nil {
			return nil, fmt.Errorf("pi-H3 base weights: missing %s", n)
		}
		return ops.Cast(t, dtype.F32)
	}
	tab, err := get("time_embedder.table")
	if err != nil {
		return nil, err
	}
	if tab.Rank() != 2 || tab.Dim(0) < 2 {
		return nil, fmt.Errorf("pi-H3 base weights: time_embedder.table %v", tab.Shape())
	}
	b := &MiniMaxH3PiBase{table: tensor.MustSlice[float32](tab), rank: tab.Dim(1)}
	for i := 0; ts[fmt.Sprintf("transformer_blocks.%d.adaln_proj.folded_bias", i)] != nil; i++ {
		t, err := get(fmt.Sprintf("transformer_blocks.%d.adaln_proj.folded_bias", i))
		if err != nil {
			return nil, err
		}
		b.bias = append(b.bias, t)
	}
	return b, nil
}

// coords are the (T, rank) coordinates of timesteps ts (1 clean):
// MiniMaxH3PrunedTimeEmbedder, torch.lerp between the table's neighbours.
func (b *MiniMaxH3PiBase) coords(ts []float32) (*tensor.Tensor, error) {
	steps := len(b.table)/b.rank - 1
	out := make([]float32, len(ts)*b.rank)
	for i, t := range ts {
		p := min(max(t, 0), 1) * float32(steps)
		lo := min(int(p), steps-1)
		w := p - float32(lo)
		for j := range b.rank {
			s, e := b.table[lo*b.rank+j], b.table[(lo+1)*b.rank+j]
			if w < 0.5 {
				out[i*b.rank+j] = s + w*(e-s)
			} else {
				out[i*b.rank+j] = e - (e-s)*(1-w)
			}
		}
	}
	return tensor.New(out, []int{len(ts), b.rank}, device.CPU())
}

// h3Pi is an applied pi-H3 adapter: the AdaLN projections on the host, the
// final modulation on the device, and the modules it replaced.
type h3Pi struct {
	base    *MiniMaxH3PiBase
	ada     []*tensor.Tensor // per block (rank, 18 · hidden) F32: the weight transposed
	out     *nn.Linear       // rank → 2 · hidden
	norm    *nn.RMSNorm
	po, apo *nn.Linear
}

func (m *MiniMaxH3Transformer) newPi(a *h3PiAdapter, base *MiniMaxH3PiBase) (*h3Pi, error) {
	c, dev := m.Cfg, m.ProjIn.W.Device()
	if base == nil {
		return nil, fmt.Errorf("lora: a pi-H3 adapter needs the pruned checkpoint's timestep table and AdaLN biases (MiniMaxH3PiBase)")
	}
	if len(base.bias) != c.NumLayers || len(a.ada) != c.NumLayers {
		return nil, fmt.Errorf("lora: pi-H3 adapter of %d blocks, base weights of %d, for a model of %d", len(a.ada), len(base.bias), c.NumLayers)
	}
	p := &h3Pi{base: base, norm: m.NormOut, po: m.ProjOut, apo: m.AudioProjOut}
	for i := range c.NumLayers {
		w := a.ada[i]
		if w == nil || w.Dim(0) != 18*c.Hidden || w.Dim(1) != base.rank || base.bias[i].NumElements() != 18*c.Hidden {
			return nil, fmt.Errorf("lora: pi-H3 AdaLN projection of block %d does not fit (want %d x %d)", i, 18*c.Hidden, base.rank)
		}
		w, err := ops.Cast(w, dtype.F32)
		if err == nil {
			w, err = w.Transpose(0, 1)
		}
		if err == nil {
			w, err = w.Contiguous()
		}
		if err != nil {
			return nil, err
		}
		p.ada = append(p.ada, w)
	}
	var err error
	lin := func(name string, in, out int) (l *nn.Linear) {
		if err != nil {
			return nil
		}
		if l, err = nn.NewLinearPlaceholder(in, out, true, dev); err == nil {
			err = wanLinear(l, a.top, name, dev, dtype.F32, false, false, false)
		}
		return l
	}
	p.out = lin("norm_out.linear", base.rank, 2*c.Hidden)
	po := lin("proj_out", c.Hidden, c.PatchDim())
	apo := lin("audio_proj_out", c.Hidden, c.AudioChannels)
	if err != nil {
		return nil, fmt.Errorf("lora: pi-H3: %w", err)
	}
	norm, err := nn.NewRMSNormWithDType(c.Hidden, c.FinalNormEps, dtype.F32, dev)
	if err == nil {
		err = copyExactCastKeep(norm.Weight, a.top, "norm_out.norm.weight")
	}
	if err != nil {
		return nil, fmt.Errorf("lora: pi-H3: %w", err)
	}
	m.NormOut, m.ProjOut, m.AudioProjOut = norm, po, apo
	return p, nil
}

// adaRows is block i's AdaLN projection (T, 18 · hidden) on the host.
func (p *h3Pi) adaRows(i int, ts []float32) (*tensor.Tensor, error) {
	c, err := p.base.coords(ts)
	if err != nil {
		return nil, err
	}
	y, err := ops.MatMul(c, p.ada[i])
	if err != nil {
		return nil, err
	}
	return ops.Add(y, p.base.bias[i])
}

// normOut is the final modulation (T, 2 · hidden): shift, scale.
func (p *h3Pi) normOut(ts []float32) (*tensor.Tensor, error) {
	c, err := p.base.coords(ts)
	if err == nil {
		c, err = c.To(p.out.W.Device())
	}
	if err != nil {
		return nil, err
	}
	return p.out.Forward(c)
}

// loraLinears names the block's linears under p as the adapters' modules
// map to them (nil ones too).
func (b *h3Block) loraLinears(p string) map[string]*nn.Linear {
	return map[string]*nn.Linear{p + "attn.to_q": b.Attn.Q, p + "attn.to_k": b.Attn.K, p + "attn.to_v": b.Attn.V,
		p + "attn.to_out.0": b.Attn.Out, p + "ff.up": b.FF.Up, p + "ff.gate": b.FF.Gate, p + "ff.net.2": b.FF.Down}
}

const h3AdaSuffix = "adaln_proj.linear"

func h3BlockPrefix(i int) string { return "transformer_blocks." + strconv.Itoa(i) + "." }

// topLoRALinears are the linears outside the streamed blocks.
func (m *MiniMaxH3Transformer) topLoRALinears() map[string]*nn.Linear {
	ls := map[string]*nn.Linear{"proj_in": m.ProjIn, "audio_proj_in": m.AudioProjIn, "context_embedder": m.ContextEmbedder,
		"time_embedder.linear_1": m.Time1, "time_embedder.linear_2": m.Time2, "norm_out.linear": m.NormOutLin,
		"proj_out": m.ProjOut, "audio_proj_out": m.AudioProjOut}
	for i, b := range m.Refiner {
		for n, l := range b.loraLinears("token_refiner.refiner_blocks." + strconv.Itoa(i) + ".") {
			ls[n] = l
		}
	}
	return ls
}

// blockLoRALinears are block i's linears that are loaded: without the AdaLN
// projection under HostAdaLN, whose adapter PrecomputeAdaLN applies.
func blockLoRALinears(i int, b *h3Block) map[string]*nn.Linear {
	ls := b.loraLinears(h3BlockPrefix(i))
	if b.AdaLN != nil {
		ls[h3BlockPrefix(i)+h3AdaSuffix] = b.AdaLN
	}
	return ls
}

// ApplyLoRA adds ad at strength (1 = as trained; the file's alpha / rank
// folds in) as a side path on the linears it adapts (nn.LoRA), whatever the
// base weight's format; nothing is merged. Streamed blocks take it as they
// are built, the AdaLN projections under HostAdaLN where their rows are
// computed (PrecomputeAdaLN, again after this). Layers stored at 16 or 8
// bits get BF16 factors, which the fused CUDA path runs. A pi-H3 adapter
// needs base (nil otherwise) and strength 1 and replaces the AdaLN
// projections, so it does not go with an adapter on those. Modules the
// model lacks are an error.
func (m *MiniMaxH3Transformer) ApplyLoRA(ad *MiniMaxH3LoRA, strength float32, base *MiniMaxH3PiBase) error {
	known := map[string]bool{}
	for n := range m.topLoRALinears() {
		known[n] = true
	}
	for i := range m.Cfg.NumLayers {
		for n := range (&h3Block{}).loraLinears(h3BlockPrefix(i)) {
			known[n] = true
		}
		known[h3BlockPrefix(i)+h3AdaSuffix] = true
	}
	if err := ad.missingIn(func(n string) bool { return known[n] }, fmt.Sprintf("%d blocks, %d refiner blocks", m.Cfg.NumLayers, m.Cfg.NumRefiner)); err != nil {
		return err
	}
	replaced := m.pi != nil || ad.Pi()
	for _, u := range append([]h3LoRAUse{{ad, strength}}, m.loras...) {
		if n := u.ad.adaptsReplaced(); replaced && n != "" {
			return fmt.Errorf("lora: pi-H3 replaces %s, which another adapter changes", n)
		}
	}
	for n, mod := range ad.Modules {
		if strings.HasSuffix(n, h3AdaSuffix) && mod.A.Dim(1) != m.Cfg.TimeDim {
			return fmt.Errorf("lora: %s reads %d inputs, not %d: it was trained on an AdaLN-pruned checkpoint, which Light does not load", n, mod.A.Dim(1), m.Cfg.TimeDim)
		}
	}
	if ad.AnyFlow() || m.anyflow != nil {
		switch {
		case ad.AnyFlow() && m.anyflow != nil:
			return fmt.Errorf("lora: two AnyFlow adapters set the same output heads")
		case replaced:
			return fmt.Errorf("lora: AnyFlow and pi-H3 both replace the output heads")
		}
		for _, u := range append([]h3LoRAUse{{ad, strength}}, m.loras...) {
			if u.ad.Modules["proj_out"] != nil || u.ad.Modules["audio_proj_out"] != nil {
				return fmt.Errorf("lora: AnyFlow sets the output heads, which another adapter changes")
			}
		}
	}
	if ad.Pi() {
		switch {
		case m.pi != nil:
			return fmt.Errorf("lora: two pi-H3 adapters replace the same weights")
		case strength != 1:
			return fmt.Errorf("lora: a pi-H3 adapter replaces weights and runs at strength 1 only (got %g)", strength)
		}
	}
	// Layers that stay loaded; on an error everything added is taken back.
	old := m.loras
	m.loras = append(old[:len(old):len(old)], h3LoRAUse{ad, strength})
	err := m.applyLoaded(m.loras[len(old):])
	if err == nil && ad.Pi() {
		m.pi, err = m.newPi(ad.pi, base)
	}
	if err == nil && ad.AnyFlow() {
		m.anyflow, err = m.newAnyFlow(ad.anyflow, strength)
	}
	if err != nil {
		m.loras = old
		m.eachLoadedLoRA(func(ls map[string]*nn.Linear) error { clearLoRAs(ls); return nil })
		if rerr := m.applyLoaded(old); rerr != nil {
			return fmt.Errorf("%w (restoring the previous LoRAs: %v)", err, rerr)
		}
		return err
	}
	m.loraChanged()
	return nil
}

// adaptsReplaced is a module of ad that a pi-H3 adapter replaces ("": none).
func (a *MiniMaxH3LoRA) adaptsReplaced() string {
	var hit []string
	for n := range a.Modules {
		if strings.HasSuffix(n, h3AdaSuffix) || n == "norm_out.linear" || n == "proj_out" || n == "audio_proj_out" || strings.HasPrefix(n, "time_embedder.") {
			hit = append(hit, n)
		}
	}
	if len(hit) == 0 {
		return ""
	}
	sort.Strings(hit)
	return hit[0]
}

type h3LoRAUse struct {
	ad       *MiniMaxH3LoRA
	strength float32
}

func (m *MiniMaxH3Transformer) eachLoadedLoRA(f func(map[string]*nn.Linear) error) error {
	if err := f(m.topLoRALinears()); err != nil {
		return err
	}
	for i, b := range m.Blocks {
		if err := f(blockLoRALinears(i, b)); err != nil {
			return err
		}
	}
	return nil
}

func (m *MiniMaxH3Transformer) applyLoaded(uses []h3LoRAUse) error {
	return m.eachLoadedLoRA(func(ls map[string]*nn.Linear) error { return applyH3LoRAs(uses, ls) })
}

// applyH3LoRAs adds uses to lins, each on its layer's device.
func applyH3LoRAs(uses []h3LoRAUse, lins map[string]*nn.Linear) error {
	for _, u := range uses {
		if err := applyLoRAWith(u.ad.FluxLoRA, u.strength, lins, func(l *nn.Linear, a, b *tensor.Tensor, scale float64) (*nn.LoRA, error) {
			if !l.WeightIsF32() && a.Dim(0)%2 == 0 && a.Dim(1)%2 == 0 { // 16-bit matmuls read pairs
				return nn.NewLoRA16(a, b, scale, l.WeightDevice())
			}
			return nn.NewLoRA(a, b, scale, l.WeightDevice())
		}); err != nil {
			return err
		}
	}
	return nil
}

// loraChanged drops what was computed with the previous adapters.
func (m *MiniMaxH3Transformer) loraChanged() {
	m.ClearAdaLN()
	m.DropBuffers() // sized for the adapters
	if m.stream != nil {
		m.stream.cache.Clear()
	}
}

// ClearLoRAs removes every adapter ApplyLoRA added.
func (m *MiniMaxH3Transformer) ClearLoRAs() {
	_ = m.eachLoadedLoRA(func(ls map[string]*nn.Linear) error { clearLoRAs(ls); return nil })
	if p := m.pi; p != nil {
		m.NormOut, m.ProjOut, m.AudioProjOut, m.pi = p.norm, p.po, p.apo, nil
	}
	m.loras, m.anyflow = nil, nil
	m.loraChanged()
}
