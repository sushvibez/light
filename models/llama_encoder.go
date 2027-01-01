package models

import (
	"fmt"
	"regexp"
	"runtime"
	"slices"
	"sort"
	"strconv"
	"strings"
	"sync"
	"sync/atomic"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/nn"
	"github.com/sushvibez/light/ops"
	"github.com/sushvibez/light/safetensors"
	"github.com/sushvibez/light/storage"
	"github.com/sushvibez/light/tensor"
)

// CausalLMOptions load a Llama-family checkpoint as a text encoder, for
// pipelines that read hidden states (HiddenStates) and never logits (FLUX.2:
// Qwen3 layers 9 / 18 / 27, Mistral layers 10 / 20 / 30; Z-Image: Qwen3's
// second-to-last; FLUX 3: Qwen3-VL's text layers 4, 8, ..., 32). The zero
// value is the plain causal LM.
type CausalLMOptions struct {
	// Layers > 0 loads only the first Layers decoder layers (clamped to the
	// checkpoint's) and no LM head: the deepest hidden state the caller
	// will ask for. The other layers' weights are never read. HiddenStates
	// gives the same values as the full model for layers <= Layers (the
	// final norm applies only to the checkpoint's last layer, so never to a
	// truncated model's last kept one).
	Layers int
	// Stream keeps no decoder layer on the device: HiddenStates builds each
	// layer from the checkpoint right before it runs (the next one uploaded
	// while the current one runs) and drops it after, so the device holds
	// about two layers' weights while encoding and none after. The token
	// embedding stays in host memory (rows gathered there and uploaded);
	// the final norm is resident. Weights are read from the checkpoint's
	// files (memory-mapped, or a safetensors host copy) on every call.
	Stream bool
	// StreamSlots is how many layers may be on the device at once (default
	// 2: the running one and the next).
	StreamSlots int
	// HostAlloc, streaming, holds the kept layers' weights (only those) in
	// one host buffer it allocates, filled at load: pinned memory makes each
	// upload one fast copy and no call reads the files again. An error
	// leaves them in the mapped files (Llama.StreamHostCopy reports it).
	HostAlloc func(n int) (buf []byte, free func(), err error)
}

func (o CausalLMOptions) enabled() bool { return o.Layers > 0 || o.Stream }

// LoadCausalLMFromHFOpts is LoadCausalLMFromHF with encoder options; they
// apply to the dense llama / mistral, qwen2 / qwen3, qwen3_vl (its text
// model, which a text-only forward runs with plain RoPE; the vision tower
// is never read) and mistral3 / ministral3 checkpoints (other families: an
// error unless o is the zero value).
func LoadCausalLMFromHFOpts(repo string, dev device.Device, weightDT dtype.DType, o CausalLMOptions) (*Llama, error) {
	if IsGGUF(repo) { // a quantized encoder file (WriteEncoderGGUF, or a llama.cpp GGUF)
		return loadLlamaGGUFOpts(repo, dev, o, true)
	}
	if !o.enabled() {
		return LoadCausalLMFromHF(repo, dev, weightDT)
	}
	mt, err := HFModelType(repo)
	if err != nil {
		return nil, err
	}
	switch mt {
	case "llama", "mistral":
		return loadLlama3Opts(repo, dev, weightDT, o)
	case "qwen2", "qwen2_5", "qwen3", "qwen3_vl", "qwen2_5_vl", "qwen2_5_vl_text":
		return loadQwen2Opts(repo, dev, weightDT, o)
	case "mistral3", "ministral3", "ministral":
		return loadMinistral(repo, dev, weightDT, o)
	}
	return nil, fmt.Errorf("LoadCausalLMFromHFOpts: encoder options are not supported for model_type %q (llama, mistral, qwen2, qwen3, qwen3_vl, qwen2_5_vl(_text), mistral3)", mt)
}

// decoderLayerKey matches a decoder layer's tensors under the prefixes the
// Llama-family loaders read (causal LM, bare base model, VLM text model).
var decoderLayerKey = regexp.MustCompile(`^(?:model\.|language_model\.|language_model\.model\.|model\.language_model\.)?layers\.(\d+)\.`)

// encoderPlan is how a loader applies CausalLMOptions.
type encoderPlan struct {
	o    CausalLMOptions
	full int // the checkpoint's layer count (0: options off)
}

// planEncoder trims hf and cfg for o before the loader builds the model:
// the tensors of layers >= the kept count and the LM head are dropped
// (never read), cfg loses the head and, streaming, keeps the embedding in
// host memory.
func planEncoder(cfg *LlamaConfig, hf map[string]*tensor.Tensor, o CausalLMOptions) (encoderPlan, error) {
	if !o.enabled() {
		return encoderPlan{}, nil
	}
	if cfg.NumExperts > 0 || cfg.HeadwiseGate || cfg.PostNorms || cfg.LayerNorm1P || cfg.ReLU2MLP || cfg.XIELUMLP || cfg.NormGroups > 1 {
		return encoderPlan{}, fmt.Errorf("encoder options: only dense Llama / Qwen / Mistral decoders")
	}
	p := encoderPlan{o: o, full: cfg.NumLayers}
	keep := cfg.NumLayers
	if o.Layers > 0 && o.Layers < keep {
		keep = o.Layers
	}
	// A trimmed converter output (make_flux2_encoder_fp8_real.py) holds only
	// its first layers; config.json keeps the real num_hidden_layers, so
	// the final norm still belongs to layer cfg.NumLayers alone.
	present := 0
	for k := range hf {
		if m := decoderLayerKey.FindStringSubmatch(k); m != nil {
			if i, _ := strconv.Atoi(m[1]); i+1 > present {
				present = i + 1
			}
		}
	}
	if present > 0 && present < keep {
		return encoderPlan{}, fmt.Errorf("encoder options: the checkpoint holds only its first %d of %d decoder layers (a trimmed conversion); %d are needed (convert again with --layers %d or --no-trim)",
			present, cfg.NumLayers, keep, keep)
	}
	for k := range hf {
		if m := decoderLayerKey.FindStringSubmatch(k); m != nil {
			if i, _ := strconv.Atoi(m[1]); i >= keep {
				delete(hf, k)
			}
			continue
		}
		if len(k) >= 8 && (k[:8] == "lm_head." || (len(k) > 23 && k[:23] == "language_model.lm_head.")) {
			delete(hf, k)
		}
	}
	cfg.NumLayers = keep
	cfg.HiddenOnly = true
	if o.Stream {
		if cfg.WeightDType != dtype.F32 && cfg.WeightDType != dtype.F16 {
			return encoderPlan{}, fmt.Errorf("encoder options: streaming needs an F32 model (16-bit weights through nn.WithWeightStorage16)")
		}
		cfg.HostEmbedding = true
	}
	return p, nil
}

// newLlama builds the model for the plan: no blocks when streaming.
func (p encoderPlan) newLlama(cfg LlamaConfig, dev device.Device) (*Llama, error) {
	if !p.o.Stream {
		m, err := NewLlama(cfg, dev)
		if err == nil && p.full > cfg.NumLayers {
			m.full = p.full
		}
		return m, err
	}
	kept := cfg.NumLayers
	cfg.NumLayers = 0
	m, err := NewLlama(cfg, dev)
	if err != nil {
		return nil, err
	}
	m.Cfg.NumLayers = kept
	m.full = p.full
	return m, nil
}

// beforeMap, streaming, takes the token embedding as stored when its dtype
// is the one the model holds (no host copy of the table; the mapping then
// skips it).
func (p encoderPlan) beforeMap(m *Llama, hf map[string]*tensor.Tensor, prefix string) {
	if !p.o.Stream {
		return
	}
	if src, ok := hf[prefix+"embed_tokens.weight"]; ok && device.IsCPU(src.Device()) && src.DType() == m.TokenEmb.Weight.DType() && src.Shape().Equal(m.TokenEmb.Weight.Shape()) {
		m.TokenEmb.Weight = src
	}
}

// finish attaches the stream: hf keeps the kept layers' tensors (and the
// scales of FP8 linears kept at 8 bits) for the per-call builds. dir, when
// it is the checkpoint's local folder, lets the layers' bytes be read
// ahead with large parallel reads (streamReader) rather than faulted in
// from the mapped files by each upload; "" keeps the mapped pages.
func (p encoderPlan) finish(m *Llama, hf map[string]*tensor.Tensor, prefix string, fp8 map[string]fp8Scale, dev device.Device, dir string) error {
	if !p.o.Stream {
		return nil
	}
	slots := p.o.StreamSlots
	if slots <= 0 {
		slots = 2
	}
	s := &llamaStream{hf: hf, prefix: prefix, fp8: fp8, dev: dev, slots: slots}
	s.dt16, s.mixed = nn.WeightStorage(2)
	if p.o.HostAlloc != nil {
		s.hostBytes, s.hostErr = hostCopyLayers(hf, prefix, p.o.HostAlloc)
	}
	m.stream = s
	if dir == "" || s.hostBytes > 0 {
		return nil
	}
	// Only the tensors the loader left as stored (same name, dtype and
	// shape in the file): anything it converted is built from hf as before.
	sr, err := newStreamReader(dir, dev, seqFrom(0, m.Cfg.NumLayers), func(i int, all map[string]safetensors.Extent) []string {
		lp := prefix + "layers." + strconv.Itoa(i) + "."
		var out []string
		for n, e := range all {
			if !strings.HasPrefix(n, lp) || !(strings.HasSuffix(n, ".weight") || strings.HasSuffix(n, ".bias")) {
				continue
			}
			if t, ok := hf[n]; ok && t.DType() == e.DType && slices.Equal(t.Shape().Dims(), e.Shape) {
				out = append(out, n)
			}
		}
		sort.Strings(out)
		return out
	}, slots)
	if err != nil || sr == nil {
		return err
	}
	sr.once = true // one pass per call: no read-ahead past the last layer
	s.reader = sr
	runtime.AddCleanup(m, func(sr *streamReader) { sr.close() }, sr)
	return nil
}

// hostCopyLayers moves the decoder layers' tensors of hf (names under
// prefix+"layers.") into one buffer from alloc, 64-byte aligned, copied on
// eight goroutines; hf then holds views of it. The buffer is freed once the
// last view is collected. It returns the bytes held.
func hostCopyLayers(hf map[string]*tensor.Tensor, prefix string, alloc func(int) ([]byte, func(), error)) (int64, error) {
	type item struct {
		name string
		src  []byte
		off  int
		t    *tensor.Tensor
	}
	var items []item
	total := 0
	for name, t := range hf {
		if !strings.HasPrefix(name, prefix+"layers.") || !device.IsCPU(t.Device()) {
			continue
		}
		c, err := t.Contiguous()
		if err != nil {
			return 0, err
		}
		n := t.DType().ByteSize(t.NumElements())
		b := c.Storage().RawCPUBytes()
		if len(b) < n {
			continue // a view; left mapped
		}
		items = append(items, item{name, b[:n], total, t})
		total += (n + 63) &^ 63
	}
	if len(items) == 0 {
		return 0, nil
	}
	buf, free, err := alloc(total)
	if err != nil {
		return 0, err
	}
	if len(buf) < total {
		if free != nil {
			free()
		}
		return 0, fmt.Errorf("host buffer of %d bytes for %d", len(buf), total)
	}
	var wg sync.WaitGroup
	sem := make(chan struct{}, 8)
	for _, it := range items {
		sem <- struct{}{}
		wg.Add(1)
		go func() {
			defer func() { <-sem; wg.Done() }()
			copy(buf[it.off:], it.src)
		}()
	}
	wg.Wait()
	var refs atomic.Int64
	refs.Store(int64(len(items)))
	drop := func() {
		if refs.Add(-1) == 0 && free != nil {
			free()
		}
	}
	for _, it := range items {
		n := len(it.src)
		v, err := tensor.FromStorage(storage.WrapCPUOwned(it.t.DType(), it.t.NumElements(), buf[it.off:it.off+n:it.off+n], drop), it.t.Shape().Dims())
		if err != nil {
			return 0, err // the views made so far keep the buffer; it is freed with them
		}
		hf[it.name] = v
	}
	return int64(total), nil
}

// StreamHostCopy reports a streamed encoder's host copy of its layers: the
// bytes held (0: read from the mapped files) and, without one, why.
func (m *Llama) StreamHostCopy() (int64, error) {
	if m.stream == nil {
		return 0, nil
	}
	return m.stream.hostBytes, m.stream.hostErr
}

// llamaStream builds decoder layers on demand (CausalLMOptions.Stream).
type llamaStream struct {
	hf     map[string]*tensor.Tensor
	prefix string
	fp8    map[string]fp8Scale // FP8 linears kept at 8 bits: their scales
	dev    device.Device
	slots  int
	dt16   dtype.DType // the 16-bit storage dtype recorded at load (F32: none)
	mixed  bool
	// hostBytes > 0: the layers are in a host buffer (HostAlloc); hostErr
	// is why not, when HostAlloc failed.
	hostBytes int64
	hostErr   error
	// reader reads the layers' stored tensors ahead (nil: the mapped pages).
	reader *streamReader
	// Builds counts layers built (tests).
	Builds int
}

// each runs f on layers 0..n-1, each built right before it runs (the next
// slots-1 in the background) and dropped after.
func (s *llamaStream) each(m *Llama, n int, f func(i int, b *llamaBlock) error) error {
	c, err := nn.NewExpertCache(s.slots, func(i int) (*llamaBlock, error) { return s.build(m, i) })
	if err != nil {
		return err
	}
	order := make([]int, n)
	for i := range order {
		order[i] = i
	}
	err = c.Each(order, f)
	s.Builds += int(c.Loads)
	return err
}

// build makes layer i on the device from the checkpoint, with the dtypes
// the resident load gives it (16-bit storage as recorded, FP8 kept).
func (s *llamaStream) build(m *Llama, i int) (*llamaBlock, error) {
	cfg := m.Cfg
	cfg.LazyLinear, cfg.SkipInit = true, true
	b, err := newLlamaBlock(cfg, i, s.dev)
	if err != nil {
		return nil, err
	}
	// src is where a tensor comes from: the reader's buffer (the same
	// bytes, read ahead) or hf.
	src := func(string) map[string]*tensor.Tensor { return s.hf }
	if s.reader != nil {
		ts, done, err := s.reader.take(i)
		if err != nil {
			return nil, fmt.Errorf("layer %d: %w", i, err)
		}
		defer done() // the weights are copied off the buffer by then
		src = func(name string) map[string]*tensor.Tensor {
			if _, ok := ts[name]; ok {
				return ts
			}
			return s.hf
		}
	}
	p := s.prefix + "layers." + strconv.Itoa(i) + "."
	for mod, l := range map[string]*nn.Linear{
		"self_attn.q_proj": b.QProj, "self_attn.k_proj": b.KProj, "self_attn.v_proj": b.VProj,
		"self_attn.o_proj": b.OProj, "mlp.gate_proj": b.GateProj, "mlp.up_proj": b.UpProj, "mlp.down_proj": b.DownProj,
	} {
		if l == nil {
			continue
		}
		name := p + mod + ".weight"
		w, ok := src(name)[name]
		if !ok {
			return nil, fmt.Errorf("layer %d: missing tensor %q", i, name)
		}
		sc, fp8 := s.fp8[name]
		dt := dtype.F32
		if s.dt16 != dtype.F32 && l.InFeatures()%2 == 0 {
			dt = s.dt16
		}
		if !fp8 && w.DType() != dt {
			if w, err = ops.Cast(w, dt); err != nil {
				return nil, fmt.Errorf("%s: %w", name, err)
			}
		}
		if w, err = w.To(s.dev); err != nil {
			return nil, err
		}
		if err := l.SetWeight(w); err != nil {
			return nil, fmt.Errorf("%s: %w", name, err)
		}
		if fp8 {
			if err := sc.set(l, s.dev); err != nil {
				return nil, fmt.Errorf("%s: %w", name, err)
			}
			l.KeepWide = true
		} else {
			l.Mixed16 = s.mixed && dt != dtype.F32
		}
		if l.B != nil {
			if err := copyExactCastKeep(l.B, src(p+mod+".bias"), p+mod+".bias"); err != nil {
				return nil, err
			}
		}
	}
	norms := map[string]*nn.RMSNorm{"input_layernorm": b.N1, "post_attention_layernorm": b.N2}
	if b.QNorm != nil {
		norms["self_attn.q_norm"], norms["self_attn.k_norm"] = b.QNorm, b.KNorm
	}
	for name, n := range norms {
		if err := copyExactCastKeep(n.Weight, src(p+name+".weight"), p+name+".weight"); err != nil {
			return nil, err
		}
	}
	return b, nil
}

// StreamBuilds reports how many decoder layers a streamed encoder has
// built so far (0 when it is not streamed).
func (m *Llama) StreamBuilds() int {
	if m.stream == nil {
		return 0
	}
	return m.stream.Builds
}

// Streamed reports whether the decoder layers are built per HiddenStates call.
func (m *Llama) Streamed() bool { return m.stream != nil }

// StreamRead reports how a streamed encoder's layers are read ("": built
// over the mapped checkpoint, or not streamed).
func (m *Llama) StreamRead() string {
	if m.stream == nil || m.stream.reader == nil {
		return ""
	}
	return m.stream.reader.Mode().String()
}

// KeptLayers is the number of decoder layers loaded (or streamed).
func (m *Llama) KeptLayers() int { return m.keptLayers() }

// FullLayers is the checkpoint's number of decoder layers (more than
// KeptLayers for a trimmed encoder).
func (m *Llama) FullLayers() int { return m.fullLayers() }

// HFNumLayers reads the decoder layer count of a Llama-family checkpoint's
// config.json (a VLM's text_config) without loading weights.
func HFNumLayers(repo string) (int, error) {
	if IsGGUF(repo) {
		return ggufBlockCount(repo)
	}
	cfg, err := fetchLlamaConfig(repo)
	if err != nil {
		return 0, err
	}
	return cfg.NumLayers, nil
}

// EncodeEmbeds runs every layer on input embeddings (B, T, D) with each
// position seeing all the others (HF with is_causal False and no mask) and
// returns the final norm's output.
func (m *Llama) EncodeEmbeds(h *tensor.Tensor) (*tensor.Tensor, error) {
	if h.Rank() != 3 || h.Dim(2) != m.Cfg.HiddenSize {
		return nil, fmt.Errorf("Llama.EncodeEmbeds: want (B, T, %d), got %v", m.Cfg.HiddenSize, h.Shape())
	}
	if m.stream != nil || m.keptLayers() != m.fullLayers() {
		return nil, fmt.Errorf("Llama.EncodeEmbeds: not every layer is loaded")
	}
	B, T, dev := h.Dim(0), h.Dim(1), h.Device()
	m.diffBlock = T
	defer func() { m.diffBlock = 0 }()
	var err error
	for i, blk := range m.Blocks {
		if h, err = m.runBlock(blk, h, B, T, 0, dev, nil, i); err != nil {
			return nil, err
		}
		prefillGC(dev, T, i)
	}
	return m.FinalNorm.Forward(h)
}
