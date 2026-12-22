package models

import (
	"bufio"
	"bytes"
	"encoding/json"
	"fmt"
	"math"
	"math/rand"
	"os"
	"strconv"
	"strings"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/hub"
	"github.com/sushvibez/light/nn"
	"github.com/sushvibez/light/ops"
	"github.com/sushvibez/light/pth"
	"github.com/sushvibez/light/safetensors"
	"github.com/sushvibez/light/tensor"
)

// Kimi-Audio's speech output: the audio-stream codes (12.5 Hz) are
// repeated 4x to 50 Hz frames and turned into an 80-bin mel by a
// flow-matching DiT (adaLN-Zero blocks, RoPE, a KV cache over the frames
// already produced, 30 Euler steps per chunk), then into 24 kHz audio by
// a BigVGAN-v2 vocoder. Generation streams in chunks of 30 codes with 12
// codes of look-ahead and cross-fades the vocoder output between chunks
// (PrefixStreamingFlowMatchingDetokenizer, KimiAudio.detokenize_audio).

// KimiDetokConfig is audio_detokenizer/config.yaml (model.dit and the mel
// normalisation).
type KimiDetokConfig struct {
	InputSize, HiddenSize, Depth, NumHeads int
	MLPRatio                               float64
	SemanticVocab                          int // codes; the embedding has one more row (the CFG token)
	MaxSeqLen                              int
	RopeBase, RopeInterpolation            float64
	RopeMaxPositions                       int
	NormalizeMel                           bool
	MelMean, MelStd                        float64
}

// flatYAML reads the block-style YAML of the detokenizer config into
// dotted keys ("model.dit.hidden_size" → "2304"). Lists are skipped.
func flatYAML(raw []byte) map[string]string {
	out := map[string]string{}
	type level struct {
		indent int
		key    string
	}
	var stack []level
	sc := bufio.NewScanner(bytes.NewReader(raw))
	for sc.Scan() {
		line := sc.Text()
		trimmed := strings.TrimLeft(line, " ")
		if trimmed == "" || strings.HasPrefix(trimmed, "#") || strings.HasPrefix(trimmed, "- ") || trimmed == "-" {
			continue
		}
		indent := len(line) - len(trimmed)
		k, v, ok := strings.Cut(trimmed, ":")
		if !ok {
			continue
		}
		for len(stack) > 0 && stack[len(stack)-1].indent >= indent {
			stack = stack[:len(stack)-1]
		}
		path := strings.TrimSpace(k)
		if len(stack) > 0 {
			path = stack[len(stack)-1].key + "." + path
		}
		v = strings.TrimSpace(v)
		if v == "" {
			stack = append(stack, level{indent, path})
			continue
		}
		out[path] = strings.Trim(v, `'"`)
	}
	return out
}

// ParseKimiDetokConfig reads audio_detokenizer/config.yaml.
func ParseKimiDetokConfig(raw []byte) (KimiDetokConfig, error) {
	y := flatYAML(raw)
	var c KimiDetokConfig
	var firstErr error
	num := func(key string, def float64) float64 {
		s, ok := y[key]
		if !ok {
			return def
		}
		f, err := strconv.ParseFloat(s, 64)
		if err != nil && firstErr == nil {
			firstErr = fmt.Errorf("kimi-audio detokenizer config %s: %w", key, err)
		}
		return f
	}
	const d = "model.dit."
	c.InputSize = int(num(d+"input_size", 80))
	c.HiddenSize = int(num(d+"hidden_size", 0))
	c.Depth = int(num(d+"depth", 0))
	c.NumHeads = int(num(d+"num_heads", 0))
	c.MLPRatio = num(d+"mlp_ratio", 4)
	c.SemanticVocab = int(num(d+"semantic_vocab_size", 0))
	c.MaxSeqLen = int(num(d+"max_seq_len", 4096))
	c.RopeBase = num(d+"rope_params.rope_base", 10000)
	c.RopeInterpolation = num(d+"rope_params.rope_interpolation_factor", 1)
	c.RopeMaxPositions = int(num(d+"rope_params.max_position_embeddings", 4096))
	c.NormalizeMel = y["normalize_mel"] == "true"
	c.MelMean = num("mel_mean", 0)
	c.MelStd = num("mel_std", 1)
	if firstErr != nil {
		return c, firstErr
	}
	switch {
	case c.HiddenSize == 0 || c.Depth == 0 || c.NumHeads == 0 || c.SemanticVocab == 0:
		return c, fmt.Errorf("kimi-audio detokenizer config: missing model.dit sizes")
	case y[d+"use_rope"] != "true" || y[d+"position_embedding_type"] != "skip" || y[d+"ffn_type"] != "vanilla_mlp":
		return c, fmt.Errorf("kimi-audio detokenizer config: only RoPE, no position embedding and the vanilla MLP are supported (got %q, %q, %q)",
			y[d+"use_rope"], y[d+"position_embedding_type"], y[d+"ffn_type"])
	}
	return c, nil
}

type kimiDiTBlock struct {
	ada, qkv, proj, fc1, fc2 *nn.Linear
}

// KimiDetokenizer is the flow-matching detokenizer and the vocoder, with
// the streaming state of one utterance. F32.
type KimiDetokenizer struct {
	Cfg     KimiDetokConfig
	Vocoder *MiniMaxH3AudioVAE // BigVGAN-v2, 80 mels → 24 kHz (hop 480)

	tLin1, tLin2, inLin, finAda, finLin *nn.Linear
	sem                                 *nn.Embedding
	blocks                              []*kimiDiTBlock
	ones, zeros                         *tensor.Tensor // LayerNorm without affine parameters
	freqs                               []float32      // RoPE frequencies
	dev                                 device.Device

	// Streaming settings (get_audio_detokenizer and detokenize_audio).
	LookAhead        int // codes of look-ahead per chunk (12)
	MaxKVTokens      int // frames kept in the DiT's KV cache (900)
	ODESteps         int // Euler grid points per chunk (30: 29 steps)
	Upsample         int // frames per code (4)
	FirstChunkTokens int // 30
	ChunkTokens      int // 30
	MaxPositions     int // position ids before the state resets (4096)
	// Noise gives the starting noise of a chunk (n values); nil draws
	// N(0, 1) from Seed.
	Noise func(n int) []float32
	Seed  int64

	rng   *rand.Rand
	st    kimiDetokState
	onMel func(mel []float32, frames int) // test hook: each chunk's mel
}

type kimiDetokState struct {
	pos      int
	k, v     []*tensor.Tensor // per block, (1, frames, heads, head dim): the committed frames (after RoPE)
	left     []int64          // look-ahead frames carried to the next chunk
	hasLeft  bool
	preMel   []float32 // (frames, 80) row-major
	preWav   []float32
	havePrev bool
}

// NewKimiDetokenizer allocates the DiT (weights uninitialised) around a
// loaded vocoder.
func NewKimiDetokenizer(cfg KimiDetokConfig, voc *MiniMaxH3AudioVAE, dev device.Device) (*KimiDetokenizer, error) {
	H := cfg.HiddenSize
	if H%cfg.NumHeads != 0 {
		return nil, fmt.Errorf("kimi-audio detokenizer: hidden %d not divisible by %d heads", H, cfg.NumHeads)
	}
	d := &KimiDetokenizer{Cfg: cfg, Vocoder: voc, dev: dev, LookAhead: 12, MaxKVTokens: 900, ODESteps: 30, Upsample: 4,
		FirstChunkTokens: 30, ChunkTokens: 30, MaxPositions: 4096}
	var err error
	lin := func(in, out int) *nn.Linear {
		if err != nil {
			return nil
		}
		var l *nn.Linear
		l, err = nn.NewLinearUninit(in, out, true, dtype.F32, dev)
		return l
	}
	d.tLin1, d.tLin2 = lin(256, H), lin(H, H)
	d.inLin = lin(cfg.InputSize, H)
	d.finAda, d.finLin = lin(H, 2*H), lin(H, cfg.InputSize)
	mlp := int(float64(H) * cfg.MLPRatio)
	for range cfg.Depth {
		d.blocks = append(d.blocks, &kimiDiTBlock{ada: lin(H, 6*H), qkv: lin(H, 3*H), proj: lin(H, H), fc1: lin(H, mlp), fc2: lin(mlp, H)})
	}
	if err != nil {
		return nil, err
	}
	if d.sem, err = nn.NewEmbeddingUninit(cfg.SemanticVocab+1, H, dtype.F32, dev); err != nil {
		return nil, err
	}
	ones := make([]float32, H)
	for i := range ones {
		ones[i] = 1
	}
	if d.ones, err = tensor.New(ones, []int{H}, dev); err != nil {
		return nil, err
	}
	if d.zeros, err = tensor.Zeros(dtype.F32, []int{H}, dev); err != nil {
		return nil, err
	}
	// precompute_freqs_cis at F32: 1 / base^(2i / hd).
	hd := H / cfg.NumHeads
	d.freqs = make([]float32, hd/2)
	for i := range d.freqs {
		e := float32(2*i) / float32(hd)
		d.freqs[i] = 1 / float32(math.Pow(cfg.RopeBase, float64(e)))
	}
	return d, nil
}

// LoadWeights fills the DiT from the checkpoint's "speech_model." tensors.
func (d *KimiDetokenizer) LoadWeights(hf map[string]*tensor.Tensor) error {
	const p = "speech_model."
	lin := func(l *nn.Linear, name string) error {
		if err := copyExactCast(l.W, hf, p+name+".weight"); err != nil {
			return err
		}
		return copyExactCast(l.B, hf, p+name+".bias")
	}
	for _, x := range []struct {
		l    *nn.Linear
		name string
	}{{d.tLin1, "t_embedder.mlp.0"}, {d.tLin2, "t_embedder.mlp.2"}, {d.inLin, "input_linear"},
		{d.finAda, "final_layer.adaLN_modulation.1"}, {d.finLin, "final_layer.linear"}} {
		if err := lin(x.l, x.name); err != nil {
			return err
		}
	}
	if err := copyExactCast(d.sem.Weight, hf, p+"semantic_token_embedding.weight"); err != nil {
		return err
	}
	for i, b := range d.blocks {
		bp := "blocks." + strconv.Itoa(i) + "."
		for _, x := range []struct {
			l    *nn.Linear
			name string
		}{{b.ada, "adaLN_modulation.1"}, {b.qkv, "attn.qkv"}, {b.proj, "attn.proj"}, {b.fc1, "mlp.fc1"}, {b.fc2, "mlp.fc2"}} {
			if err := lin(x.l, bp+x.name); err != nil {
				return err
			}
		}
	}
	return nil
}

// rope is the interleaved RoPE of positions [start, start+n) as (n, 1, hd)
// cos and signed-sin tables (pairs (2i, 2i+1) rotate together).
func (d *KimiDetokenizer) rope(start, n int) ([2]*tensor.Tensor, error) {
	hd := 2 * len(d.freqs)
	scale := float32(1 / d.Cfg.RopeInterpolation)
	cs, sn := make([]float32, n*hd), make([]float32, n*hd)
	for p := range n {
		t := float32(start+p) * scale
		for i, f := range d.freqs {
			a := float64(t * f)
			c, s := float32(math.Cos(a)), float32(math.Sin(a))
			cs[p*hd+2*i], cs[p*hd+2*i+1] = c, c
			sn[p*hd+2*i], sn[p*hd+2*i+1] = -s, s
		}
	}
	var out [2]*tensor.Tensor
	var err error
	if out[0], err = tensor.New(cs, []int{n, 1, hd}, d.dev); err != nil {
		return out, err
	}
	out[1], err = tensor.New(sn, []int{n, 1, hd}, d.dev)
	return out, err
}

// velocity is DiTPrefix.forward on x (1, n, 80) for the condition codes
// (n frames) at position start and integer timestep t, attending to the
// committed frames' keys and values (prevK / prevV per block, nil for
// none). Returns the velocity and each block's keys and values over the
// committed and the current frames.
func (d *KimiDetokenizer) velocity(x *tensor.Tensor, codes []int64, start, t int, prevK, prevV []*tensor.Tensor) (*tensor.Tensor, []*tensor.Tensor, []*tensor.Tensor, error) {
	o := &iop{}
	H := d.Cfg.HiddenSize
	nh := d.Cfg.NumHeads
	hd := H / nh
	n := len(codes)
	ids, err := tensor.New(codes, []int{1, n}, d.dev)
	if err != nil {
		return nil, nil, nil, err
	}
	cond := o.do(func() (*tensor.Tensor, error) { return d.sem.Forward(ids) })
	h := o.lin(d.inLin, x)
	rope, err := d.rope(start, n)
	if err != nil {
		return nil, nil, nil, err
	}
	// TimestepEmbedder: [cos | sin] of t · 10000^(−i/128), then the MLP.
	const half = 128
	tf := make([]float32, 2*half)
	for i := range half {
		e := float32(-math.Log(10000)) * float32(i) / float32(half) // F32, as torch
		f := float32(math.Exp(float64(e)))
		a := float64(float32(t) * f)
		tf[i], tf[half+i] = float32(math.Cos(a)), float32(math.Sin(a))
	}
	tt, err := tensor.New(tf, []int{1, 1, 2 * half}, d.dev)
	if err != nil {
		return nil, nil, nil, err
	}
	temb := o.lin(d.tLin2, o.un(ops.SiLU, o.lin(d.tLin1, tt)))
	c := o.add(temb, cond) // (1, n, H)
	sc := o.un(ops.SiLU, c)
	chunk := func(m *tensor.Tensor, i int) *tensor.Tensor { return o.reshape(o.narrow(m, 2, i*H, H), 1, n, H) }
	ln := func(x *tensor.Tensor) *tensor.Tensor { return o.ln(x, d.ones, d.zeros, 1e-6) }
	modulate := func(x, shift, scale *tensor.Tensor) *tensor.Tensor {
		return o.add(o.mul(x, o.affine(scale, 1, 1)), shift)
	}
	rot := func(y *tensor.Tensor) *tensor.Tensor {
		sw := o.do(func() (*tensor.Tensor, error) { return ops.Flip(o.reshape(y, 1, n, nh, hd/2, 2), -1) })
		return o.add(o.mul(y, rope[0]), o.mul(o.reshape(sw, 1, n, nh, hd), rope[1]))
	}
	curK := make([]*tensor.Tensor, len(d.blocks))
	curV := make([]*tensor.Tensor, len(d.blocks))
	for i, b := range d.blocks {
		mods := o.lin(b.ada, sc)
		xa := modulate(ln(h), chunk(mods, 0), chunk(mods, 1))
		qkv := o.reshape(o.lin(b.qkv, xa), 1, n, 3, nh, hd)
		part := func(j int) *tensor.Tensor { return o.reshape(o.narrow(qkv, 2, j, 1), 1, n, nh, hd) }
		q, k, v := rot(part(0)), rot(part(1)), part(2)
		if prevK != nil && prevK[i] != nil {
			k = o.cat(1, prevK[i], k)
			v = o.cat(1, prevV[i], v)
		}
		curK[i], curV[i] = k, v
		a := o.do(func() (*tensor.Tensor, error) { return sdpa(q, k, v) })
		h = o.add(h, o.mul(chunk(mods, 2), o.lin(b.proj, a)))
		xm := modulate(ln(h), chunk(mods, 3), chunk(mods, 4))
		xm = o.lin(b.fc2, o.un(ops.Gelu, o.lin(b.fc1, xm)))
		h = o.add(h, o.mul(chunk(mods, 5), xm))
	}
	fin := o.lin(d.finAda, sc)
	h = modulate(ln(h), o.reshape(o.narrow(fin, 2, 0, H), 1, n, H), o.reshape(o.narrow(fin, 2, H, H), 1, n, H))
	out := o.lin(d.finLin, h)
	if o.err != nil {
		return nil, nil, nil, o.err
	}
	return out, curK, curV, nil
}

// Reset clears the streaming state (clear_states).
func (d *KimiDetokenizer) Reset() {
	d.st = kimiDetokState{}
	d.rng = nil
}

func (d *KimiDetokenizer) noise(n int) []float32 {
	if d.Noise != nil {
		return d.Noise(n)
	}
	if d.rng == nil {
		d.rng = rand.New(rand.NewSource(d.Seed))
	}
	out := make([]float32, n)
	for i := range out {
		out[i] = float32(d.rng.NormFloat64())
	}
	return out
}

// inferChunk is StreamingSemanticFMWrapper.infer_chunk: Euler steps of the
// flow from noise on the chunk's frames, the last lookAhead frames left
// out of the result; the committed frames' keys and values (recomputed on
// the result at t = 0.999) join the cache. Returns the de-normalised mel
// (frames, 80) row-major.
func (d *KimiDetokenizer) inferChunk(noise []float32, codes []int64, lookAhead int) ([]float32, int, error) {
	n := len(codes)
	C := d.Cfg.InputSize
	x, err := tensor.New(noise, []int{1, n, C}, d.dev)
	if err != nil {
		return nil, 0, err
	}
	steps := d.ODESteps
	ts := make([]float32, steps) // torch.linspace(0, 1, steps)
	step := float32(1) / float32(steps-1)
	for i := range ts {
		if i < steps/2 {
			ts[i] = float32(i) * step
		} else {
			ts[i] = 1 - step*float32(steps-1-i)
		}
	}
	var curK, curV []*tensor.Tensor
	for i := 0; i+1 < steps; i++ {
		var v *tensor.Tensor
		if v, curK, curV, err = d.velocity(x, codes, d.st.pos, int(ts[i]*1000), d.st.k, d.st.v); err != nil {
			return nil, 0, err
		}
		if v, err = ops.Affine(v, float64(ts[i+1]-ts[i]), 0); err != nil {
			return nil, 0, err
		}
		if x, err = ops.Add(x, v); err != nil {
			return nil, 0, err
		}
	}
	keep := n - lookAhead
	if lookAhead > 0 {
		if x, err = x.Narrow(1, 0, keep); err != nil {
			return nil, 0, err
		}
		if x, err = x.Contiguous(); err != nil {
			return nil, 0, err
		}
		if _, curK, curV, err = d.velocity(x, codes[:keep], d.st.pos, int(float32(0.999)*1000), d.st.k, d.st.v); err != nil {
			return nil, 0, err
		}
	}
	// update_incremental_state: keep the last MaxKVTokens frames.
	for i := range curK {
		if L := curK[i].Dim(1); L > d.MaxKVTokens {
			if curK[i], err = narrowContig(curK[i], 1, L-d.MaxKVTokens, d.MaxKVTokens); err != nil {
				return nil, 0, err
			}
			if curV[i], err = narrowContig(curV[i], 1, L-d.MaxKVTokens, d.MaxKVTokens); err != nil {
				return nil, 0, err
			}
		}
	}
	d.st.k, d.st.v = curK, curV
	d.st.pos += keep
	cpu, err := x.To(device.CPU())
	if err != nil {
		return nil, 0, err
	}
	mel := append([]float32(nil), tensor.MustSlice[float32](cpu)[:keep*C]...)
	if d.Cfg.NormalizeMel {
		for i := range mel {
			mel[i] = mel[i]*float32(d.Cfg.MelStd) + float32(d.Cfg.MelMean)
		}
	}
	return mel, keep, nil
}

// vocode runs the vocoder on a (frames, 80) row-major mel.
func (d *KimiDetokenizer) vocode(mel []float32, frames int) ([]float32, error) {
	C := d.Cfg.InputSize
	t := make([]float32, len(mel))
	for f := range frames {
		for c := range C {
			t[c*frames+f] = mel[f*C+c]
		}
	}
	x, err := tensor.New(t, []int{1, C, frames}, d.dev)
	if err != nil {
		return nil, err
	}
	w, err := d.Vocoder.Decode(x)
	if err != nil {
		return nil, err
	}
	if w, err = w.To(device.CPU()); err != nil {
		return nil, err
	}
	return append([]float32(nil), tensor.MustSlice[float32](w)...), nil
}

// hammingPeriodic is torch.hamming_window(n) (periodic) at F32.
func hammingPeriodic(n int) []float32 {
	w := make([]float32, n)
	for i := range w {
		w[i] = float32(0.54 - 0.46*math.Cos(2*math.Pi*float64(i)/float64(n)))
	}
	return w
}

// Stream is PrefixStreamingFlowMatchingDetokenizer.detokenize_streaming
// for one chunk of codes: it returns the 24 kHz samples that are final
// so far (all of the rest when final).
func (d *KimiDetokenizer) Stream(codes []int64, final bool) ([]float32, error) {
	C := d.Cfg.InputSize
	var frames []int64
	for _, c := range codes {
		if c < 0 || int(c) >= d.Cfg.SemanticVocab {
			return nil, fmt.Errorf("KimiDetokenizer: code %d outside [0, %d)", c, d.Cfg.SemanticVocab)
		}
		for range d.Upsample {
			frames = append(frames, c)
		}
	}
	if d.LookAhead != 0 && d.st.hasLeft {
		frames = append(append([]int64(nil), d.st.left...), frames...)
	}
	noise := d.noise(len(frames) * C)
	if len(noise) != len(frames)*C {
		return nil, fmt.Errorf("KimiDetokenizer: noise has %d values, want %d", len(noise), len(frames)*C)
	}
	la := 0
	if !final {
		la = d.LookAhead * d.Upsample
	}
	if la > len(frames) {
		return nil, fmt.Errorf("KimiDetokenizer: %d frames is less than the look-ahead %d", len(frames), la)
	}
	if la > 0 {
		d.st.left = append([]int64(nil), frames[len(frames)-la:]...)
	}
	if d.LookAhead != 0 {
		d.st.hasLeft = true
	}
	mel, n, err := d.inferChunk(noise, frames, la)
	if err != nil {
		return nil, err
	}
	if d.onMel != nil {
		d.onMel(mel, n)
	}
	const hop = 480
	var ret []float32
	if !d.st.havePrev {
		wav, err := d.vocode(mel, n)
		if err != nil {
			return nil, err
		}
		if final {
			d.Reset()
			return wav, nil
		}
		h := hop * n / 2
		ret = wav[:h]
		d.st.preWav = append([]float32(nil), wav[len(wav)-h:]...)
		pm := (n + 1) / 2 // speech_mel[-chunk_size // 2:]
		d.st.preMel = append([]float32(nil), mel[(n-pm)*C:]...)
		d.st.havePrev = true
	} else {
		pf := len(d.st.preMel) / C
		cat := append(append([]float32(nil), d.st.preMel...), mel...)
		wav, err := d.vocode(cat, pf+n)
		if err != nil {
			return nil, err
		}
		if final {
			d.Reset()
			return wav, nil
		}
		prev := len(d.st.preWav)
		gen := len(wav) / 2
		if len(wav) > 2*prev {
			gen = 2 * prev
		}
		ret = append([]float32(nil), wav[:gen]...)
		hw := hammingPeriodic(gen)
		g2 := gen / 2
		for i := range g2 {
			ret[i] = d.st.preWav[i]*hw[gen-g2+i] + ret[i]*hw[i]
		}
		res := len(wav) - gen
		if res == 0 { // [:, -0:] is all of it
			res = len(wav)
		}
		d.st.preWav = append([]float32(nil), wav[len(wav)-res:]...)
		res = len(wav) - gen
		rm := res / hop
		if rm == 0 { // speech_mel[-0:] is all of it
			rm = n
		}
		d.st.preMel = append([]float32(nil), mel[(n-rm)*C:]...)
	}
	if d.st.pos+2*n > d.MaxPositions {
		// Out of position ids: the flow restarts from an empty cache.
		d.st.pos, d.st.k, d.st.v = 0, nil, nil
	}
	return ret, nil
}

// Detokenize is KimiAudio.detokenize_audio: the codes in a first chunk of
// FirstChunkTokens and then chunks of ChunkTokens, concatenated.
func (d *KimiDetokenizer) Detokenize(codes []int64) ([]float32, error) {
	d.Reset()
	if len(codes) == 0 {
		return nil, nil
	}
	first := min(d.FirstChunkTokens, len(codes))
	out, err := d.Stream(codes[:first], len(codes) <= first)
	if err != nil {
		return nil, err
	}
	rest := codes[first:]
	for i := 0; i < len(rest); i += d.ChunkTokens {
		end := min(i+d.ChunkTokens, len(rest))
		w, err := d.Stream(rest[i:end], i+d.ChunkTokens >= len(rest))
		if err != nil {
			return nil, err
		}
		out = append(out, w...)
	}
	return out, nil
}

// kimiVocoderConfig is vocoder/config.json (BigVGAN-v2).
type kimiVocoderConfig struct {
	Resblock      string  `json:"resblock"`
	Rates         []int   `json:"upsample_rates"`
	Kernels       []int   `json:"upsample_kernel_sizes"`
	ResK          []int   `json:"resblock_kernel_sizes"`
	ResD          [][]int `json:"resblock_dilation_sizes"`
	Activation    string  `json:"activation"`
	SnakeLogscale bool    `json:"snake_logscale"`
	TanhAtFinal   *bool   `json:"use_tanh_at_final"`
	NumMels       int     `json:"num_mels"`
	HopSize       int     `json:"hop_size"`
	SamplingRate  int     `json:"sampling_rate"`
}

// loadKimiVocoder builds the BigVGAN-v2 vocoder from its config and the
// generator's tensors (Light's BigVGAN: AMP block 1, SnakeBeta with log
// scale, a clamp rather than tanh at the end).
func loadKimiVocoder(raw []byte, hf map[string]*tensor.Tensor, dev device.Device) (*MiniMaxH3AudioVAE, error) {
	var c kimiVocoderConfig
	if err := json.Unmarshal(raw, &c); err != nil {
		return nil, fmt.Errorf("kimi-audio vocoder config: %w", err)
	}
	if c.Resblock != "1" || c.Activation != "snakebeta" || !c.SnakeLogscale || c.TanhAtFinal == nil || *c.TanhAtFinal || c.HopSize != 480 {
		return nil, fmt.Errorf("kimi-audio vocoder: unsupported config (resblock %q, %s, log scale %v, hop %d)", c.Resblock, c.Activation, c.SnakeLogscale, c.HopSize)
	}
	hop := 1
	for _, r := range c.Rates {
		hop *= r
	}
	if hop != c.HopSize {
		return nil, fmt.Errorf("kimi-audio vocoder: upsampling %d != hop %d", hop, c.HopSize)
	}
	cfg := MiniMaxH3AudioConfig{LatentChannels: c.NumMels, DecoderRates: c.Rates, DecoderKernels: c.Kernels,
		ResKernels: c.ResK, ResDilations: c.ResD, SamplingRate: c.SamplingRate}
	return loadBigVGANDecoder(cfg, hf, "", "", dev)
}

// KimiDetokFiles are the detokenizer's files: audio_detokenizer/config.yaml
// and model.pt (or a safetensors with the same "speech_model." names),
// vocoder/config.json and model.pt (or safetensors of the generator).
type KimiDetokFiles struct {
	Config, Weights, VocoderConfig, VocoderWeights string
}

// loadTensorsAny reads a safetensors file, or a torch checkpoint's entry key
// keeping only the names with prefix ("" for all).
func loadTensorsAny(path, key, prefix string) (map[string]*tensor.Tensor, error) {
	if strings.HasSuffix(path, ".safetensors") {
		t, _, err := safetensors.LoadFiles([]string{path}, device.CPU())
		return t, err
	}
	pf, err := pth.Open(path, key)
	if err != nil {
		return nil, err
	}
	defer pf.Close()
	out := map[string]*tensor.Tensor{}
	for _, name := range pf.Names() {
		if !strings.HasPrefix(name, prefix) {
			continue
		}
		if out[name], err = pf.Get(name, device.CPU()); err != nil {
			return nil, err
		}
	}
	return out, nil
}

// LoadKimiDetokenizer loads the detokenizer and vocoder from local files (F32).
func LoadKimiDetokenizer(f KimiDetokFiles, dev device.Device) (*KimiDetokenizer, error) {
	raw, err := os.ReadFile(f.Config)
	if err != nil {
		return nil, fmt.Errorf("kimi-audio detokenizer: %w", err)
	}
	cfg, err := ParseKimiDetokConfig(raw)
	if err != nil {
		return nil, err
	}
	if raw, err = os.ReadFile(f.VocoderConfig); err != nil {
		return nil, fmt.Errorf("kimi-audio vocoder: %w", err)
	}
	vt, err := loadTensorsAny(f.VocoderWeights, "generator", "")
	if err != nil {
		return nil, fmt.Errorf("kimi-audio vocoder: %w", err)
	}
	voc, err := loadKimiVocoder(raw, vt, dev)
	if err != nil {
		return nil, err
	}
	d, err := NewKimiDetokenizer(cfg, voc, dev)
	if err != nil {
		return nil, err
	}
	hf, err := loadTensorsAny(f.Weights, "state_dict", "speech_model.")
	if err != nil {
		return nil, fmt.Errorf("kimi-audio detokenizer: %w", err)
	}
	if err := d.LoadWeights(hf); err != nil {
		return nil, fmt.Errorf("kimi-audio detokenizer: %w", err)
	}
	return d, nil
}

// LoadKimiDetokenizerFromHF downloads audio_detokenizer/ and vocoder/ of
// the model repo (the detokenizer checkpoint is a 19 GB training file of
// which only the DiT is read).
func LoadKimiDetokenizerFromHF(repo string, dev device.Device) (*KimiDetokenizer, error) {
	var f KimiDetokFiles
	var err error
	for _, x := range []struct {
		dst  *string
		name string
	}{{&f.Config, "audio_detokenizer/config.yaml"}, {&f.Weights, "audio_detokenizer/model.pt"},
		{&f.VocoderConfig, "vocoder/config.json"}, {&f.VocoderWeights, "vocoder/model.pt"}} {
		if *x.dst, err = hub.Download(repo, "main", x.name); err != nil {
			return nil, err
		}
	}
	return LoadKimiDetokenizer(f, dev)
}
