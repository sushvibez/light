package models

import (
	"encoding/json"
	"fmt"
	"math"
	"os"
	"strconv"

	"github.com/sushvibez/light/autograd"
	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/nn"
	"github.com/sushvibez/light/ops"
	"github.com/sushvibez/light/safetensors"
	"github.com/sushvibez/light/tensor"
)

// Qwen3TTSCodecConfig is the decoder_config of the Qwen3-TTS 12 Hz audio
// tokenizer (model_type qwen3_tts_tokenizer_12hz, qwen-tts'
// Qwen3TTSTokenizerV2Decoder; Breeze TTS 2 ships it in audio_tokenizer/).
type Qwen3TTSCodecConfig struct {
	CodebookSize     int     `json:"codebook_size"`
	CodebookDim      int     `json:"codebook_dim"`
	LatentDim        int     `json:"latent_dim"`
	HiddenSize       int     `json:"hidden_size"`
	NumHeads         int     `json:"num_attention_heads"`
	NumKVHeads       int     `json:"num_key_value_heads"`
	HeadDim          int     `json:"head_dim"`
	IntermediateSize int     `json:"intermediate_size"`
	NumLayers        int     `json:"num_hidden_layers"`
	NumQuantizers    int     `json:"num_quantizers"`
	SlidingWindow    int     `json:"sliding_window"`
	RmsEps           float64 `json:"rms_norm_eps"`
	RopeTheta        float64 `json:"rope_theta"`
	UpsampleRates    []int   `json:"upsample_rates"`
	UpsamplingRatios []int   `json:"upsampling_ratios"`
	DecoderDim       int     `json:"decoder_dim"`
}

// TotalUpsample is the number of samples per code frame (1920 at 12.5 Hz
// and 24 kHz).
func (c Qwen3TTSCodecConfig) TotalUpsample() int {
	n := 1
	for _, r := range c.UpsampleRates {
		n *= r
	}
	for _, r := range c.UpsamplingRatios {
		n *= r
	}
	return n
}

// Qwen3TTSCodec is the decoder half of the Qwen3-TTS 12 Hz tokenizer: a
// split residual VQ (one semantic codebook, the rest acoustic, each group
// projected by a 1×1 convolution and summed), a causal convolution to the
// latent width, a sliding-window transformer between input and output
// projections, ConvNeXt upsampling and a SnakeBeta convolutional decoder
// whose transposed convolutions trim on the right only, clamped to [-1, 1].
// It shares Qwen3-Omni code2wav's building blocks.
type Qwen3TTSCodec struct {
	Cfg        Qwen3TTSCodecConfig
	SampleRate int
	Codes      *nn.Embedding // (NumQuantizers·CodebookSize, CodebookDim): each code's projected codebook vector
	PreConv    *c2wConv      // CodebookDim → LatentDim, k 3
	InProj     *nn.Linear    // LatentDim → HiddenSize
	Layers     []*c2wLayer
	Norm       *nn.RMSNorm
	OutProj    *nn.Linear // HiddenSize → LatentDim
	Up         []*c2wUpsample
	In         *c2wConv // LatentDim → DecoderDim, k 7
	Blocks     []*c2wBlock
	Snake      *c2wSnake
	Out        *c2wConv // → 1, k 7
	dev        device.Device
}

// LoadQwen3TTSCodec loads the decoder from a tokenizer folder or Hub path
// holding config.json and model.safetensors (repo plus sub, e.g. a Breeze
// TTS 2 checkpoint and "audio_tokenizer"; sub may be ""). The encoder's
// tensors are not read.
func LoadQwen3TTSCodec(repo, sub string, dev device.Device) (*Qwen3TTSCodec, error) {
	name := func(f string) string {
		if sub == "" {
			return f
		}
		return sub + "/" + f
	}
	p, err := repoFile(repo, name("config.json"))
	if err != nil {
		return nil, err
	}
	raw, err := os.ReadFile(p)
	if err != nil {
		return nil, err
	}
	var top struct {
		ModelType  string              `json:"model_type"`
		OutputRate int                 `json:"output_sample_rate"`
		Decoder    Qwen3TTSCodecConfig `json:"decoder_config"`
	}
	if err := json.Unmarshal(raw, &top); err != nil {
		return nil, fmt.Errorf("qwen3-tts codec config: %w", err)
	}
	if top.ModelType != "qwen3_tts_tokenizer_12hz" {
		return nil, fmt.Errorf("qwen3-tts codec: model_type %q (want qwen3_tts_tokenizer_12hz)", top.ModelType)
	}
	w, err := repoFile(repo, name("model.safetensors"))
	if err != nil {
		return nil, err
	}
	hf, _, err := safetensors.LoadFiles([]string{w}, device.CPU())
	if err != nil {
		return nil, err
	}
	c, err := LoadQwen3TTSCodecTensors(top.Decoder, hf, "decoder.", dev)
	if err != nil {
		return nil, err
	}
	c.SampleRate = top.OutputRate
	if c.SampleRate == 0 {
		c.SampleRate = 24000
	}
	return c, nil
}

// LoadQwen3TTSCodecTensors builds the decoder from a state dict whose
// decoder tensors start with p ("decoder.").
func LoadQwen3TTSCodecTensors(cfg Qwen3TTSCodecConfig, hf map[string]*tensor.Tensor, p string, dev device.Device) (*Qwen3TTSCodec, error) {
	if cfg.RopeTheta == 0 {
		cfg.RopeTheta = 10000
	}
	if cfg.RmsEps == 0 {
		cfg.RmsEps = 1e-5
	}
	if cfg.NumKVHeads == 0 {
		cfg.NumKVHeads = cfg.NumHeads
	}
	if cfg.HeadDim == 0 && cfg.NumHeads > 0 {
		cfg.HeadDim = cfg.HiddenSize / cfg.NumHeads
	}
	if cfg.NumHeads == 0 || cfg.HeadDim == 0 || cfg.NumHeads%cfg.NumKVHeads != 0 || cfg.NumQuantizers < 2 || cfg.CodebookDim < 2 {
		return nil, fmt.Errorf("qwen3-tts codec: unsupported config %+v", cfg)
	}
	m := &Qwen3TTSCodec{Cfg: cfg, SampleRate: 24000, dev: dev}
	get := func(name string) (*tensor.Tensor, error) {
		t, ok := hf[p+name]
		if !ok {
			return nil, fmt.Errorf("qwen3-tts codec: missing %s%s", p, name)
		}
		if t.DType() != dtype.F32 {
			var err error
			if t, err = ops.Cast(t, dtype.F32); err != nil {
				return nil, err
			}
		}
		delete(hf, p+name)
		return t, nil
	}
	host := func(name string) ([]float32, *tensor.Tensor, error) {
		t, err := get(name)
		if err != nil {
			return nil, nil, err
		}
		if t, err = t.To(device.CPU()); err != nil {
			return nil, nil, err
		}
		if t, err = t.Contiguous(); err != nil {
			return nil, nil, err
		}
		return tensor.MustSlice[float32](t), t, nil
	}
	up := func(t *tensor.Tensor) (*tensor.Tensor, error) {
		if t.Device().SameAs(dev) {
			return t, nil
		}
		return t.To(dev)
	}
	vec := func(name string) (*tensor.Tensor, error) {
		t, err := get(name)
		if err != nil {
			return nil, err
		}
		return up(t)
	}
	lin := func(name string, bias bool) (*nn.Linear, error) {
		w, err := get(name + ".weight")
		if err != nil {
			return nil, err
		}
		l, err := nn.NewLinearUninit(w.Dim(1), w.Dim(0), bias, dtype.F32, dev)
		if err != nil {
			return nil, err
		}
		if err := l.W.CopyFrom(w); err != nil {
			return nil, err
		}
		if bias {
			b, err := get(name + ".bias")
			if err != nil {
				return nil, err
			}
			if err := l.B.CopyFrom(b); err != nil {
				return nil, err
			}
		}
		return l, nil
	}
	rms := func(name string) (*nn.RMSNorm, error) {
		w, err := vec(name)
		if err != nil {
			return nil, err
		}
		return &nn.RMSNorm{Weight: w, Eps: cfg.RmsEps}, nil
	}
	conv := func(name string, dil int, depthwise bool) (*c2wConv, error) {
		w, err := get(name + ".weight")
		if err != nil {
			return nil, err
		}
		b, err := get(name + ".bias")
		if err != nil {
			return nil, err
		}
		return newC2WConv(w, b, dil, depthwise, dev)
	}
	convT := func(name string, stride int) (*c2wConvT, error) {
		w, err := vec(name + ".weight")
		if err != nil {
			return nil, err
		}
		b, err := vec(name + ".bias")
		if err != nil {
			return nil, err
		}
		k := w.Dim(2)
		return &c2wConvT{w: w, b: b, stride: stride, k: k, trim: k - stride, rightOnly: true, cout: w.Dim(1)}, nil
	}
	snake := func(name string) (*c2wSnake, error) {
		a, err := get(name + ".alpha")
		if err != nil {
			return nil, err
		}
		bt, err := get(name + ".beta")
		if err != nil {
			return nil, err
		}
		if a, err = a.To(device.CPU()); err != nil {
			return nil, err
		}
		if bt, err = bt.To(device.CPU()); err != nil {
			return nil, err
		}
		av, bv := tensor.MustSlice[float32](a), tensor.MustSlice[float32](bt)
		ea, inv := make([]float32, len(av)), make([]float32, len(bv))
		for i := range av {
			ea[i] = float32(math.Exp(float64(av[i])))
			inv[i] = 1 / (float32(math.Exp(float64(bv[i]))) + 1e-9)
		}
		s := &c2wSnake{}
		if s.a, err = tensor.New(ea, []int{1, len(ea), 1}, dev); err != nil {
			return nil, err
		}
		if s.inv, err = tensor.New(inv, []int{1, len(inv), 1}, dev); err != nil {
			return nil, err
		}
		return s, nil
	}

	// Split RVQ: code c of quantizer q decodes to
	// output_proj_g(embedding_sum[c] / max(cluster_usage[c], 1e-5)) with g
	// the quantizer's group (rvq_first holds quantizer 0, rvq_rest the
	// others); the projection is linear without bias, so each code's
	// projected vector is tabulated once and the groups sum.
	Q, CB, Dc := cfg.NumQuantizers, cfg.CodebookSize, cfg.CodebookDim
	dim := Dc / 2
	table := make([]float32, Q*CB*Dc)
	for _, grp := range []struct {
		name     string
		from, to int
	}{{"rvq_first", 0, 1}, {"rvq_rest", 1, Q}} {
		gp := "quantizer." + grp.name + "."
		pw, pt, err := host(gp + "output_proj.weight") // (Dc, dim, 1)
		if err != nil {
			return nil, err
		}
		if pt.Dim(0) != Dc || pt.Dim(1) != dim {
			return nil, fmt.Errorf("qwen3-tts codec: %soutput_proj is %v, want (%d, %d, 1)", gp, pt.Shape(), Dc, dim)
		}
		delete(hf, p+gp+"input_proj.weight") // the encoder's
		for q := grp.from; q < grp.to; q++ {
			cp := gp + "vq.layers." + strconv.Itoa(q-grp.from) + "._codebook."
			usage, _, err := host(cp + "cluster_usage")
			if err != nil {
				return nil, err
			}
			sum, st, err := host(cp + "embedding_sum")
			if err != nil {
				return nil, err
			}
			if st.Dim(0) != CB || st.Dim(1) != dim {
				return nil, fmt.Errorf("qwen3-tts codec: %sembedding_sum is %v, want (%d, %d)", cp, st.Shape(), CB, dim)
			}
			for c := range CB {
				u := float64(max(usage[c], 1e-5))
				row := table[(q*CB+c)*Dc:]
				for o := range Dc {
					var acc float64
					for i := range dim {
						acc += float64(pw[o*dim+i]) * (float64(sum[c*dim+i]) / u)
					}
					row[o] = float32(acc)
				}
			}
		}
	}
	tt, err := tensor.New(table, []int{Q * CB, Dc}, dev)
	if err != nil {
		return nil, err
	}
	if m.Codes, err = nn.NewEmbeddingFromWeight(tt); err != nil {
		return nil, err
	}
	if m.PreConv, err = conv("pre_conv.conv", 1, false); err != nil {
		return nil, err
	}
	const tp = "pre_transformer."
	if m.InProj, err = lin(tp+"input_proj", true); err != nil {
		return nil, err
	}
	if m.OutProj, err = lin(tp+"output_proj", true); err != nil {
		return nil, err
	}
	for i := range cfg.NumLayers {
		lp := tp + "layers." + strconv.Itoa(i) + "."
		l := &c2wLayer{}
		if l.N1, err = rms(lp + "input_layernorm.weight"); err != nil {
			return nil, err
		}
		if l.N2, err = rms(lp + "post_attention_layernorm.weight"); err != nil {
			return nil, err
		}
		for _, x := range []struct {
			dst  **nn.Linear
			name string
		}{{&l.Q, "self_attn.q_proj"}, {&l.K, "self_attn.k_proj"}, {&l.V, "self_attn.v_proj"}, {&l.O, "self_attn.o_proj"},
			{&l.Gate, "mlp.gate_proj"}, {&l.Up, "mlp.up_proj"}, {&l.Down, "mlp.down_proj"}} {
			if *x.dst, err = lin(lp+x.name, false); err != nil {
				return nil, err
			}
		}
		if l.AttnScale, err = vec(lp + "self_attn_layer_scale.scale"); err != nil {
			return nil, err
		}
		if l.Scale, err = vec(lp + "mlp_layer_scale.scale"); err != nil {
			return nil, err
		}
		m.Layers = append(m.Layers, l)
	}
	if m.Norm, err = rms(tp + "norm.weight"); err != nil {
		return nil, err
	}
	for i, f := range cfg.UpsamplingRatios {
		u := &c2wUpsample{next: &c2wConvNeXt{}}
		bp := "upsample." + strconv.Itoa(i) + "."
		if u.up, err = convT(bp+"0.conv", f); err != nil {
			return nil, err
		}
		n := u.next
		if n.dw, err = conv(bp+"1.dwconv.conv", 1, true); err != nil {
			return nil, err
		}
		nw, err := vec(bp + "1.norm.weight")
		if err != nil {
			return nil, err
		}
		nb, err := vec(bp + "1.norm.bias")
		if err != nil {
			return nil, err
		}
		n.norm = &nn.LayerNorm{Gamma: nw, Beta: nb, Eps: 1e-6}
		if n.pw1, err = lin(bp+"1.pwconv1", true); err != nil {
			return nil, err
		}
		if n.pw2, err = lin(bp+"1.pwconv2", true); err != nil {
			return nil, err
		}
		if n.gamma, err = vec(bp + "1.gamma"); err != nil {
			return nil, err
		}
		m.Up = append(m.Up, u)
	}
	if m.In, err = conv("decoder.0.conv", 1, false); err != nil {
		return nil, err
	}
	for i, r := range cfg.UpsampleRates {
		bp := "decoder." + strconv.Itoa(i+1) + ".block."
		b := &c2wBlock{}
		if b.snake, err = snake(bp + "0"); err != nil {
			return nil, err
		}
		if b.up, err = convT(bp+"1.conv", r); err != nil {
			return nil, err
		}
		for j, dil := range []int{1, 3, 9} {
			rp := bp + strconv.Itoa(j+2) + "."
			u := &c2wResUnit{}
			if u.s1, err = snake(rp + "act1"); err != nil {
				return nil, err
			}
			if u.conv1, err = conv(rp+"conv1.conv", dil, false); err != nil {
				return nil, err
			}
			if u.s2, err = snake(rp + "act2"); err != nil {
				return nil, err
			}
			if u.conv2, err = conv(rp+"conv2.conv", 1, false); err != nil {
				return nil, err
			}
			b.res = append(b.res, u)
		}
		m.Blocks = append(m.Blocks, b)
	}
	n := len(cfg.UpsampleRates)
	if m.Snake, err = snake("decoder." + strconv.Itoa(n+1)); err != nil {
		return nil, err
	}
	if m.Out, err = conv("decoder."+strconv.Itoa(n+2)+".conv", 1, false); err != nil {
		return nil, err
	}
	return m, nil
}

// Decode turns frames (T rows of NumQuantizers codes, as Breeze TTS 2
// writes them) into T·TotalUpsample samples in [-1, 1]
// (Qwen3TTSTokenizerV2Decoder.forward, one pass).
func (m *Qwen3TTSCodec) Decode(frames [][]int64) ([]float32, error) {
	cfg := m.Cfg
	Q, CB := cfg.NumQuantizers, cfg.CodebookSize
	T := len(frames)
	if T == 0 {
		return nil, nil
	}
	idx := make([]int64, Q*T)
	for t, f := range frames {
		if len(f) != Q {
			return nil, fmt.Errorf("qwen3-tts codec: frame %d has %d codes, want %d", t, len(f), Q)
		}
		for q, c := range f {
			if c < 0 || c >= int64(CB) {
				return nil, fmt.Errorf("qwen3-tts codec: frame %d code %d (%d) outside the codebook (%d)", t, q, c, CB)
			}
			idx[q*T+t] = c + int64(q*CB)
		}
	}
	it, err := tensor.New(idx, []int{Q, T}, m.dev)
	if err != nil {
		return nil, err
	}
	x, err := m.Codes.Forward(it) // (Q, T, Dc)
	if err != nil {
		return nil, err
	}
	if x, err = ops.Sum(x, ops.ReduceOptions{Axes: []int{0}, KeepDims: true}); err != nil {
		return nil, err
	}
	if x, err = autograd.Permute(x, 0, 2, 1); err != nil { // (1, Dc, T)
		return nil, err
	}
	if x, err = x.Contiguous(); err != nil {
		return nil, err
	}
	if x, err = m.PreConv.forward(x); err != nil { // (1, latent, T)
		return nil, err
	}
	if x, err = autograd.Permute(x, 0, 2, 1); err != nil {
		return nil, err
	}
	if x, err = x.Contiguous(); err != nil {
		return nil, err
	}
	if x, err = m.InProj.Forward(x); err != nil {
		return nil, err
	}
	if x, err = c2wTransformer(x, m.Layers, m.Norm, cfg.NumHeads, cfg.NumKVHeads, cfg.HeadDim, cfg.RopeTheta, cfg.SlidingWindow, m.dev); err != nil {
		return nil, err
	}
	if x, err = m.OutProj.Forward(x); err != nil {
		return nil, err
	}
	if x, err = autograd.Permute(x, 0, 2, 1); err != nil { // (1, latent, T)
		return nil, err
	}
	if x, err = x.Contiguous(); err != nil {
		return nil, err
	}
	for _, u := range m.Up {
		if x, err = u.up.forward(x); err != nil {
			return nil, err
		}
		if x, err = u.next.forward(x); err != nil {
			return nil, err
		}
	}
	if x, err = m.In.forward(x); err != nil {
		return nil, err
	}
	for _, b := range m.Blocks {
		if x, err = b.snake.forward(x); err != nil {
			return nil, err
		}
		if x, err = b.up.forward(x); err != nil {
			return nil, err
		}
		for _, r := range b.res {
			h, err := r.s1.forward(x)
			if err != nil {
				return nil, err
			}
			if h, err = r.conv1.forward(h); err != nil {
				return nil, err
			}
			if h, err = r.s2.forward(h); err != nil {
				return nil, err
			}
			if h, err = r.conv2.forward(h); err != nil {
				return nil, err
			}
			if x, err = ops.Add(h, x); err != nil {
				return nil, err
			}
		}
	}
	if x, err = m.Snake.forward(x); err != nil {
		return nil, err
	}
	if x, err = m.Out.forward(x); err != nil {
		return nil, err
	}
	cpu, err := x.To(device.CPU())
	if err != nil {
		return nil, err
	}
	out := append([]float32(nil), tensor.MustSlice[float32](cpu)...)
	for i, v := range out {
		out[i] = min(max(v, -1), 1)
	}
	return out, nil
}

// ChunkedDecode decodes frames chunk at a time, each chunk with up to left
// frames of left context whose samples are dropped (chunked_decode; the
// tokenizer's decode uses 300 and 25).
func (m *Qwen3TTSCodec) ChunkedDecode(frames [][]int64, chunk, left int) ([]float32, error) {
	if chunk <= 0 || left < 0 {
		return nil, fmt.Errorf("qwen3-tts codec: chunk %d, left context %d", chunk, left)
	}
	T := len(frames)
	up := m.Cfg.TotalUpsample()
	var out []float32
	for start := 0; start < T; {
		end := min(start+chunk, T)
		ctx := start
		if start-left > 0 {
			ctx = left
		}
		w, err := m.Decode(frames[start-ctx : end])
		if err != nil {
			return nil, err
		}
		if skip := ctx * up; skip < len(w) {
			out = append(out, w[skip:]...)
		}
		start = end
	}
	return out, nil
}
