package models

import (
	"encoding/json"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"sort"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/hub"
	"github.com/sushvibez/light/nn"
	"github.com/sushvibez/light/ops"
	"github.com/sushvibez/light/tensor"
)

// Marian is transformers' MarianMTModel (Helsinki-NLP/opus-mt-*, the Marian
// NMT translation models): a BART-style post-LayerNorm encoder-decoder with
// fixed sinusoidal positions (sin in the first half of each vector, cos in
// the second, from position 0), token embeddings scaled by √d_model, no
// embedding LayerNorm, swish feed-forwards, the LM head tied to the shared
// embedding plus final_logits_bias. Generate runs greedy or beam search as
// MarianMTModel.generate does with the checkpoint's generation config.
type Marian struct {
	Cfg            MarianConfig
	EncEmb, DecEmb *nn.Embedding
	Pos            *tensor.Tensor // (MaxPos, D) sinusoids
	Enc, Dec       []*marianLayer
	LMHead         *nn.Linear
	dev            device.Device
}

// MarianConfig is what the port reads from config.json and
// generation_config.json.
type MarianConfig struct {
	VocabSize, DecoderVocab, DModel          int
	EncLayers, DecLayers, EncHeads, DecHeads int
	MaxPos                                   int
	Activation                               string
	ScaleEmbedding                           bool
	PadID, EOSID, DecoderStart               int
	// Generation defaults (generation_config.json, else config.json).
	NumBeams      int
	MaxLength     int
	LengthPenalty float64
	EarlyStopping string // "false", "true" or "never"
	ForcedEOS     int    // -1: none
	BadWords      [][]int
	Renormalize   bool
}

type marianLayer struct {
	Self, Cross                   *florence2BartAttn
	SelfNorm, CrossNorm, LastNorm idolNorm
	FC1, FC2                      *nn.Linear
}

// MarianCross holds the decoder's cross-attention keys and values, projected
// once from an encoder output.
type MarianCross struct{ K, V []*tensor.Tensor }

// MarianCache holds one sequence's decoder self-attention keys and values.
// Decode replaces its tensors rather than writing into them, so a copy
// (Clone) can branch a beam.
type MarianCache struct {
	K, V []*tensor.Tensor // (1, heads, Len, hd)
	Len  int
}

// Clone returns a cache that shares the tensors but not the slices.
func (c *MarianCache) Clone() *MarianCache {
	return &MarianCache{K: append([]*tensor.Tensor(nil), c.K...), V: append([]*tensor.Tensor(nil), c.V...), Len: c.Len}
}

type marianHFConfig struct {
	ModelType          string          `json:"model_type"`
	VocabSize          int             `json:"vocab_size"`
	DecoderVocab       int             `json:"decoder_vocab_size"`
	DModel             int             `json:"d_model"`
	EncLayers          int             `json:"encoder_layers"`
	DecLayers          int             `json:"decoder_layers"`
	EncHeads           int             `json:"encoder_attention_heads"`
	DecHeads           int             `json:"decoder_attention_heads"`
	MaxPos             int             `json:"max_position_embeddings"`
	Activation         string          `json:"activation_function"`
	ScaleEmbedding     *bool           `json:"scale_embedding"`
	NormalizeBefore    bool            `json:"normalize_before"`
	ShareEmbeddings    *bool           `json:"share_encoder_decoder_embeddings"`
	TieWordEmbeddings  *bool           `json:"tie_word_embeddings"`
	PadID              *int            `json:"pad_token_id"`
	EOSID              *int            `json:"eos_token_id"`
	DecoderStart       *int            `json:"decoder_start_token_id"`
	NumBeams           int             `json:"num_beams"`
	MaxLength          int             `json:"max_length"`
	LengthPenalty      *float64        `json:"length_penalty"`
	EarlyStopping      json.RawMessage `json:"early_stopping"`
	ForcedEOS          *int            `json:"forced_eos_token_id"`
	BadWords           [][]int         `json:"bad_words_ids"`
	RenormalizeLogits  *bool           `json:"renormalize_logits"`
	AddFinalLayerNorm  bool            `json:"add_final_layer_norm"`
	NormalizeEmbedding bool            `json:"normalize_embedding"`
}

// marianFile returns a file of a Marian checkpoint: a local folder or an HF
// repo (downloaded).
func marianFile(repo, name string) (string, error) {
	if st, err := os.Stat(repo); err == nil && st.IsDir() {
		p := filepath.Join(repo, name)
		_, err := os.Stat(p)
		return p, err
	}
	return hub.Download(repo, "main", name)
}

// LoadMarianConfig reads config.json and, over it, generation_config.json.
func LoadMarianConfig(repo string) (MarianConfig, bool, error) {
	path, err := marianFile(repo, "config.json")
	if err != nil {
		return MarianConfig{}, false, err
	}
	raw, err := os.ReadFile(path)
	if err != nil {
		return MarianConfig{}, false, err
	}
	var hf marianHFConfig
	if err := json.Unmarshal(raw, &hf); err != nil {
		return MarianConfig{}, false, fmt.Errorf("marian config: %w", err)
	}
	if hf.ModelType != "marian" {
		return MarianConfig{}, false, fmt.Errorf("marian: model_type %q", hf.ModelType)
	}
	if hf.NormalizeBefore || hf.AddFinalLayerNorm || hf.NormalizeEmbedding {
		return MarianConfig{}, false, fmt.Errorf("marian: pre-norm / extra LayerNorm variants are not supported")
	}
	if gp, err := marianFile(repo, "generation_config.json"); err == nil {
		if graw, err := os.ReadFile(gp); err == nil {
			_ = json.Unmarshal(graw, &hf) // generation settings override config.json's
		}
	}
	or := func(p *int, d int) int {
		if p == nil {
			return d
		}
		return *p
	}
	c := MarianConfig{
		VocabSize: hf.VocabSize, DecoderVocab: hf.DecoderVocab, DModel: hf.DModel,
		EncLayers: hf.EncLayers, DecLayers: hf.DecLayers, EncHeads: hf.EncHeads, DecHeads: hf.DecHeads,
		MaxPos: hf.MaxPos, Activation: hf.Activation, ScaleEmbedding: hf.ScaleEmbedding == nil || *hf.ScaleEmbedding,
		PadID: or(hf.PadID, hf.VocabSize-1), EOSID: or(hf.EOSID, 0),
		NumBeams: max(hf.NumBeams, 1), MaxLength: hf.MaxLength, LengthPenalty: 1, EarlyStopping: "false",
		ForcedEOS: or(hf.ForcedEOS, -1), BadWords: hf.BadWords,
		Renormalize: hf.RenormalizeLogits != nil && *hf.RenormalizeLogits,
	}
	c.DecoderStart = or(hf.DecoderStart, c.PadID)
	if c.DecoderVocab == 0 {
		c.DecoderVocab = c.VocabSize
	}
	if c.MaxLength == 0 {
		c.MaxLength = 512
	}
	if c.MaxPos == 0 {
		c.MaxPos = 512
	}
	if c.Activation == "" {
		c.Activation = "swish"
	}
	if hf.LengthPenalty != nil {
		c.LengthPenalty = *hf.LengthPenalty
	}
	switch s := string(hf.EarlyStopping); s {
	case "true", `"never"`:
		c.EarlyStopping = s
		if s == `"never"` {
			c.EarlyStopping = "never"
		}
	}
	shared := hf.ShareEmbeddings == nil || *hf.ShareEmbeddings
	return c, shared, nil
}

// marianSinusoids is MarianSinusoidalPositionalEmbedding's table: row p,
// column j < D/2 is sin(p / 10000^(2j/D)), column D/2 + j is cos of the same.
func marianSinusoids(n, d int) []float32 {
	out := make([]float32, n*d)
	half := (d + 1) / 2
	for p := range n {
		for j := range d {
			a := float64(p) / math.Pow(10000, float64(2*(j/2))/float64(d))
			if j%2 == 0 {
				out[p*d+j/2] = float32(math.Sin(a))
			} else {
				out[p*d+half+j/2] = float32(math.Cos(a))
			}
		}
	}
	return out
}

// LoadMarian loads a MarianMTModel (an HF repo such as
// Helsinki-NLP/opus-mt-en-hi, or a local folder; safetensors or
// pytorch_model.bin) onto dev at F32.
func LoadMarian(repo string, dev device.Device) (*Marian, error) {
	cfg, shared, err := LoadMarianConfig(repo)
	if err != nil {
		return nil, err
	}
	hf, err := loadCheckpointTensors(repo)
	if err != nil {
		return nil, fmt.Errorf("marian: %w", err)
	}
	l := &idolLoader{hf: hf, dev: dev}
	m := &Marian{Cfg: cfg, dev: dev}
	encName := "model.shared.weight"
	if _, ok := hf[encName]; !ok {
		encName = "model.encoder.embed_tokens.weight"
	}
	encW := l.param(encName)
	decW := encW
	if !shared {
		decW = l.param("model.decoder.embed_tokens.weight")
	}
	if l.err != nil {
		return nil, fmt.Errorf("marian: %w", l.err)
	}
	if m.EncEmb, err = nn.NewEmbeddingFromWeight(encW); err != nil {
		return nil, err
	}
	if m.DecEmb, err = nn.NewEmbeddingFromWeight(decW); err != nil {
		return nil, err
	}
	D := cfg.DModel
	if m.Pos, err = tensor.New(marianSinusoids(cfg.MaxPos, D), []int{cfg.MaxPos, D}, dev); err != nil {
		return nil, err
	}
	norm := func(name string) idolNorm {
		return idolNorm{W: l.param(name + ".weight"), B: l.param(name + ".bias"), Eps: 1e-5}
	}
	attn := func(p string, heads int) *florence2BartAttn {
		return &florence2BartAttn{Q: l.linear(p + ".q_proj"), K: l.linear(p + ".k_proj"), V: l.linear(p + ".v_proj"),
			O: l.linear(p + ".out_proj"), Heads: heads}
	}
	for i := range cfg.EncLayers {
		p := fmt.Sprintf("model.encoder.layers.%d", i)
		m.Enc = append(m.Enc, &marianLayer{Self: attn(p+".self_attn", cfg.EncHeads), SelfNorm: norm(p + ".self_attn_layer_norm"),
			FC1: l.linear(p + ".fc1"), FC2: l.linear(p + ".fc2"), LastNorm: norm(p + ".final_layer_norm")})
	}
	for i := range cfg.DecLayers {
		p := fmt.Sprintf("model.decoder.layers.%d", i)
		m.Dec = append(m.Dec, &marianLayer{Self: attn(p+".self_attn", cfg.DecHeads), SelfNorm: norm(p + ".self_attn_layer_norm"),
			Cross: attn(p+".encoder_attn", cfg.DecHeads), CrossNorm: norm(p + ".encoder_attn_layer_norm"),
			FC1: l.linear(p + ".fc1"), FC2: l.linear(p + ".fc2"), LastNorm: norm(p + ".final_layer_norm")})
	}
	if l.err != nil {
		return nil, fmt.Errorf("marian: %w", l.err)
	}
	if _, ok := hf["lm_head.weight"]; ok && !shared {
		if m.LMHead = l.linear("lm_head"); l.err != nil {
			return nil, fmt.Errorf("marian: %w", l.err)
		}
	} else if m.LMHead, err = nn.NewLinearTied(decW, false, dev); err != nil {
		return nil, err
	}
	V := m.LMHead.OutFeatures()
	if _, ok := hf["final_logits_bias"]; ok {
		b := l.host("final_logits_bias")
		if l.err != nil {
			return nil, fmt.Errorf("marian: %w", l.err)
		}
		if len(b) != V {
			return nil, fmt.Errorf("marian: final_logits_bias has %d values for %d tokens", len(b), V)
		}
		if m.LMHead.B, err = tensor.New(b, []int{V}, dev); err != nil {
			return nil, err
		}
	}
	m.Cfg.DecoderVocab = V
	return m, nil
}

// Device returns the device the weights live on.
func (m *Marian) Device() device.Device { return m.dev }

func (m *Marian) act(x *tensor.Tensor) (*tensor.Tensor, error) {
	switch m.Cfg.Activation {
	case "swish", "silu":
		return ops.SiLU(x)
	case "gelu":
		return ops.GeluErf(x)
	case "relu":
		return ops.Relu(x)
	case "gelu_new", "gelu_pytorch_tanh":
		return ops.Gelu(x)
	}
	return nil, fmt.Errorf("marian: activation %q not supported", m.Cfg.Activation)
}

func (l *marianLayer) ffn(o *iop, m *Marian, x *tensor.Tensor) *tensor.Tensor {
	h := o.add(x, o.lin(l.FC2, o.un(m.act, o.lin(l.FC1, x))))
	return o.ln(h, l.LastNorm.W, l.LastNorm.B, l.LastNorm.Eps)
}

// embed is the scaled token embedding plus the sinusoids from position
// past: (1, len(ids), D).
func (m *Marian) embed(o *iop, emb *nn.Embedding, ids []int32, past int) *tensor.Tensor {
	if o.err != nil {
		return nil
	}
	if past+len(ids) > m.Cfg.MaxPos {
		o.err = fmt.Errorf("marian: %d positions exceed max_position_embeddings %d", past+len(ids), m.Cfg.MaxPos)
		return nil
	}
	ids64 := make([]int64, len(ids))
	for i, id := range ids {
		if id < 0 || int(id) >= emb.NumEmbeddings() {
			o.err = fmt.Errorf("marian: token %d outside the %d-token vocabulary", id, emb.NumEmbeddings())
			return nil
		}
		ids64[i] = int64(id)
	}
	t := o.do(func() (*tensor.Tensor, error) { return tensor.New(ids64, []int{1, len(ids)}, m.dev) })
	x := o.do(func() (*tensor.Tensor, error) { return emb.Forward(t) })
	if m.Cfg.ScaleEmbedding {
		x = o.affine(x, math.Sqrt(float64(m.Cfg.DModel)), 0)
	}
	pos := o.reshape(o.narrow(m.Pos, 0, past, len(ids)), 1, len(ids), m.Cfg.DModel)
	return o.add(x, pos)
}

// Encode runs the encoder on source ids (</s> included): (1, len, D).
func (m *Marian) Encode(ids []int32) (*tensor.Tensor, error) {
	o := &iop{}
	x := m.embed(o, m.EncEmb, ids, 0)
	for _, l := range m.Enc {
		a := l.Self.attend(o, l.Self.split(o, o.lin(l.Self.Q, x)), l.Self.split(o, o.lin(l.Self.K, x)), l.Self.split(o, o.lin(l.Self.V, x)), nil)
		x = o.ln(o.add(x, a), l.SelfNorm.W, l.SelfNorm.B, l.SelfNorm.Eps)
		x = l.ffn(o, m, x)
	}
	return x, o.err
}

// Cross projects an encoder output to every decoder layer's
// cross-attention keys and values.
func (m *Marian) Cross(enc *tensor.Tensor) (*MarianCross, error) {
	o := &iop{}
	c := &MarianCross{}
	for _, l := range m.Dec {
		c.K = append(c.K, l.Cross.split(o, o.lin(l.Cross.K, enc)))
		c.V = append(c.V, l.Cross.split(o, o.lin(l.Cross.V, enc)))
	}
	return c, o.err
}

// Decode runs the decoder on ids after the cache's tokens and returns the
// logits (1, len(ids), V), final_logits_bias included.
func (m *Marian) Decode(cross *MarianCross, c *MarianCache, ids []int32) (*tensor.Tensor, error) {
	if c == nil || cross == nil {
		return nil, fmt.Errorf("marian: nil cache")
	}
	if c.K == nil {
		c.K, c.V = make([]*tensor.Tensor, len(m.Dec)), make([]*tensor.Tensor, len(m.Dec))
	}
	o := &iop{}
	S, past := len(ids), c.Len
	var mask *tensor.Tensor
	if S > 1 {
		mask = o.do(func() (*tensor.Tensor, error) { return nn.SlidingWindowMask(S, past+S, past+S, m.dev) })
	}
	x := m.embed(o, m.DecEmb, ids, past)
	for i, l := range m.Dec {
		k, v := l.Self.split(o, o.lin(l.Self.K, x)), l.Self.split(o, o.lin(l.Self.V, x))
		if c.K[i] != nil {
			k, v = o.cat(2, c.K[i], k), o.cat(2, c.V[i], v)
		}
		if o.err == nil {
			c.K[i], c.V[i] = k, v
		}
		a := l.Self.attend(o, l.Self.split(o, o.lin(l.Self.Q, x)), k, v, mask)
		x = o.ln(o.add(x, a), l.SelfNorm.W, l.SelfNorm.B, l.SelfNorm.Eps)
		a = l.Cross.attend(o, l.Cross.split(o, o.lin(l.Cross.Q, x)), cross.K[i], cross.V[i], nil)
		x = o.ln(o.add(x, a), l.CrossNorm.W, l.CrossNorm.B, l.CrossNorm.Eps)
		x = l.ffn(o, m, x)
	}
	if o.err != nil {
		return nil, o.err
	}
	c.Len += S
	return o.lin(m.LMHead, x), o.err
}

// lastRow returns the last position's logits on the host as float64.
func (m *Marian) lastRow(logits *tensor.Tensor) ([]float64, error) {
	t, err := logits.To(device.CPU())
	if err == nil {
		t, err = t.Contiguous()
	}
	if err != nil {
		return nil, err
	}
	all := tensor.MustSlice[float32](t)
	V := t.Dim(2)
	out := make([]float64, V)
	for i, v := range all[len(all)-V:] {
		out[i] = float64(v)
	}
	return out, nil
}

// MarianGenOptions steer Generate; zero values take the model's
// generation config.
type MarianGenOptions struct {
	NumBeams      int      // 1: greedy
	MaxLength     int      // whole decoder sequence, start token included
	LengthPenalty *float64 // beam search: score = sum log p / generated^LengthPenalty
}

// Generate translates the encoded source as MarianMTModel.generate does:
// from the decoder start token (<pad>), with bad_words_ids banned, </s>
// forced at max_length - 1, greedy for one beam and transformers' beam
// search otherwise (log-softmax scores renormalised after the processors,
// length penalty on finished hypotheses, the default early-stopping
// heuristic). It returns the whole sequence, start token included.
func (m *Marian) Generate(enc *tensor.Tensor, opt MarianGenOptions) ([]int32, error) {
	nb, maxLen, lp := m.Cfg.NumBeams, m.Cfg.MaxLength, m.Cfg.LengthPenalty
	if opt.NumBeams > 0 {
		nb = opt.NumBeams
	}
	if opt.MaxLength > 0 {
		maxLen = opt.MaxLength
	}
	if opt.LengthPenalty != nil {
		lp = *opt.LengthPenalty
	}
	maxLen = min(maxLen, m.Cfg.MaxPos)
	cross, err := m.Cross(enc)
	if err != nil {
		return nil, err
	}
	if nb <= 1 {
		return m.greedy(cross, maxLen)
	}
	return m.beam(cross, nb, maxLen, lp)
}

// process applies the logits processors to a row of scores for seq.
func (m *Marian) process(seq []int32, s []float64, maxLen int) {
	inf := math.Inf(-1)
	for _, bw := range m.Cfg.BadWords {
		if len(bw) == 0 {
			continue
		}
		pre := bw[:len(bw)-1]
		if len(pre) <= len(seq) {
			ok := true
			for i, t := range pre {
				if int(seq[len(seq)-len(pre)+i]) != t {
					ok = false
					break
				}
			}
			if ok && bw[len(bw)-1] < len(s) {
				s[bw[len(bw)-1]] = inf
			}
		}
	}
	if f := m.Cfg.ForcedEOS; f >= 0 && len(seq) == maxLen-1 {
		for i := range s {
			s[i] = inf
		}
		s[f] = 0
	}
}

func logSoftmax(s []float64) {
	mx := math.Inf(-1)
	for _, v := range s {
		mx = max(mx, v)
	}
	sum := 0.0
	for _, v := range s {
		sum += math.Exp(v - mx)
	}
	lse := mx + math.Log(sum)
	for i := range s {
		s[i] -= lse
	}
}

func (m *Marian) greedy(cross *MarianCross, maxLen int) ([]int32, error) {
	seq := []int32{int32(m.Cfg.DecoderStart)}
	c := &MarianCache{}
	next := seq
	for len(seq) < maxLen {
		logits, err := m.Decode(cross, c, next)
		if err != nil {
			return nil, err
		}
		s, err := m.lastRow(logits)
		if err != nil {
			return nil, err
		}
		m.process(seq, s, maxLen)
		tok := 0
		for i, v := range s {
			if v > s[tok] {
				tok = i
			}
		}
		seq = append(seq, int32(tok))
		if tok == m.Cfg.EOSID {
			break
		}
		next = []int32{int32(tok)}
	}
	return seq, nil
}

type marianCand struct {
	score float64
	seq   []int32
	beam  int // parent running beam
	hit   bool
}

// beam is transformers' _beam_search for one sequence.
func (m *Marian) beam(cross *MarianCross, nb, maxLen int, lp float64) ([]int32, error) {
	const neg = -1.0e9
	start := []int32{int32(m.Cfg.DecoderStart)}
	run := make([][]int32, nb)
	runScore := make([]float64, nb)
	caches := make([]*MarianCache, nb)
	for b := range nb {
		run[b] = start
		caches[b] = &MarianCache{}
		if b > 0 {
			runScore[b] = neg
		}
	}
	fin := make([][]int32, nb)
	finScore := make([]float64, nb)
	finDone := make([]bool, nb)
	for b := range nb {
		finScore[b] = neg
		fin[b] = start
	}
	unsat := true
	keep := 2 * nb
	curLen := 1
	var rows [][]float64
	for {
		// Next-token log-probabilities of every running beam. The first
		// step's beams are all the start token: decode it once.
		rows = rows[:0]
		for b := range nb {
			if curLen == 1 && b > 0 {
				c := caches[0].Clone()
				caches[b] = c
				rows = append(rows, append([]float64(nil), rows[0]...))
				continue
			}
			logits, err := m.Decode(cross, caches[b], run[b][len(run[b])-1:])
			if err != nil {
				return nil, err
			}
			s, err := m.lastRow(logits)
			if err != nil {
				return nil, err
			}
			logSoftmax(s)
			m.process(run[b], s, maxLen)
			if m.Cfg.Renormalize {
				logSoftmax(s)
			}
			rows = append(rows, s)
		}
		// The top 2·nb continuations over all beams.
		V := len(rows[0])
		type idx struct {
			v float64
			i int
		}
		all := make([]idx, 0, nb*V)
		for b, s := range rows {
			for t, v := range s {
				all = append(all, idx{v + runScore[b], b*V + t})
			}
		}
		sort.SliceStable(all, func(i, j int) bool { return all[i].v > all[j].v })
		cands := make([]marianCand, keep)
		allHit := true
		for k := range keep {
			b, t := all[k].i/V, all[k].i%V
			seq := append(append([]int32(nil), run[b]...), int32(t))
			hit := t == m.Cfg.EOSID || curLen+1 >= maxLen
			cands[k] = marianCand{score: all[k].v, seq: seq, beam: b, hit: hit}
			allHit = allHit && hit
		}
		// Running beams for the next step: the best that did not finish.
		order := make([]int, keep)
		for i := range order {
			order[i] = i
		}
		adj := func(i int) float64 {
			if cands[i].hit {
				return cands[i].score + neg
			}
			return cands[i].score
		}
		sort.SliceStable(order, func(i, j int) bool { return adj(order[i]) > adj(order[j]) })
		newRun := make([][]int32, nb)
		newCaches := make([]*MarianCache, nb)
		for j := range nb {
			c := cands[order[j]]
			newRun[j], runScore[j] = c.seq, adj(order[j])
			newCaches[j] = caches[c.beam].Clone()
		}
		// Finished hypotheses: the top nb candidates that hit a stop,
		// length-penalised, merged with the kept ones.
		type hyp struct {
			score float64
			seq   []int32
			done  bool
		}
		merged := make([]hyp, 0, nb+keep)
		for b := range nb {
			merged = append(merged, hyp{finScore[b], fin[b], finDone[b]})
		}
		allDone := true
		for _, d := range finDone {
			allDone = allDone && d
		}
		for k, c := range cands {
			s := c.score / math.Pow(float64(curLen+1-1), lp)
			justDone := c.hit && k < nb
			if allDone && m.Cfg.EarlyStopping == "true" {
				s += neg
			}
			if !unsat {
				s += neg
			}
			if !justDone {
				s += neg
			}
			merged = append(merged, hyp{s, c.seq, justDone})
		}
		sort.SliceStable(merged, func(i, j int) bool { return merged[i].score > merged[j].score })
		for b := range nb {
			fin[b], finScore[b], finDone[b] = merged[b].seq, merged[b].score, merged[b].done
		}
		run, caches = newRun, newCaches
		curLen++
		// Early-stop heuristic (early_stopping False / "never").
		best := float64(curLen - 1)
		if m.Cfg.EarlyStopping == "never" && lp > 0 {
			best = float64(maxLen - 1)
		}
		bestRunning := runScore[0] / math.Pow(best, lp)
		worst := math.Inf(1)
		for b := range nb {
			worst = min(worst, finScore[b])
		}
		improvable := false
		for b := range nb {
			w := neg
			if finDone[b] {
				w = worst
			}
			improvable = improvable || bestRunning > w
		}
		unsat = unsat && improvable
		allDone = true
		for _, d := range finDone {
			allDone = allDone && d
		}
		if !unsat || allHit || (allDone && m.Cfg.EarlyStopping == "true") {
			break
		}
	}
	return fin[0], nil
}
