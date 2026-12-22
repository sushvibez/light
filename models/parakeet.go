package models

import (
	"encoding/json"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"runtime"
	"sort"
	"sync"

	"github.com/sushvibez/light/audio"
	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/internal/simd"
	"github.com/sushvibez/light/nn"
	"github.com/sushvibez/light/safetensors"
	"github.com/sushvibez/light/tensor"
)

// Parakeet is an NVIDIA Parakeet speech-to-text checkpoint in transformers'
// layout (nvidia/parakeet-tdt-0.6b-v3 and the -ctc / -rnnt repos): a
// FastConformer encoder and one of three decoders, all greedy:
//
//   - parakeet_tdt: Token-and-Duration Transducer, the joint also predicts
//     how many encoder frames to skip;
//   - parakeet_rnnt: RNN Transducer (blank moves one frame on);
//   - parakeet_ctc: a 1×1 conv head, argmax, collapse repeats, drop blank.
//
// The encoder runs on the model's device; the transducer's LSTM prediction
// network and joint run on the host (one token at a time).
type Parakeet struct {
	Kind       string // "parakeet_tdt", "parakeet_rnnt" or "parakeet_ctc"
	Enc        *Conformer
	Trans      *Transducer // TDT / RNNT
	CTC        *nn.Linear  // CTC head, (V, D)
	VocabSize  int         // logits over tokens incl. blank
	Blank      int
	Durations  []int // TDT
	MaxSymbols int   // per encoder frame
}

// parakeetHFConfig is transformers' ParakeetTDTConfig / RNNTConfig /
// CTCConfig.
type parakeetHFConfig struct {
	ModelType     string `json:"model_type"`
	VocabSize     int    `json:"vocab_size"`
	BlankTokenID  *int   `json:"blank_token_id"`
	PadTokenID    *int   `json:"pad_token_id"`
	DecoderHidden int    `json:"decoder_hidden_size"`
	DecoderLayers int    `json:"num_decoder_layers"`
	HiddenAct     string `json:"hidden_act"`
	MaxSymbols    int    `json:"max_symbols_per_step"`
	Durations     []int  `json:"durations"`
	Encoder       struct {
		HiddenSize       int    `json:"hidden_size"`
		Layers           int    `json:"num_hidden_layers"`
		Heads            int    `json:"num_attention_heads"`
		FFN              int    `json:"intermediate_size"`
		HiddenAct        string `json:"hidden_act"`
		AttentionBias    *bool  `json:"attention_bias"`
		ConvolutionBias  *bool  `json:"convolution_bias"`
		ConvKernel       int    `json:"conv_kernel_size"`
		SubFactor        int    `json:"subsampling_factor"`
		SubChannels      int    `json:"subsampling_conv_channels"`
		NumMelBins       int    `json:"num_mel_bins"`
		SubKernel        int    `json:"subsampling_conv_kernel_size"`
		SubStride        int    `json:"subsampling_conv_stride"`
		ScaleInput       *bool  `json:"scale_input"`
		MaxPositionEmbed int    `json:"max_position_embeddings"`
	} `json:"encoder_config"`
}

func (h parakeetHFConfig) conformer() (ConformerConfig, error) {
	e := h.Encoder
	b := func(p *bool, def bool) bool {
		if p == nil {
			return def
		}
		return *p
	}
	c := ConformerConfig{
		NumMelBins: e.NumMelBins, Hidden: e.HiddenSize, Layers: e.Layers, Heads: e.Heads, FFN: e.FFN,
		ConvKernel: e.ConvKernel, SubsamplingFactor: e.SubFactor, SubsamplingChannels: e.SubChannels,
		SubsamplingKernel: e.SubKernel, Bias: b(e.AttentionBias, true), ConvBias: b(e.ConvolutionBias, true),
		ScaleInput: b(e.ScaleInput, true),
	}
	if c.ConvKernel == 0 {
		c.ConvKernel = 9
	}
	if c.SubsamplingFactor == 0 {
		c.SubsamplingFactor = 8
	}
	if c.SubsamplingChannels == 0 {
		c.SubsamplingChannels = 256
	}
	if c.SubsamplingKernel == 0 {
		c.SubsamplingKernel = 3
	}
	if c.NumMelBins == 0 {
		c.NumMelBins = 80
	}
	if e.SubStride != 0 && e.SubStride != 2 {
		return c, fmt.Errorf("parakeet: subsampling stride %d (only 2 is supported)", e.SubStride)
	}
	if e.HiddenAct != "" && e.HiddenAct != "silu" {
		return c, fmt.Errorf("parakeet: encoder activation %q (only silu)", e.HiddenAct)
	}
	if c.Hidden == 0 || c.Layers == 0 || c.Heads == 0 || c.FFN == 0 {
		return c, fmt.Errorf("parakeet: incomplete encoder_config %+v", e)
	}
	return c, nil
}

// readRepoOrDirJSON decodes a repo (or folder) file into v.
func readRepoOrDirJSON(repo, name string, v any) error {
	p, err := repoFile(repo, name)
	if err != nil {
		return err
	}
	raw, err := os.ReadFile(p)
	if err != nil {
		return err
	}
	if err := json.Unmarshal(raw, v); err != nil {
		return fmt.Errorf("%s: %w", name, err)
	}
	return nil
}

// loadRepoSafetensors reads every .safetensors of a folder, or a Hub
// repo's model.safetensors (single or sharded), on the CPU.
func loadRepoSafetensors(repo string) (map[string]*tensor.Tensor, error) {
	if !isLocalDir(repo) {
		return loadSafetensorsAuto(repo)
	}
	paths, _ := filepath.Glob(filepath.Join(repo, "*.safetensors"))
	if len(paths) == 0 {
		return nil, fmt.Errorf("no .safetensors in %s", repo)
	}
	sort.Strings(paths)
	t, _, err := safetensors.LoadFiles(paths, device.CPU())
	return t, err
}

// ParakeetModelType returns config.json's model_type for a repo or folder.
func ParakeetModelType(repo string) (string, error) {
	var c struct {
		ModelType string `json:"model_type"`
	}
	if err := readRepoOrDirJSON(repo, "config.json", &c); err != nil {
		return "", err
	}
	return c.ModelType, nil
}

// LoadParakeet loads a Parakeet repo or folder (config.json +
// model.safetensors in transformers' layout) with the encoder on dev.
func LoadParakeet(repo string, dev device.Device) (*Parakeet, error) {
	var hc parakeetHFConfig
	if err := readRepoOrDirJSON(repo, "config.json", &hc); err != nil {
		return nil, err
	}
	ec, err := hc.conformer()
	if err != nil {
		return nil, err
	}
	hf, err := loadRepoSafetensors(repo)
	if err != nil {
		return nil, fmt.Errorf("LoadParakeet: %w", err)
	}
	enc, err := loadConformer(ec, hf, "encoder.", dev)
	if err != nil {
		return nil, err
	}
	m := &Parakeet{Kind: hc.ModelType, Enc: enc, VocabSize: hc.VocabSize, MaxSymbols: hc.MaxSymbols}
	if m.MaxSymbols <= 0 {
		m.MaxSymbols = 10
	}
	w := &conformerWeights{hf: hf, dev: dev}
	switch hc.ModelType {
	case "parakeet_ctc":
		m.Blank = hc.VocabSize - 1
		if hc.PadTokenID != nil {
			m.Blank = *hc.PadTokenID
		}
		if m.CTC, err = w.linear("ctc_head", ec.Hidden, hc.VocabSize, true); err != nil {
			return nil, err
		}
	case "parakeet_tdt", "parakeet_rnnt":
		m.Blank = hc.VocabSize - 1
		if hc.BlankTokenID != nil {
			m.Blank = *hc.BlankTokenID
		}
		if hc.ModelType == "parakeet_tdt" {
			m.Durations = hc.Durations
			if len(m.Durations) == 0 {
				m.Durations = []int{0, 1, 2, 3, 4}
			}
		}
		if hc.HiddenAct != "" && hc.HiddenAct != "relu" {
			return nil, fmt.Errorf("parakeet: joint activation %q (only relu)", hc.HiddenAct)
		}
		if m.Trans, err = loadTransducer(w, ec.Hidden, hc.DecoderHidden, hc.DecoderLayers, hc.VocabSize); err != nil {
			return nil, err
		}
		head, err := loadJointHead(w, "joint.head", hc.DecoderHidden, hc.VocabSize+len(m.Durations))
		if err != nil {
			return nil, err
		}
		m.Trans.Heads = map[string]*JointHead{"": head}
	default:
		return nil, fmt.Errorf("LoadParakeet: model_type %q is not a Parakeet checkpoint", hc.ModelType)
	}
	enc.nParams += w.n
	return m, nil
}

// ParamCount counts every weight.
func (m *Parakeet) ParamCount() int { return m.Enc.ParamCount() }

// MelConfig is the matching front end (transformers' ParakeetFeatureExtractor).
func (m *Parakeet) MelConfig() audio.NeMoMelConfig {
	return audio.ParakeetMelConfig(m.Enc.Cfg.NumMelBins)
}

// Transcribe runs the encoder on (NumMelBins × frames) features and
// decodes greedily; the ids exclude blank.
func (m *Parakeet) Transcribe(mel []float32, frames int) ([]int64, error) {
	enc, err := m.Enc.Encode(mel, frames)
	if err != nil {
		return nil, err
	}
	return m.Decode(enc)
}

// Decode is the greedy decoder on encoder output (T, D).
func (m *Parakeet) Decode(enc *tensor.Tensor) ([]int64, error) {
	if m.CTC != nil {
		logits, err := m.CTC.Forward(enc)
		if err != nil {
			return nil, err
		}
		host, err := kHost(logits)
		if err != nil {
			return nil, err
		}
		return ctcGreedy(host, m.VocabSize, nil, m.Blank), nil
	}
	proj, err := m.Trans.ProjectEncoder(enc)
	if err != nil {
		return nil, err
	}
	head := m.Trans.Heads[""]
	if m.Durations != nil {
		ids, _ := m.Trans.GreedyTDT(proj, head, m.VocabSize, m.Blank, m.Durations, m.MaxSymbols, m.Blank)
		return ids, nil
	}
	ids, _ := m.Trans.GreedyRNNT(proj, head, m.Blank, m.MaxSymbols, m.Blank, nil)
	return ids, nil
}

// ctcGreedy is argmax per frame over the columns cols (nil: all V), then
// collapse repeats and drop blank; ids are column positions.
func ctcGreedy(logits []float32, V int, cols []int, blank int) []int64 {
	T := len(logits) / V
	var out []int64
	prev := -1
	row := make([]float32, 0, V)
	for t := range T {
		r := logits[t*V : (t+1)*V]
		if cols != nil {
			row = row[:0]
			for _, c := range cols {
				row = append(row, r[c])
			}
			r = row
		}
		k := argmax(r)
		if k != prev && k != blank {
			out = append(out, int64(k))
		}
		prev = k
	}
	return out
}

// Transducer is the RNN-T / TDT prediction network (embedding, stacked
// LSTM, projection) and joint (encoder projection + prediction projection,
// ReLU, one or more output heads), host-side except the encoder projection.
type Transducer struct {
	Hidden, Layers, Joint int
	EmbRows               int
	Emb                   []float32   // (EmbRows, Hidden)
	Wih, Whh, B           [][]float32 // per layer: (4H, in), (4H, H), b_ih + b_hh
	PredW, PredB          []float32   // decoder_projector (Joint, Hidden)
	EncProj               *nn.Linear  // encoder_projector (D → Joint), on the device
	Heads                 map[string]*JointHead
}

// JointHead is one output layer of the joint (Rows × Joint).
type JointHead struct {
	Rows int
	W, B []float32
}

func loadJointHead(w *conformerWeights, name string, J, rows int) (*JointHead, error) {
	W, err := w.host(name+".weight", rows*J)
	if err != nil {
		return nil, err
	}
	B, err := w.host(name+".bias", rows)
	if err != nil {
		return nil, err
	}
	return &JointHead{Rows: rows, W: W, B: B}, nil
}

func loadTransducer(w *conformerWeights, D, H, layers, embRows int) (*Transducer, error) {
	if H == 0 {
		H = 640
	}
	if layers == 0 {
		layers = 2
	}
	t := &Transducer{Hidden: H, Layers: layers, Joint: H}
	if e, ok := w.hf["decoder.embedding.weight"]; ok {
		embRows = e.Dim(0)
	}
	t.EmbRows = embRows
	var err error
	if t.Emb, err = w.host("decoder.embedding.weight", embRows*H); err != nil {
		return nil, err
	}
	for l := range layers {
		in := H
		wih, err := w.host(fmt.Sprintf("decoder.lstm.weight_ih_l%d", l), 4*H*in)
		if err != nil {
			return nil, err
		}
		whh, err := w.host(fmt.Sprintf("decoder.lstm.weight_hh_l%d", l), 4*H*H)
		if err != nil {
			return nil, err
		}
		b := make([]float32, 4*H)
		for _, n := range []string{"bias_ih", "bias_hh"} {
			name := fmt.Sprintf("decoder.lstm.%s_l%d", n, l)
			if !w.has(name) {
				continue
			}
			v, err := w.host(name, 4*H)
			if err != nil {
				return nil, err
			}
			for i := range b {
				b[i] += v[i]
			}
		}
		t.Wih, t.Whh, t.B = append(t.Wih, wih), append(t.Whh, whh), append(t.B, b)
	}
	if t.PredW, err = w.host("decoder.decoder_projector.weight", H*H); err != nil {
		return nil, err
	}
	if t.PredB, err = w.host("decoder.decoder_projector.bias", H); err != nil {
		return nil, err
	}
	if t.EncProj, err = w.linear("encoder_projector", D, H, true); err != nil {
		return nil, err
	}
	return t, nil
}

// ProjectEncoder applies the joint's encoder projection to (T, D) and
// returns the (T, Joint) rows on the host.
func (t *Transducer) ProjectEncoder(enc *tensor.Tensor) ([]float32, error) {
	p, err := t.EncProj.Forward(enc)
	if err != nil {
		return nil, err
	}
	return kHost(p)
}

// predState is the LSTM (h, c) per layer plus the projected output.
type predState struct {
	h, c [][]float32
	out  []float32 // decoder_projector(h_last), Joint
}

func (t *Transducer) zeroState() *predState {
	s := &predState{}
	for range t.Layers {
		s.h = append(s.h, make([]float32, t.Hidden))
		s.c = append(s.c, make([]float32, t.Hidden))
	}
	return s
}

// step feeds token tok (an embedding row) through the prediction network
// from state s and returns the new state.
func (t *Transducer) step(tok int, s *predState) (*predState, error) {
	if tok < 0 || tok >= t.EmbRows {
		return nil, fmt.Errorf("transducer: token %d outside the %d-row embedding", tok, t.EmbRows)
	}
	H := t.Hidden
	x := t.Emb[tok*H : (tok+1)*H]
	ns := &predState{}
	g := make([]float32, 4*H)
	tmp := make([]float32, 4*H)
	for l := range t.Layers {
		matVec(g, t.Wih[l], x, 4*H, len(x), t.B[l])
		matVec(tmp, t.Whh[l], s.h[l], 4*H, H, nil)
		h, c := make([]float32, H), make([]float32, H)
		for i := range H {
			ig := sigmoid32(g[i] + tmp[i])
			fg := sigmoid32(g[H+i] + tmp[H+i])
			gg := float32(math.Tanh(float64(g[2*H+i] + tmp[2*H+i])))
			og := sigmoid32(g[3*H+i] + tmp[3*H+i])
			c[i] = fg*s.c[l][i] + ig*gg
			h[i] = og * float32(math.Tanh(float64(c[i])))
		}
		ns.h, ns.c = append(ns.h, h), append(ns.c, c)
		x = h
	}
	ns.out = make([]float32, t.Joint)
	matVec(ns.out, t.PredW, x, t.Joint, H, t.PredB)
	return ns, nil
}

// joint returns head(relu(enc + pred)) into out (head.Rows).
func (t *Transducer) joint(out, enc, pred []float32, head *JointHead, buf []float32) {
	for i := range buf {
		v := enc[i] + pred[i]
		if v < 0 {
			v = 0
		}
		buf[i] = v
	}
	matVec(out, head.W, buf, head.Rows, t.Joint, head.B)
}

// GreedyTDT is NeMo's greedy TDT decoding over projected encoder rows
// (T × Joint): at each step the joint gives token logits (the first
// vocab columns) and duration logits (the rest); a token other than blank
// is emitted and fed to the prediction network, and the frame pointer
// moves on by the predicted duration (at least 1 after a blank, and 1
// after maxSymbols tokens at one frame). start is the prediction
// network's first input (the blank id). Returns the tokens and the frame
// each was emitted at.
func (t *Transducer) GreedyTDT(enc []float32, head *JointHead, vocab, blank int, durations []int, maxSymbols, start int) ([]int64, []int) {
	J := t.Joint
	T := len(enc) / J
	logits := make([]float32, head.Rows)
	buf := make([]float32, J)
	st, err := t.step(start, t.zeroState())
	if err != nil {
		return nil, nil
	}
	var ids []int64
	var at []int
	for f := 0; f < T; {
		symbols := 0
		for {
			t.joint(logits, enc[f*J:(f+1)*J], st.out, head, buf)
			k := argmax(logits[:vocab])
			d := durations[argmax(logits[vocab:])]
			if k == blank {
				f += max(d, 1)
				break
			}
			ids = append(ids, int64(k))
			at = append(at, f)
			if st, err = t.step(k, st); err != nil {
				return ids, at
			}
			symbols++
			if d > 0 {
				f += d
				break
			}
			if symbols >= maxSymbols {
				f++
				break
			}
		}
	}
	return ids, at
}

// GreedyRNNT is greedy RNN-T decoding: per frame, emit tokens until blank
// (or maxSymbols tokens), then move one frame on. cols maps the head's
// rows to token ids fed back to the prediction network (nil: identity);
// start is the first input of the prediction network.
func (t *Transducer) GreedyRNNT(enc []float32, head *JointHead, blank, maxSymbols, start int, feed func(int) int) ([]int64, []int) {
	J := t.Joint
	T := len(enc) / J
	logits := make([]float32, head.Rows)
	buf := make([]float32, J)
	st, err := t.step(start, t.zeroState())
	if err != nil {
		return nil, nil
	}
	var ids []int64
	var at []int
	for f := range T {
		for range maxSymbols {
			t.joint(logits, enc[f*J:(f+1)*J], st.out, head, buf)
			k := argmax(logits)
			if k == blank {
				break
			}
			ids = append(ids, int64(k))
			at = append(at, f)
			in := k
			if feed != nil {
				in = feed(k)
			}
			if st, err = t.step(in, st); err != nil {
				return ids, at
			}
		}
	}
	return ids, at
}

// matVec sets out = W·x (+ b) for row-major W (rows × cols), split over
// goroutines when large.
func matVec(out, W, x []float32, rows, cols int, b []float32) {
	do := func(lo, hi int) {
		for r := lo; r < hi; r++ {
			v := simd.Dot(x[:cols], W[r*cols:(r+1)*cols])
			if b != nil {
				v += b[r]
			}
			out[r] = v
		}
	}
	workers := min(runtime.GOMAXPROCS(0), rows*cols/(1<<16))
	if workers <= 1 {
		do(0, rows)
		return
	}
	var wg sync.WaitGroup
	for k := range workers {
		wg.Go(func() { do(k*rows/workers, (k+1)*rows/workers) })
	}
	wg.Wait()
}
