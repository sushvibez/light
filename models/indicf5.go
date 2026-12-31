package models

import (
	"bufio"
	"bytes"
	"encoding/json"
	"fmt"
	"math"
	"math/rand/v2"
	"os"
	"strconv"
	"strings"
	"unicode"

	"github.com/sushvibez/light/audio"
	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/ops"
	"github.com/sushvibez/light/safetensors"
	"github.com/sushvibez/light/tensor"
)

// IndicF5Repo is AI4Bharat's IndicF5 (MIT, gated on the Hub): F5-TTS's
// flow-matching DiT trained on 11 Indian languages, decoding through the
// 24 kHz mel Vocos it ships in the same file.
const IndicF5Repo = "ai4bharat/IndicF5"

// IndicF5Vocos is the mel layout F5-TTS's utils_infer.py fixes (24 kHz,
// n_fft 1024, hop 256, 100 mels): charactr/vocos-mel-24khz's.
var IndicF5Vocos = VocosConfig{SampleRate: 24000, NFFT: 1024, HopLength: 256, NMels: 100, Padding: "center"}

// IndicF5Config holds the DiT's sizes (read from the weights).
type IndicF5Config struct {
	Dim, Depth, Heads, DimHead, FFDim int
	TextDim, ConvLayers, MelDim       int
	TextRows                          int // text embedding rows: the vocabulary + the filler 0
}

// IndicF5 is F5-TTS's CFM sampler around its DiT (f5_tts/model/cfm.py,
// backbones/dit.py), with the character vocabulary and the vocoder.
type IndicF5 struct {
	Cfg   IndicF5Config
	Vocos *Vocos
	Vocab map[string]int
	dev   device.Device

	textEmb    []float32 // (TextRows, TextDim), host
	textBlocks []*f5ConvNeXt
	timeIn     *kLinear
	timeOut    *kLinear
	projX      *kLinear    // input_embed.proj's noisy-mel columns, with the bias
	projCond   *kLinear    // its cond-mel columns
	projText   *kLinear    // its text columns
	posConv    [2][]*kConv // ConvPositionEmbedding: two grouped convolutions, one kConv per group
	blocks     []*f5Block
	normOut    *kLinear
	projOut    *kLinear
	invFreq    []float32 // the rotary frequencies (head 0's dim_head)
	ones       *tensor.Tensor
	zeros      *tensor.Tensor
	textOnes   *tensor.Tensor
	textZeros  *tensor.Tensor
}

// f5ConvNeXt is ConvNeXtV2Block: depthwise conv, LayerNorm, pointwise MLP
// with GELU and global response normalization, residual.
type f5ConvNeXt struct {
	dw          *kDWConv
	norm        *kLN
	pw1, pw2    *kLinear
	gamma, beta *tensor.Tensor
}

// f5Block is DiTBlock: adaLN-Zero modulated attention and feed-forward.
type f5Block struct {
	ada        *kLinear
	q, k, v, o *kLinear
	ff1, ff2   *kLinear
}

// indicF5Prefix finds the DiT's key prefix in a checkpoint: the released
// model.safetensors stores the torch.compile'd EMA model.
func indicF5Prefix(hf map[string]*tensor.Tensor) (string, error) {
	for _, p := range []string{"ema_model._orig_mod.transformer.", "ema_model.transformer.", "transformer."} {
		if _, ok := hf[p+"proj_out.weight"]; ok {
			return p, nil
		}
	}
	return "", fmt.Errorf("indicf5: no F5-TTS DiT in the checkpoint (proj_out.weight)")
}

// LoadIndicF5 loads ai4bharat/IndicF5 (or a folder with model.safetensors
// and checkpoints/vocab.txt or vocab.txt) with the Vocos stored beside the
// DiT (else charactr/vocos-mel-24khz).
func LoadIndicF5(repo string, dev device.Device) (*IndicF5, error) {
	w, err := repoFile(repo, "model.safetensors")
	if err != nil {
		return nil, err
	}
	vocab, err := repoFile(repo, "checkpoints/vocab.txt")
	if err != nil {
		if vocab, err = repoFile(repo, "vocab.txt"); err != nil {
			return nil, err
		}
	}
	return LoadIndicF5Files(w, vocab, IndicF5Vocos, dev)
}

// IsIndicF5Repo reports whether repo is an IndicF5 checkpoint: config.json
// model_type inf5.
func IsIndicF5Repo(repo string) bool {
	p, err := repoFile(repo, "config.json")
	if err != nil {
		return false
	}
	raw, err := os.ReadFile(p)
	if err != nil {
		return false
	}
	var head struct {
		ModelType string `json:"model_type"`
	}
	return json.Unmarshal(raw, &head) == nil && head.ModelType == "inf5"
}

// IndicF5Prompt is the model card's example reference clip (Punjabi,
// female, 8 s at 48 kHz) and IndicF5PromptText its transcript: the voice
// Light speaks in when no reference is given.
const (
	IndicF5Prompt     = "prompts/PAN_F_HAPPY_00001.wav"
	IndicF5PromptText = "ਭਹੰਪੀ ਵਿੱਚ ਸਮਾਰਕਾਂ ਦੇ ਭਵਨ ਨਿਰਮਾਣ ਕਲਾ ਦੇ ਵੇਰਵੇ ਗੁੰਝਲਦਾਰ ਅਤੇ ਹੈਰਾਨ ਕਰਨ ਵਾਲੇ ਹਨ, ਜੋ ਮੈਨੂੰ ਖੁਸ਼ ਕਰਦੇ  ਹਨ।"
)

// LoadIndicF5Prompt reads the card's reference clip from repo: mono
// samples, their rate and the transcript.
func LoadIndicF5Prompt(repo string) ([]float32, int, string, error) {
	p, err := repoFile(repo, IndicF5Prompt)
	if err != nil {
		return nil, 0, "", err
	}
	x, rate, err := audio.ReadWAV(p)
	return x, rate, IndicF5PromptText, err
}

// ReadF5Vocab reads an F5-TTS vocab.txt: one token per line, the line's
// index its id (get_tokenizer "custom": each line minus its last
// character).
func ReadF5Vocab(path string) (map[string]int, error) {
	raw, err := os.ReadFile(path)
	if err != nil {
		return nil, err
	}
	m := map[string]int{}
	r := bufio.NewReader(bytes.NewReader(raw))
	for i := 0; ; i++ {
		line, err := r.ReadString('\n')
		if line == "" && err != nil {
			break
		}
		rs := []rune(line)
		if len(rs) == 0 {
			continue
		}
		m[string(rs[:len(rs)-1])] = i
		if err != nil {
			break
		}
	}
	return m, nil
}

// LoadIndicF5Files builds the model from a safetensors checkpoint, its
// vocab.txt and the vocoder's mel layout (the vocoder's widths are read
// from the weights).
func LoadIndicF5Files(weights, vocab string, vc VocosConfig, dev device.Device) (*IndicF5, error) {
	hf, _, err := safetensors.LoadFiles([]string{weights}, device.CPU())
	if err != nil {
		return nil, err
	}
	m := &IndicF5{dev: dev}
	if m.Vocab, err = ReadF5Vocab(vocab); err != nil {
		return nil, err
	}
	p, err := indicF5Prefix(hf)
	if err != nil {
		return nil, err
	}
	l := &kokoroLoader{hf: hf, dev: dev}
	c := &m.Cfg
	shape := func(name string) []int {
		if t, ok := hf[name]; ok {
			return t.Shape().Dims()
		}
		return nil
	}
	po := shape(p + "proj_out.weight")
	c.MelDim, c.Dim = po[0], po[1]
	for l.has(p + "transformer_blocks." + strconv.Itoa(c.Depth) + ".attn.to_q.weight") {
		c.Depth++
	}
	for l.has(p + "text_embed.text_blocks." + strconv.Itoa(c.ConvLayers) + ".dwconv.weight") {
		c.ConvLayers++
	}
	te := shape(p + "text_embed.text_embed.weight")
	c.TextRows, c.TextDim = te[0], te[1]
	if m.invFreq, _, err = l.host(p + "rotary_embed.inv_freq"); err != nil {
		return nil, err
	}
	c.DimHead = 2 * len(m.invFreq)
	inner := shape(p + "transformer_blocks.0.attn.to_q.weight")[0]
	c.Heads = inner / c.DimHead
	c.FFDim = shape(p + "transformer_blocks.0.ff.ff.0.0.weight")[0]
	if c.Depth == 0 || c.Heads*c.DimHead != inner {
		return nil, fmt.Errorf("indicf5: unexpected sizes %+v", *c)
	}
	if len(m.Vocab)+1 != c.TextRows {
		return nil, fmt.Errorf("indicf5: vocab.txt has %d tokens, the text embedding %d rows (want vocab + 1)", len(m.Vocab), c.TextRows)
	}

	if m.textEmb, _, err = l.host(p + "text_embed.text_embed.weight"); err != nil {
		return nil, err
	}
	for i := range c.ConvLayers {
		q := p + "text_embed.text_blocks." + strconv.Itoa(i) + "."
		b := &f5ConvNeXt{}
		if b.dw, err = l.dwConv(q+"dwconv.", 3, 1); err != nil {
			return nil, err
		}
		if b.norm, err = l.ln(q+"norm.", "weight", "bias", 1e-6); err != nil {
			return nil, err
		}
		if b.pw1, err = l.linear(q + "pwconv1."); err != nil {
			return nil, err
		}
		if b.pw2, err = l.linear(q + "pwconv2."); err != nil {
			return nil, err
		}
		g, _, err := l.host(q + "grn.gamma")
		if err != nil {
			return nil, err
		}
		be, _, err := l.host(q + "grn.beta")
		if err != nil {
			return nil, err
		}
		if b.gamma, err = l.up(g, len(g)); err != nil {
			return nil, err
		}
		if b.beta, err = l.up(be, len(be)); err != nil {
			return nil, err
		}
		m.textBlocks = append(m.textBlocks, b)
	}
	if m.timeIn, err = l.linear(p + "time_embed.time_mlp.0."); err != nil {
		return nil, err
	}
	if m.timeOut, err = l.linear(p + "time_embed.time_mlp.2."); err != nil {
		return nil, err
	}
	// input_embed.proj over cat(x, cond, text): split by columns.
	pw, pd, err := l.host(p + "input_embed.proj.weight")
	if err != nil {
		return nil, err
	}
	pb, _, err := l.host(p + "input_embed.proj.bias")
	if err != nil {
		return nil, err
	}
	if pd[1] != 2*c.MelDim+c.TextDim {
		return nil, fmt.Errorf("indicf5: input projection is %v, want %d inputs", pd, 2*c.MelDim+c.TextDim)
	}
	if m.projX, err = f5LinearCols(l, pw, pd[0], pd[1], 0, c.MelDim, pb); err != nil {
		return nil, err
	}
	if m.projCond, err = f5LinearCols(l, pw, pd[0], pd[1], c.MelDim, c.MelDim, nil); err != nil {
		return nil, err
	}
	if m.projText, err = f5LinearCols(l, pw, pd[0], pd[1], 2*c.MelDim, c.TextDim, nil); err != nil {
		return nil, err
	}
	for j, idx := range []string{"0", "2"} {
		q := p + "input_embed.conv_pos_embed.conv1d." + idx + "."
		w, d, err := l.host(q + "weight")
		if err != nil {
			return nil, err
		}
		b, _, err := l.host(q + "bias")
		if err != nil {
			return nil, err
		}
		cout, cpg, k := d[0], d[1], d[2]
		for g := range cout / cpg {
			cv, err := l.newConv(w[g*cpg*cpg*k:(g+1)*cpg*cpg*k], b[g*cpg:(g+1)*cpg], cpg, cpg, k, 1, k/2, 1)
			if err != nil {
				return nil, err
			}
			m.posConv[j] = append(m.posConv[j], cv)
		}
	}
	for i := range c.Depth {
		q := p + "transformer_blocks." + strconv.Itoa(i) + "."
		b := &f5Block{}
		for _, x := range []struct {
			dst  **kLinear
			name string
		}{{&b.ada, "attn_norm.linear."}, {&b.q, "attn.to_q."}, {&b.k, "attn.to_k."}, {&b.v, "attn.to_v."},
			{&b.o, "attn.to_out.0."}, {&b.ff1, "ff.ff.0.0."}, {&b.ff2, "ff.ff.2."}} {
			if *x.dst, err = l.linear(q + x.name); err != nil {
				return nil, err
			}
		}
		m.blocks = append(m.blocks, b)
	}
	if l.has(p + "long_skip_connection.weight") {
		return nil, fmt.Errorf("indicf5: long_skip_connection is not supported")
	}
	if m.normOut, err = l.linear(p + "norm_out.linear."); err != nil {
		return nil, err
	}
	if m.projOut, err = l.linear(p + "proj_out."); err != nil {
		return nil, err
	}
	if m.ones, m.zeros, err = f5OnesZeros(l, c.Dim); err != nil {
		return nil, err
	}

	// The vocoder stored beside the DiT, else charactr/vocos-mel-24khz.
	vp := ""
	for _, x := range []string{"vocoder._orig_mod.", "vocoder."} {
		if _, ok := hf[x+"head.out.weight"]; ok {
			vp = x
		}
	}
	if vp == "" {
		if m.Vocos, err = LoadVocos(VocosRepo, dev); err != nil {
			return nil, err
		}
	} else {
		vs := map[string]*tensor.Tensor{}
		for k, t := range hf {
			if strings.HasPrefix(k, vp) {
				vs[strings.TrimPrefix(k, vp)] = t
			}
		}
		vc.Dim = vs["backbone.embed.weight"].Dim(0)
		vc.IntermediateDim = vs["backbone.convnext.0.pwconv1.weight"].Dim(0)
		vc.NumLayers = 0
		for {
			if _, ok := vs["backbone.convnext."+strconv.Itoa(vc.NumLayers)+".dwconv.weight"]; !ok {
				break
			}
			vc.NumLayers++
		}
		if m.Vocos, err = LoadVocosTensors(vc, vs, dev); err != nil {
			return nil, err
		}
	}
	if m.Vocos.Cfg.NMels != c.MelDim {
		return nil, fmt.Errorf("indicf5: the vocoder has %d mels, the DiT %d", m.Vocos.Cfg.NMels, c.MelDim)
	}
	if m.Vocos.fb == nil {
		return nil, fmt.Errorf("indicf5: the vocoder has no mel filterbank for the reference audio")
	}
	return m, nil
}

func f5OnesZeros(l *kokoroLoader, n int) (*tensor.Tensor, *tensor.Tensor, error) {
	o := make([]float32, n)
	for i := range o {
		o[i] = 1
	}
	ones, err := l.up(o, n)
	if err != nil {
		return nil, nil, err
	}
	zeros, err := l.up(make([]float32, n), n)
	return ones, zeros, err
}

// f5LinearCols is a Linear over columns [c0, c0+n) of a (out, in) weight.
func f5LinearCols(l *kokoroLoader, w []float32, out, in, c0, n int, b []float32) (*kLinear, error) {
	wt := make([]float32, n*out)
	for o := range out {
		for i := range n {
			wt[i*out+o] = w[o*in+c0+i]
		}
	}
	lin := &kLinear{}
	var err error
	if lin.wt, err = l.up(wt, n, out); err != nil {
		return nil, err
	}
	if b != nil {
		if lin.b, err = l.up(b, out); err != nil {
			return nil, err
		}
	}
	return lin, nil
}

// ---------------------------------------------------------------------------
// Text

// f5Translate is convert_char_to_pinyin's custom_trans.
var f5Translate = strings.NewReplacer(";", ",", "“", `"`, "”", `"`, "‘", "'", "’", "'")

// f5DictWords are the all-ASCII words of jieba's dictionary (it keeps
// them whole).
var f5DictWords = []string{"AT&T", "c++", "C++", "c#", "C#"}

func f5HanASCII(r rune) bool { // jieba's re_han_default, ASCII part
	return r < 128 && (r >= 'a' && r <= 'z' || r >= 'A' && r <= 'Z' || r >= '0' && r <= '9' || strings.ContainsRune("+#&._%-", r))
}

func isASCIIAlnum(b byte) bool {
	return b >= 'a' && b <= 'z' || b >= 'A' && b <= 'Z' || b >= '0' && b <= '9'
}

// f5SplitASCII is how jieba cuts a run of [a-zA-Z0-9+#&._%-] that holds
// no dictionary word: finalseg's re_skip, [a-zA-Z0-9]+(?:\.\d+)?%?, whole,
// any other character alone.
func f5SplitASCII(s string) []string {
	var out []string
	for i := 0; i < len(s); {
		if !isASCIIAlnum(s[i]) {
			out = append(out, s[i:i+1])
			i++
			continue
		}
		j := i
		for j < len(s) && isASCIIAlnum(s[j]) {
			j++
		}
		if j+1 < len(s) && s[j] == '.' && s[j+1] >= '0' && s[j+1] <= '9' {
			j++
			for j < len(s) && s[j] >= '0' && s[j] <= '9' {
				j++
			}
		}
		if j < len(s) && s[j] == '%' {
			j++
		}
		out = append(out, s[i:j])
		i = j
	}
	return out
}

// f5Segments is jieba.cut for text without Chinese characters: runs of
// re_han_default's ASCII characters cut as above (the dictionary's ASCII
// words kept whole), "\r\n" and each other character alone.
func f5Segments(text string) []string {
	var out []string
	rs := []rune(text)
	for i := 0; i < len(rs); {
		if f5HanASCII(rs[i]) {
			j := i
			for j < len(rs) && f5HanASCII(rs[j]) {
				j++
			}
			run := string(rs[i:j])
			for run != "" {
				k, w := -1, ""
				for _, d := range f5DictWords {
					if p := strings.Index(run, d); p >= 0 && (k < 0 || p < k) {
						k, w = p, d
					}
				}
				if k < 0 {
					out = append(out, f5SplitASCII(run)...)
					break
				}
				out = append(out, f5SplitASCII(run[:k])...)
				out = append(out, w)
				run = run[k+len(w):]
			}
			i = j
			continue
		}
		if rs[i] == '\r' && i+1 < len(rs) && rs[i+1] == '\n' {
			out = append(out, "\r\n")
			i += 2
			continue
		}
		out = append(out, string(rs[i]))
		i++
	}
	return out
}

// F5Chars is F5-TTS's convert_char_to_pinyin for text without Chinese
// characters (IndicF5's case): the text character by character after its
// quote and semicolon substitutions, with a space before a multi-character
// ASCII segment unless one of ` :'"` precedes it. Chinese characters are
// kept as they are (the pinyin conversion is not ported).
func F5Chars(text string) []string {
	var out []string
	for _, seg := range f5Segments(f5Translate.Replace(text)) {
		if len(seg) == len([]rune(seg)) { // pure ASCII
			if len(out) > 0 && len(seg) > 1 && !strings.Contains(" :'\"", out[len(out)-1]) {
				out = append(out, " ")
			}
			for _, r := range seg {
				out = append(out, string(r))
			}
			continue
		}
		for _, r := range seg {
			out = append(out, string(r))
		}
	}
	return out
}

// TextIDs maps text to vocabulary ids (list_str_to_idx: unknown characters
// are 0, the space's id).
func (m *IndicF5) TextIDs(text string) []int {
	chars := F5Chars(text)
	ids := make([]int, len(chars))
	for i, c := range chars {
		ids[i] = m.Vocab[c]
	}
	return ids
}

// ---------------------------------------------------------------------------
// The DiT

func f32(x float64) float32 { return float32(x) }

// textEmbed is TextEmbedding.forward for seqLen frames: ids+1 (0 is the
// filler) cut or padded to seqLen, all filler when drop, plus the
// precomputed sinusoidal positions, then the ConvNeXt-V2 blocks: (N, TextDim).
func (m *IndicF5) textEmbed(ids []int, seqLen int, drop bool) (*tensor.Tensor, error) {
	D := m.Cfg.TextDim
	x := make([]float32, seqLen*D)
	half := D / 2
	freqs := make([]float32, half)
	for j := range half {
		e := f32(float64(2*j)) / f32(float64(D))
		freqs[j] = f32(1 / float64(f32(math.Pow(10000, float64(e)))))
	}
	for n := range seqLen {
		id := 0
		if !drop && n < len(ids) {
			id = ids[n] + 1
		}
		if id < 0 || id >= m.Cfg.TextRows {
			return nil, fmt.Errorf("indicf5: text id %d outside the vocabulary", id-1)
		}
		pos := min(n, 4095)
		row := m.textEmb[id*D : (id+1)*D]
		for j := range half {
			a := f32(float64(pos)) * freqs[j]
			x[n*D+j] = row[j] + f32(math.Cos(float64(a)))
			x[n*D+half+j] = row[half+j] + f32(math.Sin(float64(a)))
		}
	}
	h, err := tensor.New(x, []int{seqLen, D}, m.dev)
	if err != nil {
		return nil, err
	}
	for _, b := range m.textBlocks {
		if h, err = b.forward(h); err != nil {
			return nil, err
		}
	}
	return h, nil
}

func (b *f5ConvNeXt) forward(x *tensor.Tensor) (*tensor.Tensor, error) {
	N, C := x.Dim(0), x.Dim(1)
	c, err := transposeC(x)
	if err != nil {
		return nil, err
	}
	if c, err = c.Reshape(1, C, N); err != nil {
		return nil, err
	}
	if c, err = b.dw.forward(c); err != nil {
		return nil, err
	}
	if c, err = transposeC(c); err != nil {
		return nil, err
	}
	if c, err = c.Reshape(N, C); err != nil {
		return nil, err
	}
	if c, err = b.norm.forward(c); err != nil {
		return nil, err
	}
	if c, err = b.pw1.forward(c); err != nil {
		return nil, err
	}
	if c, err = ops.GeluErf(c); err != nil {
		return nil, err
	}
	// GRN: ‖x‖₂ over the sequence per channel, divided by its channel mean.
	sq, err := ops.Sqr(c)
	if err != nil {
		return nil, err
	}
	g, err := ops.Sum(sq, ops.ReduceOptions{Axes: []int{0}, KeepDims: true})
	if err != nil {
		return nil, err
	}
	if g, err = ops.Sqrt(g); err != nil {
		return nil, err
	}
	mean, err := ops.Mean(g, ops.ReduceOptions{Axes: []int{1}, KeepDims: true})
	if err != nil {
		return nil, err
	}
	if mean, err = ops.Affine(mean, 1, 1e-6); err != nil {
		return nil, err
	}
	nx, err := ops.Div(g, mean)
	if err != nil {
		return nil, err
	}
	y, err := ops.Mul(c, nx)
	if err != nil {
		return nil, err
	}
	if y, err = ops.Mul(y, b.gamma); err != nil {
		return nil, err
	}
	if y, err = ops.Add(y, b.beta); err != nil {
		return nil, err
	}
	if y, err = ops.Add(y, c); err != nil {
		return nil, err
	}
	if y, err = b.pw2.forward(y); err != nil {
		return nil, err
	}
	return ops.Add(x, y)
}

// timeEmbed is TimestepEmbedding: the 256-wide sinusoidal embedding of
// 1000·t (sin then cos), then Linear, SiLU, Linear: (1, Dim).
func (m *IndicF5) timeEmbed(t float32) (*tensor.Tensor, error) {
	in := m.timeIn.wt.Dim(0)
	half := in / 2
	e := f32(-(math.Log(10000) / float64(half-1)))
	v := make([]float32, in)
	s := f32(1000) * t
	for j := range half {
		a := s * f32(math.Exp(float64(f32(float64(j))*e)))
		v[j] = f32(math.Sin(float64(a)))
		v[half+j] = f32(math.Cos(float64(a)))
	}
	x, err := tensor.New(v, []int{1, in}, m.dev)
	if err != nil {
		return nil, err
	}
	if x, err = m.timeIn.forward(x); err != nil {
		return nil, err
	}
	if x, err = ops.SiLU(x); err != nil {
		return nil, err
	}
	return m.timeOut.forward(x)
}

// f5Rope holds x_transformers' rotary tables for N positions on the first
// dim_head channels of q and k (F5-TTS rotates before splitting heads, so
// only head 0 turns), GPT-J interleaved pairs: cos and ±sin per channel.
type f5Rope struct {
	cos, sin *tensor.Tensor // (N, rot); sin carries rotate_half's signs
	rot      int
}

func (m *IndicF5) rope(N int) (*f5Rope, error) {
	R := 2 * len(m.invFreq)
	cs := make([]float32, N*R)
	sn := make([]float32, N*R)
	for n := range N {
		for j, f := range m.invFreq {
			a := float64(f32(float64(n)) * f)
			c, s := f32(math.Cos(a)), f32(math.Sin(a))
			cs[n*R+2*j], cs[n*R+2*j+1] = c, c
			sn[n*R+2*j], sn[n*R+2*j+1] = -s, s
		}
	}
	r := &f5Rope{rot: R}
	var err error
	if r.cos, err = tensor.New(cs, []int{N, R}, m.dev); err != nil {
		return nil, err
	}
	r.sin, err = tensor.New(sn, []int{N, R}, m.dev)
	return r, err
}

// apply is apply_rotary_pos_emb on (N, inner): t·cos + rotate_half(t)·sin
// on the first rot channels, the rest unchanged.
func (r *f5Rope) apply(x *tensor.Tensor) (*tensor.Tensor, error) {
	N, W := x.Dim(0), x.Dim(1)
	head, err := x.Narrow(1, 0, r.rot)
	if err != nil {
		return nil, err
	}
	if head, err = head.Contiguous(); err != nil {
		return nil, err
	}
	sw, err := head.Reshape(N, r.rot/2, 2)
	if err != nil {
		return nil, err
	}
	if sw, err = ops.Flip(sw, 2); err != nil { // (x1, x0) per pair
		return nil, err
	}
	if sw, err = sw.Reshape(N, r.rot); err != nil {
		return nil, err
	}
	a, err := ops.Mul(head, r.cos)
	if err != nil {
		return nil, err
	}
	b, err := ops.Mul(sw, r.sin)
	if err != nil {
		return nil, err
	}
	if a, err = ops.Add(a, b); err != nil {
		return nil, err
	}
	if W == r.rot {
		return a, nil
	}
	rest, err := x.Narrow(1, r.rot, W-r.rot)
	if err != nil {
		return nil, err
	}
	if rest, err = rest.Contiguous(); err != nil {
		return nil, err
	}
	return ops.Concat([]*tensor.Tensor{a, rest}, 1)
}

// f5Attention is softmax(q·kᵀ/√dh)·v over (N, H·dh) projections, heads
// in groups that bound the score matrix.
func f5Attention(q, k, v *tensor.Tensor, H int) (*tensor.Tensor, error) {
	N, W := q.Dim(0), q.Dim(1)
	dh := W / H
	heads := func(t *tensor.Tensor) (*tensor.Tensor, error) {
		r, err := t.Reshape(N, H, dh)
		if err != nil {
			return nil, err
		}
		if r, err = r.Permute(1, 0, 2); err != nil {
			return nil, err
		}
		return r.Contiguous()
	}
	var err error
	if q, err = heads(q); err != nil {
		return nil, err
	}
	if k, err = heads(k); err != nil {
		return nil, err
	}
	if v, err = heads(v); err != nil {
		return nil, err
	}
	g := max(1, min(H, (1<<25)/max(1, N*N)))
	scale := 1 / math.Sqrt(float64(dh))
	var outs []*tensor.Tensor
	for h0 := 0; h0 < H; h0 += g {
		n := min(g, H-h0)
		qh, err := q.Narrow(0, h0, n)
		if err != nil {
			return nil, err
		}
		kh, err := k.Narrow(0, h0, n)
		if err != nil {
			return nil, err
		}
		vh, err := v.Narrow(0, h0, n)
		if err != nil {
			return nil, err
		}
		if qh, err = contig(qh); err != nil {
			return nil, err
		}
		if vh, err = contig(vh); err != nil {
			return nil, err
		}
		kt, err := transposeC(kh)
		if err != nil {
			return nil, err
		}
		sc, err := ops.MatMul(qh, kt)
		if err != nil {
			return nil, err
		}
		if sc, err = ops.Affine(sc, scale, 0); err != nil {
			return nil, err
		}
		if sc, err = ops.Softmax(sc, -1); err != nil {
			return nil, err
		}
		o, err := ops.MatMul(sc, vh)
		if err != nil {
			return nil, err
		}
		outs = append(outs, o)
	}
	o := outs[0]
	if len(outs) > 1 {
		if o, err = ops.Concat(outs, 0); err != nil {
			return nil, err
		}
	}
	if o, err = o.Permute(1, 0, 2); err != nil {
		return nil, err
	}
	if o, err = o.Contiguous(); err != nil {
		return nil, err
	}
	return o.Reshape(N, W)
}

// modulate is norm(x)·(1 + scale) + shift with an affine-free LayerNorm.
func (m *IndicF5) modulate(x, scale1, shift *tensor.Tensor) (*tensor.Tensor, error) {
	x, err := contig(x)
	if err != nil {
		return nil, err
	}
	n, err := ops.LayerNorm(x, m.ones, m.zeros, 1e-6)
	if err != nil {
		return nil, err
	}
	if n, err = ops.Mul(n, scale1); err != nil {
		return nil, err
	}
	return ops.Add(n, shift)
}

// f5Step holds one time step's conditioning: the time embedding's SiLU and
// each block's six modulation vectors, the final two (1 + scale where a
// scale).
type f5Step struct {
	mods  [][6]*tensor.Tensor // shift, 1+scale, gate (attention); shift, 1+scale, gate (MLP)
	final [2]*tensor.Tensor   // 1+scale, shift
}

func (m *IndicF5) step(t float32) (*f5Step, error) {
	te, err := m.timeEmbed(t)
	if err != nil {
		return nil, err
	}
	st, err := ops.SiLU(te)
	if err != nil {
		return nil, err
	}
	D := m.Cfg.Dim
	chunk := func(e *tensor.Tensor, i int, plus1 bool) (*tensor.Tensor, error) {
		c, err := e.Narrow(1, i*D, D)
		if err != nil {
			return nil, err
		}
		if c, err = c.Contiguous(); err != nil {
			return nil, err
		}
		if plus1 {
			return ops.Affine(c, 1, 1)
		}
		return c, nil
	}
	s := &f5Step{}
	for _, b := range m.blocks {
		e, err := b.ada.forward(st)
		if err != nil {
			return nil, err
		}
		var mv [6]*tensor.Tensor
		for i := range 6 {
			if mv[i], err = chunk(e, i, i == 1 || i == 4); err != nil {
				return nil, err
			}
		}
		s.mods = append(s.mods, mv)
	}
	e, err := m.normOut.forward(st)
	if err != nil {
		return nil, err
	}
	if s.final[0], err = chunk(e, 0, true); err != nil {
		return nil, err
	}
	if s.final[1], err = chunk(e, 1, false); err != nil {
		return nil, err
	}
	return s, nil
}

// posConvForward is ConvPositionEmbedding on (N, D): two grouped
// convolutions with Mish, added to the input.
func (m *IndicF5) posConvForward(h *tensor.Tensor) (*tensor.Tensor, error) {
	N, D := h.Dim(0), h.Dim(1)
	c, err := transposeC(h)
	if err != nil {
		return nil, err
	}
	if c, err = c.Reshape(1, D, N); err != nil {
		return nil, err
	}
	for _, convs := range m.posConv {
		cpg := D / len(convs)
		parts := make([]*tensor.Tensor, len(convs))
		for g, cv := range convs {
			x, err := c.Narrow(1, g*cpg, cpg)
			if err != nil {
				return nil, err
			}
			if x, err = x.Contiguous(); err != nil {
				return nil, err
			}
			if parts[g], err = cv.forward(x); err != nil {
				return nil, err
			}
		}
		if c, err = ops.Concat(parts, 1); err != nil {
			return nil, err
		}
		if c, err = ops.Mish(c); err != nil {
			return nil, err
		}
	}
	if c, err = c.Reshape(D, N); err != nil {
		return nil, err
	}
	if c, err = transposeC(c); err != nil {
		return nil, err
	}
	return ops.Add(c, h)
}

// velocity is the DiT's flow prediction for x (N, mel) given the
// precomputed context ctx = proj(cond, text) of one CFG branch.
func (m *IndicF5) velocity(x, ctx *tensor.Tensor, s *f5Step, r *f5Rope) (*tensor.Tensor, error) {
	h, err := m.projX.forward(x)
	if err != nil {
		return nil, err
	}
	if h, err = ops.Add(h, ctx); err != nil {
		return nil, err
	}
	if h, err = m.posConvForward(h); err != nil {
		return nil, err
	}
	for i, b := range m.blocks {
		mv := s.mods[i]
		n, err := m.modulate(h, mv[1], mv[0])
		if err != nil {
			return nil, err
		}
		q, err := b.q.forward(n)
		if err != nil {
			return nil, err
		}
		k, err := b.k.forward(n)
		if err != nil {
			return nil, err
		}
		v, err := b.v.forward(n)
		if err != nil {
			return nil, err
		}
		if q, err = r.apply(q); err != nil {
			return nil, err
		}
		if k, err = r.apply(k); err != nil {
			return nil, err
		}
		a, err := f5Attention(q, k, v, m.Cfg.Heads)
		if err != nil {
			return nil, err
		}
		if a, err = b.o.forward(a); err != nil {
			return nil, err
		}
		if a, err = ops.Mul(a, mv[2]); err != nil {
			return nil, err
		}
		if h, err = ops.Add(h, a); err != nil {
			return nil, err
		}
		if n, err = m.modulate(h, mv[4], mv[3]); err != nil {
			return nil, err
		}
		f, err := b.ff1.forward(n)
		if err != nil {
			return nil, err
		}
		if f, err = ops.Gelu(f); err != nil {
			return nil, err
		}
		if f, err = b.ff2.forward(f); err != nil {
			return nil, err
		}
		if f, err = ops.Mul(f, mv[5]); err != nil {
			return nil, err
		}
		if h, err = ops.Add(h, f); err != nil {
			return nil, err
		}
	}
	if h, err = m.modulate(h, s.final[0], s.final[1]); err != nil {
		return nil, err
	}
	return m.projOut.forward(h)
}

// context is input_embed.proj's cond and text part (N, Dim) for one CFG
// branch: the cond mel (N, mel; nil = zeros) and the text ids.
func (m *IndicF5) context(cond []float32, ids []int, N int, drop bool) (*tensor.Tensor, error) {
	te, err := m.textEmbed(ids, N, drop)
	if err != nil {
		return nil, err
	}
	ctx, err := m.projText.forward(te)
	if err != nil {
		return nil, err
	}
	if cond == nil {
		return ctx, nil
	}
	c, err := tensor.New(cond, []int{N, m.Cfg.MelDim}, m.dev)
	if err != nil {
		return nil, err
	}
	if c, err = m.projCond.forward(c); err != nil {
		return nil, err
	}
	return ops.Add(ctx, c)
}

// ---------------------------------------------------------------------------
// Sampling

// IndicF5Options are the sampling settings (infer_process's defaults:
// DefaultIndicF5Options).
type IndicF5Options struct {
	Steps     int     // NFE (32)
	CFG       float64 // classifier-free guidance strength (2)
	Sway      float64 // sway sampling coefficient (-1); NaN: none
	Speed     float64 // speaking rate for the duration estimate (1)
	TargetRMS float64 // the reference is raised to this RMS (0.1)
	Seed      uint64  // the noise's seed when Noise is nil
	// Noise, when set, is y0 for each call to Sample: duration × mel values.
	Noise func(duration, mel int) []float32
	// Trace, when set, receives every ODE state (step 0 is the noise).
	Trace func(step int, x []float32)
}

// DefaultIndicF5Options are F5-TTS's utils_infer.py defaults.
func DefaultIndicF5Options() IndicF5Options {
	return IndicF5Options{Steps: 32, CFG: 2, Sway: -1, Speed: 1, TargetRMS: 0.1}
}

// IndicF5Times is the ODE's time grid: linspace(0, 1, steps+1), then sway
// sampling t + coef·(cos(π/2·t) − 1 + t), in float32 as torch. The
// float32() around products stop arm64 fusing them into FMAs.
func IndicF5Times(steps int, sway float64) []float32 {
	t := make([]float32, steps+1)
	step := f32(1 / float64(steps))
	for i := range t {
		// torch.linspace: start + i·step for the first half, end − (steps−i)·step after.
		if i < (steps+1)/2 {
			t[i] = f32(float64(i)) * step
		} else {
			t[i] = 1 - float32(f32(float64(steps-i))*step)
		}
	}
	if !math.IsNaN(sway) {
		c, hp := f32(sway), f32(math.Pi/2)
		for i, x := range t {
			cs := f32(math.Cos(float64(hp * x)))
			t[i] = x + float32(c*(cs-1+x))
		}
	}
	return t
}

// Sample is CFM.sample for one utterance: cond is the reference mel
// (condFrames, mel) row-major, ids the text tokens (reference transcript
// and text to speak); it returns the (frames, mel) result with the
// reference frames restored and the frame count (duration, at least the
// conditioned length + 1, at most 4096).
func (m *IndicF5) Sample(cond []float32, condFrames int, ids []int, duration int, o IndicF5Options) ([]float32, int, error) {
	C := m.Cfg.MelDim
	if len(cond) != condFrames*C {
		return nil, 0, fmt.Errorf("indicf5: cond has %d values, want %d x %d", len(cond), condFrames, C)
	}
	if o.Steps <= 0 {
		return nil, 0, fmt.Errorf("indicf5: steps must be positive")
	}
	lens := max(condFrames, len(ids))
	N := min(max(lens+1, duration), 4096)
	if lens > N {
		lens = N
	}
	condP := make([]float32, N*C)
	copy(condP, cond[:min(condFrames, N)*C])
	var y0 []float32
	if o.Noise != nil {
		y0 = o.Noise(N, C)
	} else {
		r := rand.New(rand.NewPCG(o.Seed, 0x6635))
		y0 = make([]float32, N*C)
		for i := range y0 {
			y0[i] = float32(r.NormFloat64())
		}
	}
	if len(y0) != N*C {
		return nil, 0, fmt.Errorf("indicf5: noise has %d values, want %d x %d", len(y0), N, C)
	}
	ctxC, err := m.context(condP, ids, N, false)
	if err != nil {
		return nil, 0, err
	}
	var ctxU *tensor.Tensor
	if o.CFG >= 1e-5 {
		if ctxU, err = m.context(nil, ids, N, true); err != nil {
			return nil, 0, err
		}
	}
	r, err := m.rope(N)
	if err != nil {
		return nil, 0, err
	}
	y, err := tensor.New(y0, []int{N, C}, m.dev)
	if err != nil {
		return nil, 0, err
	}
	if o.Trace != nil {
		o.Trace(0, y0)
	}
	ts := IndicF5Times(o.Steps, o.Sway)
	for i := range o.Steps {
		s, err := m.step(ts[i])
		if err != nil {
			return nil, 0, err
		}
		v, err := m.velocity(y, ctxC, s, r)
		if err != nil {
			return nil, 0, err
		}
		if ctxU != nil {
			u, err := m.velocity(y, ctxU, s, r)
			if err != nil {
				return nil, 0, err
			}
			d, err := ops.Sub(v, u)
			if err != nil {
				return nil, 0, err
			}
			if d, err = ops.Affine(d, float64(f32(o.CFG)), 0); err != nil {
				return nil, 0, err
			}
			if v, err = ops.Add(v, d); err != nil {
				return nil, 0, err
			}
		}
		if v, err = ops.Affine(v, float64(ts[i+1]-ts[i]), 0); err != nil {
			return nil, 0, err
		}
		if y, err = ops.Add(y, v); err != nil {
			return nil, 0, err
		}
		if o.Trace != nil {
			h, err := kHost(y)
			if err != nil {
				return nil, 0, err
			}
			o.Trace(i+1, h)
		}
	}
	out, err := kHost(y)
	if err != nil {
		return nil, 0, err
	}
	copy(out, condP[:lens*C]) // torch.where(cond_mask, cond, out)
	return out, N, nil
}

// f5RMS is sqrt(mean(x²)) in float32 as torch.
func f5RMS(x []float32) float32 {
	var s float64
	for _, v := range x {
		s += float64(v) * float64(v)
	}
	return f32(math.Sqrt(s / float64(max(1, len(x)))))
}

// F5RefText is preprocess_ref_audio_text's transcript rule: the reference
// text ends with ". " (or "。").
func F5RefText(s string) string {
	if !strings.HasSuffix(s, ". ") && !strings.HasSuffix(s, "。") {
		if strings.HasSuffix(s, ".") {
			s += " "
		} else {
			s += ". "
		}
	}
	return s
}

// Generate is infer_batch_process for one text: refAudio at the vocoder's
// rate (mono), refText as F5RefText leaves it (a space is added after a
// 1-byte last character, as there). It returns the audio of genText and
// its mel (mel, frames) row-major.
func (m *IndicF5) Generate(refAudio []float32, refText, genText string, o IndicF5Options) ([]float32, []float32, int, error) {
	rms := f5RMS(refAudio)
	audio := refAudio
	if tr := f32(o.TargetRMS); rms < tr {
		audio = make([]float32, len(refAudio))
		for i, v := range refAudio {
			audio[i] = v * tr / rms
		}
	}
	return m.generate(audio, rms, refText, genText, o)
}

// generate is Generate on the reference already brought to the target RMS
// (and resampled), rms its RMS before that.
func (m *IndicF5) generate(audio []float32, rms float32, refText, genText string, o IndicF5Options) ([]float32, []float32, int, error) {
	if refText == "" {
		return nil, nil, 0, fmt.Errorf("indicf5: the reference audio's transcript is empty")
	}
	if r := []rune(refText); len(string(r[len(r)-1])) == 1 {
		refText += " "
	}
	hop := m.Vocos.Cfg.HopLength
	tr := f32(o.TargetRMS)
	mel, frames, err := m.Vocos.Mel(audio)
	if err != nil {
		return nil, nil, 0, err
	}
	C := m.Cfg.MelDim
	cond := make([]float32, frames*C)
	for c := range C {
		for f := range frames {
			cond[f*C+c] = mel[c*frames+f]
		}
	}
	ids := m.TextIDs(refText + genText)
	refLen := len(audio) / hop
	speed := o.Speed
	if speed == 0 {
		speed = 1
	}
	refBytes, genBytes := len(refText), len(genText)
	duration := refLen + int(float64(refLen)/float64(refBytes)*float64(genBytes)/speed)
	out, N, err := m.Sample(cond, frames, ids, duration, o)
	if err != nil {
		return nil, nil, 0, err
	}
	if refLen >= N {
		return nil, nil, 0, fmt.Errorf("indicf5: nothing generated after the reference (%d frames of %d)", refLen, N)
	}
	gf := N - refLen
	gm := make([]float32, C*gf)
	for f := range gf {
		for c := range C {
			gm[c*gf+f] = out[(refLen+f)*C+c]
		}
	}
	wave, err := m.Vocos.Decode(gm, gf)
	if err != nil {
		return nil, nil, 0, err
	}
	if rms < tr {
		for i := range wave {
			wave[i] = wave[i] * rms / tr
		}
	}
	return wave, gm, gf, nil
}

// ---------------------------------------------------------------------------
// Long text, the reference clip, loudness

// f5SplitAfter are chunk_text's split points: ASCII punctuation followed by
// whitespace (consumed), or right after full-width punctuation.
const f5SplitASCIIPunct, f5SplitWidePunct = ";:,.!?", "；：，。！？"

// F5ChunkText is utils_infer.chunk_text: sentences split at the
// punctuation above, packed into chunks of at most maxChars UTF-8 bytes
// (a space after a sentence whose last character is one byte).
func F5ChunkText(text string, maxChars int) []string {
	rs := []rune(text)
	var sentences []string
	start := 0
	for i := 1; i <= len(rs); i++ {
		prev := rs[i-1]
		if strings.ContainsRune(f5SplitASCIIPunct, prev) && i < len(rs) && unicode.IsSpace(rs[i]) {
			j := i
			for j < len(rs) && unicode.IsSpace(rs[j]) {
				j++
			}
			sentences = append(sentences, string(rs[start:i]))
			start, i = j, j
			continue
		}
		if strings.ContainsRune(f5SplitWidePunct, prev) {
			sentences = append(sentences, string(rs[start:i]))
			start = i
		}
	}
	sentences = append(sentences, string(rs[start:]))
	var chunks []string
	cur := ""
	withSpace := func(s string) string {
		if r := []rune(s); len(r) > 0 && len(string(r[len(r)-1])) == 1 {
			return s + " "
		}
		return s
	}
	for _, s := range sentences {
		if len(cur)+len(s) <= maxChars {
			cur += withSpace(s)
		} else {
			if cur != "" {
				chunks = append(chunks, strings.TrimSpace(cur))
			}
			cur = withSpace(s)
		}
	}
	if cur != "" {
		chunks = append(chunks, strings.TrimSpace(cur))
	}
	return chunks
}

// F5RemoveSilenceEdges is utils_infer.remove_silence_edges: leading
// silence cut in 10 ms chunks under −42 dBFS (pydub's
// detect_leading_silence), then trailing milliseconds at or under −42
// dBFS, counted off duration_seconds in steps of 0.001 s as there.
func F5RemoveSilenceEdges(a audio.Segment) audio.Segment {
	const thr = -42.0
	a = a.Slice(audio.DetectLeadingSilence(a, thr, 10), a.Len())
	d := a.DurationSeconds()
	for i := a.Len() - 1; i >= 0; i-- {
		if a.At(i).DBFS() > thr {
			break
		}
		d -= 0.001
	}
	return a.Slice(0, int(d*1000))
}

// F5PreprocessRef is preprocess_ref_audio_text's clip handling (IndicF5's
// copy of utils_infer, clip_short on): the clip rebuilt from its
// split_on_silence pieces (1 s silences under −50 dBFS, 1 s kept around
// them) stopping before the piece that takes it past 15 s once it holds
// over 6 s; if that is still over 15 s, the same with 100 ms silences
// under −40 dBFS; if still over 15 s, cut at 15 s. Then the edges'
// silence is removed and 50 ms of silence appended. Joins go through
// pydub's AudioSegment.silent (11025 Hz), so a clip at a lower rate comes
// back at 11025 Hz, as there.
func F5PreprocessRef(a audio.Segment) (audio.Segment, error) {
	build := func(minSil int, thresh float64) (audio.Segment, error) {
		w := audio.Silent(0, 11025)
		for _, s := range audio.SplitOnSilence(a, minSil, thresh, 1000, 10) {
			if w.Len() > 6000 {
				j, err := audio.Append(w, s)
				if err != nil {
					return w, err
				}
				if j.Len() > 15000 {
					break
				}
			}
			var err error
			if w, err = audio.Append(w, s); err != nil {
				return w, err
			}
		}
		return w, nil
	}
	w, err := build(1000, -50)
	if err != nil {
		return w, err
	}
	if w.Len() > 15000 {
		if w, err = build(100, -40); err != nil {
			return w, err
		}
	}
	if w.Len() > 15000 {
		w = w.Slice(0, 15000)
	}
	return audio.Append(F5RemoveSilenceEdges(w), audio.Silent(50, 11025))
}

// F5CrossFade is infer_batch_process's join of the chunks' audio: each
// next wave cross-faded over min(0.15 s, both lengths) with numpy's
// linspace ramps. Ramped samples are float64 there (and the whole wave
// once any is), so the result is float64 with double reporting whether
// numpy's would be. Products are rounded (float64()) before the adds, as
// numpy does, so arm64 does not fuse them.
func F5CrossFade(waves [][]float32, rate int) (out []float64, double bool) {
	for _, v := range waves[0] {
		out = append(out, float64(v))
	}
	for _, w := range waves[1:] {
		cf := min(int(0.15*float64(rate)), len(out), len(w))
		if cf <= 0 {
			for _, v := range w {
				out = append(out, float64(v))
			}
			continue
		}
		double = true
		base := len(out) - cf
		var step float64
		if cf > 1 {
			step = 1 / float64(cf-1)
		}
		for j := range cf {
			fo, fi := float64(float64(j)*-step)+1, float64(j)*step // np.linspace: i·step + start
			if cf > 1 && j == cf-1 {
				fo, fi = 0, 1
			}
			out[base+j] = float64(out[base+j]*fo) + float64(float64(w[j])*fi)
		}
		for _, v := range w[cf:] {
			out = append(out, float64(v))
		}
	}
	return out, double
}

// F5CleanOutput is INF5Model.forward's last steps: the wave written as
// 16-bit PCM by soundfile, split_on_silence (1 s silences under −50
// dBFS, 500 ms kept) and the pieces joined, then a gain to −20 dBFS with
// pydub's apply_gain. It returns the 16-bit samples over 32768.
func F5CleanOutput(wave []float64, double bool, rate int) ([]float32, error) {
	var q []int32
	if double {
		q = audio.SoundfilePCM16Double(wave)
	} else {
		w := make([]float32, len(wave))
		for i, v := range wave {
			w[i] = float32(v)
		}
		q = audio.SoundfilePCM16(w)
	}
	seg := audio.Segment{Samples: q, Channels: 1, Rate: rate, Width: 2}
	out := audio.Silent(0, 11025)
	for _, s := range audio.SplitOnSilence(seg, 1000, -50, 500, 10) {
		var err error
		if out, err = audio.Append(out, s); err != nil {
			return nil, err
		}
	}
	return out.ApplyGain(-20 - out.DBFS()).Float(), nil
}

// Speak is IndicF5's inference (INF5Model.forward with remove_sil): the
// reference clip (mono at refRate, taken as 16-bit PCM) cleaned up as
// preprocess_ref_audio_text does, its transcript, the text split into
// chunks sized by the reference's characters per second, the reference
// brought to the target RMS and resampled to 24 kHz with torchaudio's
// sinc resampler, each chunk generated with seed o.Seed + i and
// cross-faded over 0.15 s, then F5CleanOutput's silence removal and −20
// dBFS.
func (m *IndicF5) Speak(ref []float32, refRate int, refText, text string, o IndicF5Options) ([]float32, error) {
	if strings.TrimSpace(refText) == "" {
		return nil, fmt.Errorf("indicf5: give the reference audio's transcript (the model clones that clip's voice)")
	}
	seg, err := F5PreprocessRef(audio.SegmentFromFloat(ref, refRate))
	if err != nil {
		return nil, err
	}
	ref, refRate = seg.Float(), seg.Rate
	refText = F5RefText(refText)
	sec := float64(len(ref)) / float64(refRate)
	rms := f5RMS(ref)
	if rms == 0 {
		return nil, fmt.Errorf("indicf5: the reference audio is silent")
	}
	maxChars := int(float64(len(refText)) / sec * (25 - sec))
	chunks := F5ChunkText(text, maxChars)
	if tr := f32(o.TargetRMS); rms < tr {
		scaled := make([]float32, len(ref))
		for i, v := range ref {
			scaled[i] = v * tr / rms
		}
		ref = scaled
	}
	sr := m.Vocos.Cfg.SampleRate
	if refRate != sr {
		if ref, err = audio.ResampleSinc(ref, refRate, sr); err != nil {
			return nil, err
		}
	}
	waves := make([][]float32, len(chunks))
	seed := o.Seed
	for i, c := range chunks {
		o.Seed = seed + uint64(i)
		if waves[i], _, _, err = m.generate(ref, rms, refText, c, o); err != nil {
			return nil, err
		}
	}
	if len(waves) == 0 {
		return nil, fmt.Errorf("indicf5: no text to speak")
	}
	wave, double := F5CrossFade(waves, sr)
	return F5CleanOutput(wave, double, sr)
}

func (m *IndicF5) upload(x []float32, dims ...int) (*tensor.Tensor, error) {
	return tensor.New(x, dims, m.dev)
}
