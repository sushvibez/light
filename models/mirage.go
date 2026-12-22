package models

import (
	"encoding/json"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"sort"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/ops"
	"github.com/sushvibez/light/safetensors"
	"github.com/sushvibez/light/tensor"
)

// Mirage (Cactus-Compute/mirage, Apache 2.0): a 54M image-understanding
// model that writes a scene description, object boxes and masks, OCR lines
// and relations, or fills a form, from one image. There is no official model
// code (Cactus serves it from a closed engine); this port follows the CPU
// path of swedishembedded/brain crates/mirage (Apache 2.0), checked against
// scripts/verify/ref_mirage.py, a numpy transcription of that code.
//
// The pieces: a strided conv stem (5 stages, 512 -> 16 cells), 16 body
// blocks (depthwise gated mix, HConvGLU: a Walsh rotation of the channels,
// band convolutions, a GELU gate, global response norm), 12 attention
// layers with 4 registers and axial RoPE, a dense head at stride 8 (box
// centres, sizes and offsets for objects and text, mask prototypes and
// coefficients), a CTC text reader over 48 x 320 strips, and an 8-layer
// decoder with 4 hyper-connection lanes (Sinkhorn-normalised mixing),
// causal tap convolutions on q / k / v, n-gram hash memory (engrams) and a
// Kronecker-factored Hadamard MLP. Light folds HConvGLU and the Hadamard
// MLP into dense matrices at load; every other step is a plain op on the
// device. Proposals, masks, contours and the text protocol run on the host.

// MirageConfig is config.json's "architecture" object.
type MirageConfig struct {
	Text         int     `json:"text"`
	Dim          int     `json:"dim"`
	KVHeads      int     `json:"kv_heads"`
	QKDim        int     `json:"qk_dim"`
	VDim         int     `json:"v_dim"`
	DecLayers    int     `json:"dec_layers"`
	Taps         int     `json:"taps"`
	Lanes        int     `json:"lanes"`
	Sites        []int   `json:"sites"`
	Orders       []int   `json:"orders"`
	Slots        int     `json:"slots"`
	Hashes       int     `json:"hashes"`
	Rope         float32 `json:"rope"`
	Canvas       int     `json:"canvas"`
	Stem         []int   `json:"stem"`
	BodyLayers   int     `json:"body_layers"`
	HConvKernel  int     `json:"hconv_kernel"`
	MixKernel    int     `json:"mix_kernel"`
	AttnLayers   int     `json:"attn_layers"`
	AttnHeads    int     `json:"attn_heads"`
	AttnKVHeads  int     `json:"attn_kv_heads"`
	AttnQKDim    int     `json:"attn_qk_dim"`
	AttnVDim     int     `json:"attn_v_dim"`
	EncRope      float32 `json:"enc_rope"`
	Registers    int     `json:"registers"`
	MaxTokens    int     `json:"max_tokens"`
	Detections   int     `json:"detections"`
	Regions      int     `json:"regions"`
	Stride       int     `json:"stride"`
	DenseDim     int     `json:"dense_dim"`
	ReaderDim    int     `json:"reader_dim"`
	ReaderBlocks int     `json:"reader_blocks"`
	Pad          int     `json:"pad"`
	EOS          int     `json:"eos"`
	BOS          int     `json:"bos"`
}

const (
	mirageLanguageTags = 11
	mirageBoxDim       = 64
	mirageDenseOut     = 10
	mirageMaskRank     = 32
	mirageDenseBlocks  = 3
	mirageMaskBlocks   = 2
	mirageReaderMix    = 5
	mirageReaderClass  = 307
	mirageCondRank     = 8
	mirageEngramTaps   = 4
	mirageEngramDil    = 3
	mirageEps          = 1e-6
	mirageCanvas       = 512
	mirageFieldSide    = 128
	mirageCoefSide     = 64
)

var mirageReaderStages = [3]int{32, 64, 128}

func (c *MirageConfig) heads() int         { return c.Dim / c.VDim }
func (c *MirageConfig) grid() int          { return c.Canvas >> len(c.Stem) }
func (c *MirageConfig) side() int          { return c.Canvas / c.Stride }
func (c *MirageConfig) vocabRows() int     { return c.Text + mirageLanguageTags + c.Detections + c.Regions }
func (c *MirageConfig) engramTables() int  { return len(c.Orders) * c.Hashes }
func (c *MirageConfig) refBase() int       { return c.Text + mirageLanguageTags }
func (c *MirageConfig) hadamardWidth() int { return 1 << bitsLen(c.Dim-1) }

func bitsLen(v int) int {
	n := 0
	for v > 0 {
		n++
		v >>= 1
	}
	return n
}

// denseLevels are the stem stages feeding the mask prototypes (edge), the
// stride-8 head (fine) and the stride-16 neck (mid).
func (c *MirageConfig) denseLevels() (edge, fine, mid int) {
	fine = bitsLen(c.Stride) - 2
	return fine - 1, fine, fine + 1
}

func (c *MirageConfig) validate() error {
	if c.Dim < 4 || c.Dim&(c.Dim-1) != 0 || c.VDim == 0 || c.Dim%c.VDim != 0 || c.KVHeads == 0 || c.heads()%c.KVHeads != 0 {
		return fmt.Errorf("mirage: dim %d, v_dim %d, kv_heads %d do not fit", c.Dim, c.VDim, c.KVHeads)
	}
	if len(c.Stem) == 0 || c.Stem[len(c.Stem)-1] != c.Dim || c.Canvas != mirageCanvas || c.Stride != 8 {
		return fmt.Errorf("mirage: want canvas 512, stride 8 and a stem ending at dim (got %d, %d, %v)", c.Canvas, c.Stride, c.Stem)
	}
	if c.QKDim%2 != 0 || c.AttnQKDim%4 != 0 || c.AttnHeads%c.AttnKVHeads != 0 || c.HConvKernel%2 == 0 || c.MixKernel%2 == 0 {
		return fmt.Errorf("mirage: unsupported head or kernel sizes")
	}
	if len(c.Orders) == 0 || c.Hashes == 0 || c.Dim%c.engramTables() != 0 || c.Lanes == 0 || c.Slots == 0 {
		return fmt.Errorf("mirage: engram or lane settings do not fit")
	}
	for _, s := range c.Sites {
		if s < 0 || s >= c.DecLayers {
			return fmt.Errorf("mirage: engram site %d outside %d layers", s, c.DecLayers)
		}
	}
	return nil
}

// Mirage is a loaded model on one device.
type Mirage struct {
	Cfg     MirageConfig
	Dev     device.Device
	Tok     *MirageTokenizer
	Charset []rune

	stemW0  *tensor.Tensor // (C0, 3, 3, 3)
	stemNrm []*tensor.Tensor
	stemDW  []*mirageDW
	stemPW  []*tensor.Tensor
	body    []mirageBody
	top     []mirageTop
	regs    *tensor.Tensor
	encNorm *tensor.Tensor
	lvlNorm []*tensor.Tensor
	lvlGate []*tensor.Tensor

	dense  mirageDense
	slot   struct{ proj, pool, norm *tensor.Tensor }
	peGate float32

	reader mirageReader
	dec    mirageDecoder
	emb    []float32 // host copy of the token embedding, for slot rows

	onesCache map[int]*tensor.Tensor
}

// mirageDW is a depthwise kernel as one (C,) tensor per tap.
type mirageDW struct {
	kh, kw int
	taps   []*tensor.Tensor
}

// mirageHConv is HConvGLU folded: zc-norm, x @ in (n, 2n) -> gate | value,
// gelu(gate + b) * value, @ out (n, n).
type mirageHConv struct{ norm, in, bias, out *tensor.Tensor }

type mirageBody struct {
	mixNorm                 *tensor.Tensor
	dwValue, dwGate, dwDown *mirageDW
	bValue, bGate           *tensor.Tensor
	hconv                   mirageHConv
	gamma, beta             *tensor.Tensor
}

type mirageTop struct {
	attnNorm, q, k, v, gate, out, qNorm, kNorm, post *tensor.Tensor
	attnGate                                         float32
	hconv                                            mirageHConv
}

type mirageBlock struct {
	norm *tensor.Tensor
	dw   *mirageDW
	pw   *tensor.Tensor
}

type mirageDense struct {
	coarse, mid, fine, neckNorm, neckPW *tensor.Tensor
	neckDW                              *mirageDW
	blocks                              []mirageBlock
	finalNorm, out, bias, edge          *tensor.Tensor
	proto, coef                         struct {
		blocks    []mirageBlock
		finalNorm *tensor.Tensor
		head      *tensor.Tensor
	}
}

type mirageReader struct {
	w0        *tensor.Tensor
	stageNorm []*tensor.Tensor
	dw        []*mirageDW
	pw        []*tensor.Tensor
	blocks    []struct {
		norm     *tensor.Tensor
		mix      *mirageDW
		up, down *tensor.Tensor
	}
	finalNorm, out, bias *tensor.Tensor
}

// mirageLoader reads host tensors by Flax name.
type mirageLoader struct {
	sd  map[string]*tensor.Tensor
	dev device.Device
	err error
}

func (l *mirageLoader) host(name string, numel int) []float32 {
	if l.err != nil {
		return nil
	}
	t, ok := l.sd[name]
	if !ok {
		l.err = fmt.Errorf("mirage: checkpoint lacks %s", name)
		return nil
	}
	if numel >= 0 && t.NumElements() != numel {
		l.err = fmt.Errorf("mirage: %s has shape %v, want %d elements", name, t.Shape(), numel)
		return nil
	}
	c, err := t.Contiguous()
	if err != nil {
		l.err = err
		return nil
	}
	return tensor.MustSlice[float32](c)
}

func (l *mirageLoader) up(v []float32, dims ...int) *tensor.Tensor {
	if l.err != nil {
		return nil
	}
	t, err := tensor.New(append([]float32(nil), v...), dims, l.dev)
	l.err = err
	return t
}

// mat uploads a Flax kernel [in, out] as is (x @ W).
func (l *mirageLoader) mat(name string, in, out int) *tensor.Tensor {
	return l.up(l.host(name, in*out), in, out)
}

func (l *mirageLoader) vec(name string, n int) *tensor.Tensor {
	return l.up(l.host(name, n), n)
}

// zc uploads a zero-centred RMSNorm scale as 1 + s.
func (l *mirageLoader) zc(name string, n int) *tensor.Tensor {
	return l.up(onePlus(l.host(name, n)), n)
}

func onePlus(v []float32) []float32 {
	out := make([]float32, len(v))
	for i, s := range v {
		out[i] = 1 + s
	}
	return out
}

func (l *mirageLoader) dwKernel(k []float32, kh, kw, c int) *mirageDW {
	if l.err != nil {
		return nil
	}
	d := &mirageDW{kh: kh, kw: kw}
	for t := range kh * kw {
		d.taps = append(d.taps, l.up(k[t*c:(t+1)*c], c))
	}
	return d
}

func (l *mirageLoader) dw(name string, kh, kw, c int) *mirageDW {
	return l.dwKernel(l.host(name, kh*kw*c), kh, kw, c)
}

// conv3 uploads an HWIO 3x3 kernel as (Cout, Cin, 3, 3).
func (l *mirageLoader) conv3(name string, cin, cout int) *tensor.Tensor {
	k := l.host(name, 9*cin*cout)
	if l.err != nil {
		return nil
	}
	w := make([]float32, len(k))
	for ky := range 3 {
		for kx := range 3 {
			for ci := range cin {
				for co := range cout {
					w[((co*cin+ci)*3+ky)*3+kx] = k[((ky*3+kx)*cin+ci)*cout+co]
				}
			}
		}
	}
	return l.up(w, cout, cin, 3, 3)
}

// LoadMirage loads a model directory: config.json, mirage.safetensors (the
// FP32 weights) and mirage.cact (only its tokenizer and OCR charset are
// read; its 2- to 4-bit weights are not used).
func LoadMirage(dir string, dev device.Device) (*Mirage, error) {
	raw, err := os.ReadFile(filepath.Join(dir, "config.json"))
	if err != nil {
		return nil, err
	}
	var file struct {
		ModelType    string          `json:"model_type"`
		Architecture json.RawMessage `json:"architecture"`
	}
	if err := json.Unmarshal(raw, &file); err != nil {
		return nil, fmt.Errorf("mirage: config.json: %w", err)
	}
	if file.ModelType != "mirage" || file.Architecture == nil {
		return nil, fmt.Errorf("mirage: config.json is not a Mirage config (model_type %q)", file.ModelType)
	}
	m := &Mirage{Dev: dev}
	if err := json.Unmarshal(file.Architecture, &m.Cfg); err != nil {
		return nil, fmt.Errorf("mirage: config.json: %w", err)
	}
	if err := m.Cfg.validate(); err != nil {
		return nil, err
	}
	blob, charset, err := readMirageCact(filepath.Join(dir, "mirage.cact"))
	if err != nil {
		return nil, err
	}
	if m.Tok, err = NewMirageTokenizer(blob); err != nil {
		return nil, err
	}
	if m.Tok.VocabSize() != m.Cfg.refBase() {
		return nil, fmt.Errorf("mirage: the tokenizer has %d pieces, the config %d text tokens plus %d language tags", m.Tok.VocabSize(), m.Cfg.Text, mirageLanguageTags)
	}
	m.Charset = charset
	sd, _, err := safetensors.LoadFiles([]string{filepath.Join(dir, "mirage.safetensors")}, device.CPU())
	if err != nil {
		return nil, err
	}
	for k, t := range sd {
		if t.DType() != dtype.F32 {
			if sd[k], err = ops.Cast(t, dtype.F32); err != nil {
				return nil, err
			}
		}
	}
	l := &mirageLoader{sd: sd, dev: dev}
	m.loadVision(l)
	m.loadDecoder(l)
	if l.err != nil {
		return nil, l.err
	}
	return m, nil
}

func (m *Mirage) loadHConv(l *mirageLoader, p string) mirageHConv {
	n, k := m.Cfg.Dim, m.Cfg.HConvKernel
	gate, value, out := l.host(p+"/hconv/gate_conv", n*k), l.host(p+"/hconv/value_conv", n*k), l.host(p+"/hconv/out_conv", n*k)
	if l.err != nil {
		return mirageHConv{}
	}
	in, o := foldHConv(gate, value, out, n, k)
	return mirageHConv{norm: l.zc(p+"/hconv_norm/scale", n), in: l.up(in, n, 2*n), bias: l.vec(p+"/hconv/gate_bias", n), out: l.up(o, n, n)}
}

// walshMatrix is the orthonormal sequency-ordered Walsh transform as the
// crate's walsh_sequency_rows applies it: row i is the transform of e_i.
func walshMatrix(n int) []float64 {
	w := make([]float64, n*n)
	scratch := make([]float64, n)
	for i := range n {
		row := w[i*n : (i+1)*n]
		row[i] = 1
		for width := 1; width < n; width *= 2 {
			for b := 0; b < n; b += 2 * width {
				for p := range width {
					r := row[b+width+p]
					if p%2 == 1 {
						r = -r
					}
					scratch[b+2*p] = row[b+p] + r
					scratch[b+2*p+1] = row[b+p] - r
				}
			}
			copy(row, scratch)
		}
		s := 1 / math.Sqrt(float64(n))
		for j := range row {
			row[j] *= s
		}
	}
	return w
}

// foldHConv turns HConvGLU's Walsh rotation and band convolutions into an
// (n, 2n) input matrix (gate | value) and an (n, n) output matrix, both
// for x @ W.
func foldHConv(gate, value, out []float32, n, k int) (in, o []float32) {
	r := k / 2
	walsh := walshMatrix(n)
	in = make([]float32, n*2*n)
	band := func(w []float32, col int) {
		for i := range n {
			for j := range n {
				var s float64
				for kk := max(j-r, 0); kk < min(j+r+1, n); kk++ {
					s += walsh[i*n+kk] * float64(w[j*k+kk+r-j])
				}
				in[i*2*n+col+j] = float32(s)
			}
		}
	}
	band(gate, 0)
	band(value, n)
	o = make([]float32, n*n)
	for i := range n {
		for j := range n {
			var s float64
			for kk := max(i-r, 0); kk < min(i+r+1, n); kk++ {
				s += float64(out[kk*k+i+r-kk]) * walsh[kk*n+j]
			}
			o[i*n+j] = float32(s)
		}
	}
	return in, o
}

func (m *Mirage) loadVision(l *mirageLoader) {
	c := &m.Cfg
	d := c.Dim
	m.stemW0 = l.conv3("stem/w0", 3, c.Stem[0])
	for k := range c.Stem {
		m.stemNrm = append(m.stemNrm, l.zc(fmt.Sprintf("stem/norm_%d/scale", k), c.Stem[k]))
		if k > 0 {
			m.stemDW = append(m.stemDW, l.dw(fmt.Sprintf("stem/dw_%d", k), 3, 3, c.Stem[k-1]))
			m.stemPW = append(m.stemPW, l.mat(fmt.Sprintf("stem/pw_%d/kernel", k), c.Stem[k-1], c.Stem[k]))
		}
	}
	mk := c.MixKernel
	for i := range c.BodyLayers {
		p := fmt.Sprintf("body_%d", i)
		m.body = append(m.body, mirageBody{
			mixNorm: l.zc(p+"/mix_norm/scale", d),
			dwValue: l.dw(p+"/mix/dw_value", mk, mk, d), bValue: l.vec(p+"/mix/b_value", d),
			dwGate: l.dw(p+"/mix/dw_gate", mk, mk, d), bGate: l.vec(p+"/mix/b_gate", d),
			dwDown: l.dw(p+"/mix/dw_down", mk, mk, d),
			hconv:  m.loadHConv(l, p),
			gamma:  l.vec(p+"/grn/gamma", d), beta: l.vec(p+"/grn/beta", d),
		})
	}
	q, kv, v := c.AttnHeads*c.AttnQKDim, c.AttnKVHeads*c.AttnQKDim, c.AttnKVHeads*c.AttnVDim
	g := c.AttnHeads * c.AttnVDim
	for i := range c.AttnLayers {
		p := fmt.Sprintf("top_%d", i)
		gate := l.host(p+"/attn_gate", 1)
		t := mirageTop{
			attnNorm: l.zc(p+"/attn_norm/scale", d),
			q:        l.mat(p+"/self_attn/q_proj/kernel", d, q), k: l.mat(p+"/self_attn/k_proj/kernel", d, kv),
			v: l.mat(p+"/self_attn/v_proj/kernel", d, v), gate: l.mat(p+"/self_attn/gate_proj/kernel", d, g),
			out:   l.mat(p+"/self_attn/out_proj/kernel", g, d),
			qNorm: l.zc(p+"/self_attn/q_norm/scale", c.AttnQKDim), kNorm: l.zc(p+"/self_attn/k_norm/scale", c.AttnQKDim),
			post:  l.zc(p+"/post_attn_norm/scale", d),
			hconv: m.loadHConv(l, p),
		}
		if gate != nil {
			t.attnGate = gate[0]
		}
		m.top = append(m.top, t)
		m.lvlNorm = append(m.lvlNorm, l.zc(fmt.Sprintf("level_norm_%d/scale", i), d))
	}
	lg := l.host("level_gates", c.AttnLayers*d)
	for i := range c.AttnLayers {
		if l.err == nil {
			m.lvlGate = append(m.lvlGate, l.up(lg[i*d:(i+1)*d], d))
		}
	}
	m.regs = l.up(l.host("registers", c.Registers*d), c.Registers, d)
	m.encNorm = l.zc("enc_norm/scale", d)

	dd := c.DenseDim
	edge, fine, mid := c.denseLevels()
	ds := &m.dense
	ds.coarse = l.mat("dense/coarse/kernel", d, dd)
	ds.fine = l.mat("dense/fine/kernel", c.Stem[fine], dd)
	ds.mid = l.mat("dense/mid/kernel", c.Stem[mid], dd)
	ds.neckNorm = l.zc("dense/neck_norm/scale", dd)
	ds.neckDW = l.dw("dense/neck_dw", 3, 3, dd)
	ds.neckPW = l.mat("dense/neck_pw/kernel", dd, dd)
	trunk := func(norm, dw, pw string, n int) []mirageBlock {
		var bs []mirageBlock
		for i := range n {
			bs = append(bs, mirageBlock{
				norm: l.zc(fmt.Sprintf("dense/%s_%d/scale", norm, i), dd),
				dw:   l.dw(fmt.Sprintf("dense/%s_%d", dw, i), 3, 3, dd),
				pw:   l.mat(fmt.Sprintf("dense/%s_%d/kernel", pw, i), dd, dd),
			})
		}
		return bs
	}
	ds.blocks = trunk("block_norm", "dw", "pw", mirageDenseBlocks)
	ds.finalNorm = l.zc("dense/final_norm/scale", dd)
	ds.out = l.mat("dense/out/kernel", dd, mirageDenseOut)
	ds.bias = l.vec("dense/bias", mirageDenseOut)
	ds.edge = l.mat("dense/edge/kernel", c.Stem[edge], dd)
	ds.proto.blocks = trunk("proto_norm", "proto_dw", "proto_pw", mirageMaskBlocks)
	ds.proto.finalNorm = l.zc("dense/proto_final_norm/scale", dd)
	ds.proto.head = l.mat("dense/protos/kernel", dd, mirageMaskRank)
	ds.coef.blocks = trunk("coef_norm", "coef_dw", "coef_pw", mirageMaskBlocks)
	ds.coef.finalNorm = l.zc("dense/coef_final_norm/scale", dd)
	ds.coef.head = l.mat("dense/coef/kernel", dd, mirageMaskRank)

	m.slot.proj = l.mat("slot_proj/kernel", dd+mirageBoxDim, d)
	m.slot.pool = l.mat("slot_pool/kernel", d, d)
	m.slot.norm = l.zc("slot_norm/scale", d)
	if pe := l.host("pe_gate", 1); pe != nil {
		m.peGate = pe[0]
	}

	rd := &m.reader
	widths := []int{mirageReaderStages[0], mirageReaderStages[1], mirageReaderStages[2], c.ReaderDim}
	rd.w0 = l.conv3("reader/w0", 3, widths[0])
	for k, w := range widths {
		rd.stageNorm = append(rd.stageNorm, l.zc(fmt.Sprintf("reader/stage_norm_%d/scale", k), w))
	}
	for k := range 3 {
		rd.dw = append(rd.dw, l.dw(fmt.Sprintf("reader/dw_%d", k), 3, 3, widths[k]))
		rd.pw = append(rd.pw, l.mat(fmt.Sprintf("reader/pw_%d/kernel", k), widths[k], widths[k+1]))
	}
	r := c.ReaderDim
	for i := range c.ReaderBlocks {
		rd.blocks = append(rd.blocks, struct {
			norm     *tensor.Tensor
			mix      *mirageDW
			up, down *tensor.Tensor
		}{
			norm: l.zc(fmt.Sprintf("reader/norm_%d/scale", i), r),
			mix:  l.dw(fmt.Sprintf("reader/mix_%d", i), 1, mirageReaderMix, r),
			up:   l.mat(fmt.Sprintf("reader/up_%d/kernel", i), r, 2*r),
			down: l.mat(fmt.Sprintf("reader/down_%d/kernel", i), r, r),
		})
	}
	rd.finalNorm = l.zc("reader/final_norm/scale", r)
	rd.out = l.mat("reader/out/kernel", r, mirageReaderClass)
	rd.bias = l.vec("reader/out/bias", mirageReaderClass)
}

// --- shared ops -------------------------------------------------------------

func (m *Mirage) upload(o *iop, v []float32, dims ...int) *tensor.Tensor {
	return o.do(func() (*tensor.Tensor, error) { return tensor.New(v, dims, m.Dev) })
}

func (m *Mirage) uploadIdx(o *iop, v []int64) *tensor.Tensor {
	return o.do(func() (*tensor.Tensor, error) { return tensor.New(v, []int{len(v)}, m.Dev) })
}

// zc is the zero-centred RMSNorm over the last dim (w = 1 + scale).
func (o *iop) zc(x, w *tensor.Tensor) *tensor.Tensor {
	return o.do(func() (*tensor.Tensor, error) { return ops.RMSNorm(x, w, mirageEps) })
}

// zcHeads normalises each hd-wide head of x (rows, heads·hd).
func (o *iop) zcHeads(x, w *tensor.Tensor, hd int) *tensor.Tensor {
	if o.err != nil {
		return nil
	}
	rows, width := x.Dim(0), x.Dim(1)
	return o.reshape(o.zc(o.reshape(x, rows*width/hd, hd), w), rows, width)
}

func (o *iop) mm(a, b *tensor.Tensor) *tensor.Tensor {
	return o.do(func() (*tensor.Tensor, error) { return ops.MatMul(a, b) })
}

// lin is x (..., in) @ W (in, out) for x of any rank.
func (o *iop) xw(x, w *tensor.Tensor) *tensor.Tensor {
	if o.err != nil {
		return nil
	}
	dims := x.Shape().Dims()
	rows := x.NumElements() / dims[len(dims)-1]
	y := o.mm(o.reshape(x, rows, dims[len(dims)-1]), w)
	dims[len(dims)-1] = w.Dim(1)
	return o.reshape(y, dims...)
}

func (o *iop) silu(x *tensor.Tensor) *tensor.Tensor { return o.un(ops.SiLU, x) }
func (o *iop) sig(x *tensor.Tensor) *tensor.Tensor  { return o.un(ops.Sigmoid, x) }

// dwConv is a depthwise convolution with zero padding k/2 on a channel-last
// (H, W, C) map, as k·k shifted multiply-adds (strided via phases).
func (o *iop) dwConv(x *tensor.Tensor, k *mirageDW, sy, sx int) *tensor.Tensor {
	if o.err != nil {
		return nil
	}
	H, W, C := x.Dim(0), x.Dim(1), x.Dim(2)
	ph, pw := k.kh/2, k.kw/2
	OH, OW := (H+2*ph-k.kh)/sy+1, (W+2*pw-k.kw)/sx+1
	needH := max(H+2*ph, k.kh-1+sy*(OH-1)+1)
	needW := max(W+2*pw, k.kw-1+sx*(OW-1)+1)
	Hp, Wp := (needH+sy-1)/sy*sy, (needW+sx-1)/sx*sx
	p := x
	if Hp != H {
		p = o.do(func() (*tensor.Tensor, error) { return ops.Pad(p, 0, ph, Hp-H-ph) })
	}
	if Wp != W {
		p = o.do(func() (*tensor.Tensor, error) { return ops.Pad(p, 1, pw, Wp-W-pw) })
	}
	phases := map[[2]int]*tensor.Tensor{}
	phase := func(py, px int) *tensor.Tensor {
		if sy == 1 && sx == 1 {
			return p
		}
		if t, ok := phases[[2]int{py, px}]; ok {
			return t
		}
		r := o.reshape(p, Hp/sy, sy, Wp/sx, sx, C)
		t := o.reshape(o.narrow(o.narrow(r, 1, py, 1), 3, px, 1), Hp/sy, Wp/sx, C)
		phases[[2]int{py, px}] = t
		return t
	}
	var acc *tensor.Tensor
	for ky := range k.kh {
		for kx := range k.kw {
			win := o.cont(o.narrow(o.narrow(phase(ky%sy, kx%sx), 0, ky/sy, OH), 1, kx/sx, OW))
			t := o.mul(win, k.taps[ky*k.kw+kx])
			if acc == nil {
				acc = t
			} else {
				acc = o.add(acc, t)
			}
		}
	}
	return acc
}

// conv3 is a dense 3x3 convolution, padding 1, on a channel-last map.
func (o *iop) conv3(x, w *tensor.Tensor, s int) *tensor.Tensor {
	if o.err != nil {
		return nil
	}
	H, W, C := x.Dim(0), x.Dim(1), x.Dim(2)
	nchw := o.reshape(o.perm(x, 2, 0, 1), 1, C, H, W)
	y := o.do(func() (*tensor.Tensor, error) { return ops.Conv2d(nchw, w, nil, [2]int{s, s}, [2]int{1, 1}) })
	if o.err != nil {
		return nil
	}
	return o.cont(o.perm(o.reshape(y, y.Dim(1), y.Dim(2), y.Dim(3)), 1, 2, 0))
}

// up2 is a nearest x2 upsample of a channel-last map.
func (o *iop) up2(x *tensor.Tensor) *tensor.Tensor {
	if o.err != nil {
		return nil
	}
	H, W, C := x.Dim(0), x.Dim(1), x.Dim(2)
	r := o.reshape(x, H, 1, W, 1, C)
	e := o.do(func() (*tensor.Tensor, error) { return r.Expand(H, 2, W, 2, C) })
	return o.reshape(o.cont(e), 2*H, 2*W, C)
}

// mirageValid marks the cells of a size x size map that the resized image
// covers (the crate's valid_cells, for a 512 canvas).
func mirageValid(h, w, size int) []bool {
	stride := mirageCanvas / size
	rows, cols := (h+stride-1)/stride, (w+stride-1)/stride
	v := make([]bool, size*size)
	for i := range v {
		v[i] = i/size < rows && i%size < cols
	}
	return v
}

// mask uploads a validity mask as an (n, 1) or (H, W, 1) multiplier.
func (m *Mirage) mask(o *iop, v []bool, dims ...int) *tensor.Tensor {
	f := make([]float32, len(v))
	for i, b := range v {
		if b {
			f[i] = 1
		}
	}
	return m.upload(o, f, dims...)
}

// --- vision -------------------------------------------------------------------

// MirageEncoded holds the vision encoder's outputs on the device.
type MirageEncoded struct {
	H, W    int              // the resized image inside the 512 canvas
	Stages  []*tensor.Tensor // (H_k, W_k, C_k) per stem stage
	Body    *tensor.Tensor   // (cells, d)
	Top     *tensor.Tensor   // (cells + registers, d)
	Encoder *tensor.Tensor   // (cells, d)
}

// Encode runs the stem, body and attention top on a letterboxed image.
func (m *Mirage) Encode(img *MirageImage) (*MirageEncoded, error) {
	o := &iop{}
	c := &m.Cfg
	canvas := make([]float32, mirageCanvas*mirageCanvas*3)
	for y := range img.H {
		for x := range img.W {
			for ch := range 3 {
				canvas[(y*mirageCanvas+x)*3+ch] = float32(img.RGB[(y*img.W+x)*3+ch])/127.5 - 1
			}
		}
	}
	e := &MirageEncoded{H: img.H, W: img.W}
	x := o.conv3(m.upload(o, canvas, mirageCanvas, mirageCanvas, 3), m.stemW0, 2)
	for k := range c.Stem {
		if k > 0 {
			x = o.xw(o.dwConv(x, m.stemDW[k-1], 2, 2), m.stemPW[k-1])
		}
		x = o.silu(o.zc(x, m.stemNrm[k]))
		if o.err != nil {
			return nil, o.err
		}
		x = o.mul(x, m.mask(o, mirageValid(img.H, img.W, x.Dim(0)), x.Dim(0), x.Dim(1), 1))
		e.Stages = append(e.Stages, x)
	}
	g, d := c.grid(), c.Dim
	valid := mirageValid(img.H, img.W, g)
	vm := m.mask(o, valid, g*g, 1)
	x = o.reshape(x, g*g, d)
	for i := range m.body {
		x = m.bodyBlock(o, &m.body[i], x, vm, g)
	}
	e.Body = x
	e.Top, e.Encoder = m.attentionTop(o, x, valid)
	return e, o.err
}

func (m *Mirage) hconv(o *iop, h *mirageHConv, x *tensor.Tensor) *tensor.Tensor {
	n := m.Cfg.Dim
	gv := o.xw(o.zc(x, h.norm), h.in)
	if o.err != nil {
		return nil
	}
	last := gv.Rank() - 1
	a := o.add(o.narrow(gv, last, 0, n), h.bias)
	a = o.mul(o.un(ops.Gelu, a), o.narrow(gv, last, n, n))
	return o.xw(a, h.out)
}

func (m *Mirage) bodyBlock(o *iop, b *mirageBody, x, vm *tensor.Tensor, g int) *tensor.Tensor {
	d := m.Cfg.Dim
	hh := o.reshape(o.mul(o.zc(x, b.mixNorm), vm), g, g, d)
	gt := o.dwConv(hh, b.dwGate, 1, 1)
	v := o.dwConv(hh, b.dwValue, 1, 1)
	gt = o.mul(o.silu(o.add(gt, b.bGate)), o.add(v, b.bValue))
	down := o.reshape(o.dwConv(gt, b.dwDown, 1, 1), g*g, d)
	x = o.add(x, o.mul(down, vm))
	y := m.hconv(o, &b.hconv, x)
	// Global response normalisation over the valid cells.
	sq := o.mul(o.mul(y, y), vm)
	energy := o.un(ops.Sqrt, o.affine(o.do(func() (*tensor.Tensor, error) { return ops.Sum(sq, ops.ReduceOptions{Axes: []int{0}}) }), 1, mirageEps))
	mean := o.do(func() (*tensor.Tensor, error) {
		return ops.Mean(energy, ops.ReduceOptions{Axes: []int{0}, KeepDims: true})
	})
	scale := o.affine(o.do(func() (*tensor.Tensor, error) { return ops.Div(o.mul(b.gamma, energy), o.affine(mean, 1, mirageEps)) }), 1, 1)
	return o.add(x, o.mul(o.add(o.mul(y, scale), b.beta), vm))
}

// ropeHalf rotates (rows, heads·hd) by host cos / sin tables (rows, hd/2):
// pairs (j, j + hd/2), as both of Mirage's rotary embeddings do.
func (m *Mirage) ropeHalf(o *iop, x *tensor.Tensor, heads, hd int, cos, sin []float32) *tensor.Tensor {
	if o.err != nil {
		return nil
	}
	rows, half := x.Dim(0), hd/2
	r := o.reshape(x, rows, heads, hd)
	a, b := o.narrow(r, 2, 0, half), o.narrow(r, 2, half, half)
	ct, st := m.upload(o, cos, rows, 1, half), m.upload(o, sin, rows, 1, half)
	ra := o.sub(o.mul(a, ct), o.mul(b, st))
	rb := o.add(o.mul(b, ct), o.mul(a, st))
	return o.reshape(o.cat(2, ra, rb), rows, heads*hd)
}

// attend is softmax(q kᵀ · scale + bias) v over heads: q (T, H·qk),
// k (S, KV·qk), v (S, KV·vh); bias (T, S) or nil.
func (o *iop) attend(q, k, v *tensor.Tensor, H, KV, qk, vh int, bias *tensor.Tensor) *tensor.Tensor {
	if o.err != nil {
		return nil
	}
	T, S := q.Dim(0), k.Dim(0)
	qh := o.cont(o.perm(o.reshape(q, T, H, qk), 1, 0, 2))
	heads := func(t *tensor.Tensor, w int) *tensor.Tensor {
		r := o.perm(o.reshape(t, S, KV, 1, w), 1, 2, 0, 3)
		if H != KV {
			r = o.do(func() (*tensor.Tensor, error) { return r.Expand(KV, H/KV, S, w) })
		}
		return o.reshape(o.cont(r), H, S, w)
	}
	kh := o.cont(o.do(func() (*tensor.Tensor, error) { return heads(k, qk).Transpose(1, 2) }))
	s := o.affine(o.mm(qh, kh), 1/math.Sqrt(float64(qk)), 0)
	if bias != nil {
		s = o.add(s, bias)
	}
	p := o.do(func() (*tensor.Tensor, error) { return ops.Softmax(s, -1) })
	y := o.mm(p, heads(v, vh))
	return o.reshape(o.cont(o.perm(y, 1, 0, 2)), T, H*vh)
}

func (m *Mirage) attentionTop(o *iop, body *tensor.Tensor, valid []bool) (top, enc *tensor.Tensor) {
	c := &m.Cfg
	d, g := c.Dim, c.grid()
	cells := g * g
	var live []int64
	for i, v := range valid {
		if v {
			live = append(live, int64(i))
		}
	}
	nv, regs := len(live), c.Registers
	tokens := nv + regs
	x := o.cat(0, o.gather(body, m.uploadIdx(o, live)), m.regs)
	// Axial rotary tables: the first half of the pairs turn with the row,
	// the second with the column; registers are not rotated.
	hd := c.AttnQKDim
	pairs := hd / 2
	per := pairs / 2
	freq := make([]float32, per)
	for j := range per {
		freq[j] = float32(math.Pow(float64(c.EncRope), float64(-float32(j)/float32(per))))
	}
	cos, sin := make([]float32, tokens*pairs), make([]float32, tokens*pairs)
	for r := range tokens {
		for j := range pairs {
			ang := float32(0)
			if r < nv {
				pos := float32(int(live[r]) / g)
				if j >= per {
					pos = float32(int(live[r]) % g)
				}
				ang = pos * freq[j%per]
			}
			s, co := math.Sincos(float64(ang))
			cos[r*pairs+j], sin[r*pairs+j] = float32(co), float32(s)
		}
	}
	var acc *tensor.Tensor
	for l := range m.top {
		t := &m.top[l]
		level := o.mul(o.zc(o.narrow(x, 0, 0, nv), m.lvlNorm[l]), m.lvlGate[l])
		if acc == nil {
			acc = level
		} else {
			acc = o.add(acc, level)
		}
		hh := o.zc(x, t.attnNorm)
		q := m.ropeHalf(o, o.zcHeads(o.mm(hh, t.q), t.qNorm, hd), c.AttnHeads, hd, cos, sin)
		k := m.ropeHalf(o, o.zcHeads(o.mm(hh, t.k), t.kNorm, hd), c.AttnKVHeads, hd, cos, sin)
		v := o.mm(hh, t.v)
		att := o.attend(q, k, v, c.AttnHeads, c.AttnKVHeads, hd, c.AttnVDim, nil)
		att = o.mul(att, o.sig(o.mm(hh, t.gate)))
		out := o.zc(o.mm(att, t.out), t.post)
		x2 := o.add(x, o.affine(out, float64(mirageSigmoid(t.attnGate)), 0))
		x = o.add(m.hconv(o, &t.hconv, x2), x2)
	}
	encoded := o.add(o.zc(o.narrow(x, 0, 0, nv), m.encNorm), acc)
	if o.err != nil {
		return nil, nil
	}
	// Scatter back to the cell grid: live cells from their row, the rest a
	// zero row.
	idx := make([]int64, cells)
	for i := range idx {
		idx[i] = int64(nv)
	}
	for r, i := range live {
		idx[i] = int64(r)
	}
	zero := m.upload(o, make([]float32, d), 1, d)
	cellIdx := m.uploadIdx(o, idx)
	enc = o.gather(o.cat(0, encoded, zero), cellIdx)
	topIdx := append(append([]int64(nil), idx...), make([]int64, regs)...)
	for j := range regs {
		topIdx[cells+j] = int64(nv + 1 + j)
	}
	all := o.cat(0, o.narrow(x, 0, 0, nv), zero, o.narrow(x, 0, nv, regs))
	top = o.gather(all, m.uploadIdx(o, topIdx))
	return top, enc
}

func mirageSigmoid(x float32) float32 { return 1 / (1 + float32(math.Exp(float64(-x)))) }

// MirageDense is the dense head's output on the device.
type MirageDense struct {
	HeadIn *tensor.Tensor // (64·64, dense_dim)
	Head   *tensor.Tensor // (64·64, 10)
}

// Dense runs the stride-8 head.
func (m *Mirage) Dense(e *MirageEncoded) (*MirageDense, error) {
	o := &iop{}
	c := &m.Cfg
	ds := &m.dense
	dd, g := c.DenseDim, c.grid()
	_, fine, mid := c.denseLevels()
	d32 := o.up2(o.reshape(o.mm(e.Encoder, ds.coarse), g, g, dd))
	d32 = o.add(d32, o.xw(e.Stages[mid], ds.mid))
	if o.err != nil {
		return nil, o.err
	}
	s32 := d32.Dim(0)
	v32 := m.mask(o, mirageValid(e.H, e.W, s32), s32, s32, 1)
	d32 = o.mul(d32, v32)
	n := o.silu(o.zc(d32, ds.neckNorm))
	neck := o.xw(o.dwConv(n, ds.neckDW, 1, 1), ds.neckPW)
	d32 = o.add(d32, o.mul(neck, v32))
	d64 := o.add(o.up2(d32), o.xw(e.Stages[fine], ds.fine))
	for _, b := range ds.blocks {
		a := o.silu(o.zc(d64, b.norm))
		d64 = o.add(d64, o.xw(o.dwConv(a, b.dw, 1, 1), b.pw))
	}
	if o.err != nil {
		return nil, o.err
	}
	s := d64.Dim(0)
	headIn := o.mul(o.silu(o.zc(d64, ds.finalNorm)), m.mask(o, mirageValid(e.H, e.W, s), s, s, 1))
	headIn = o.reshape(headIn, s*s, dd)
	head := o.add(o.mm(headIn, ds.out), ds.bias)
	return &MirageDense{HeadIn: headIn, Head: head}, o.err
}

func (m *Mirage) branch(o *iop, blocks []mirageBlock, final, head, y *tensor.Tensor, h, w int) *tensor.Tensor {
	if o.err != nil {
		return nil
	}
	s := y.Dim(0)
	v := m.mask(o, mirageValid(h, w, s), s, s, 1)
	for _, b := range blocks {
		a := o.silu(o.zc(y, b.norm))
		r := o.xw(o.dwConv(a, b.dw, 1, 1), b.pw)
		y = o.mul(o.add(r, y), v)
	}
	return o.xw(o.silu(o.zc(y, final)), head)
}

// MaskMaps returns the mask prototypes (128·128, 32) and coefficients
// (64·64, 32) on the host.
func (m *Mirage) MaskMaps(e *MirageEncoded, dn *MirageDense) (protos, coefs []float32, err error) {
	o := &iop{}
	c := &m.Cfg
	ds := &m.dense
	edge, _, _ := c.denseLevels()
	s := c.side()
	hin := o.reshape(dn.HeadIn, s, s, c.DenseDim)
	u := o.add(o.up2(hin), o.xw(e.Stages[edge], ds.edge))
	u = o.mul(u, m.mask(o, mirageValid(e.H, e.W, 2*s), 2*s, 2*s, 1))
	p := m.branch(o, ds.proto.blocks, ds.proto.finalNorm, ds.proto.head, u, e.H, e.W)
	cin := o.mul(hin, m.mask(o, mirageValid(e.H, e.W, s), s, s, 1))
	cf := m.branch(o, ds.coef.blocks, ds.coef.finalNorm, ds.coef.head, cin, e.H, e.W)
	protos, coefs = o.toHost(p), o.toHost(cf)
	return protos, coefs, o.err
}

// MirageProposal is one peak of the dense head: a score and a box in
// canvas fractions [0, 1] (x0, y0, x1, y1).
type MirageProposal struct {
	Score float32
	Y, X  int
	Box   [4]float32
}

// mirageProposals finds the 3x3 peaks of the object (text = false) or
// text heat map above threshold, keeps the cap best and orders them in
// reading order, as the crate's find_proposals.
func mirageProposals(head []float32, side int, text bool, threshold float32, capN int, valid []bool) []MirageProposal {
	ch := [5]int{0, 2, 3, 6, 7}
	if text {
		ch = [5]int{1, 4, 5, 8, 9}
	}
	prob := make([]float32, side*side)
	for i := range prob {
		prob[i] = mirageSigmoid(head[i*mirageDenseOut+ch[0]])
	}
	usable := func(y, x int) bool { return y >= 0 && y < side && x >= 0 && x < side && valid[y*side+x] }
	var found []MirageProposal
	for y := range side {
		for x := range side {
			if !usable(y, x) {
				continue
			}
			p := prob[y*side+x]
			peak := true
			for dy := -1; dy <= 1 && peak; dy++ {
				for dx := -1; dx <= 1; dx++ {
					if usable(y+dy, x+dx) && prob[(y+dy)*side+x+dx] > p {
						peak = false
						break
					}
				}
			}
			if !peak || !(p > threshold) {
				continue
			}
			v := head[(y*side+x)*mirageDenseOut:]
			cx, cy := float32(x)+v[ch[3]], float32(y)+v[ch[4]]
			bw, bh := abs32(v[ch[1]]), abs32(v[ch[2]])
			s := float32(side)
			cl := func(f float32) float32 { return min(max(f, 0), 1) }
			found = append(found, MirageProposal{Score: p, Y: y, X: x, Box: [4]float32{
				cl((cx - bw/2) / s), cl((cy - bh/2) / s), cl((cx + bw/2) / s), cl((cy + bh/2) / s)}})
		}
	}
	sort.SliceStable(found, func(i, j int) bool { return found[i].Score > found[j].Score })
	if len(found) > capN {
		found = found[:capN]
	}
	key := func(p MirageProposal) float64 {
		return math.Floor(16*float64(p.Box[1]+p.Box[3])/2)*10000 + float64(p.Box[0]+p.Box[2])/2*1000
	}
	sort.SliceStable(found, func(i, j int) bool { return key(found[i]) < key(found[j]) })
	return found
}

func abs32(v float32) float32 {
	if v < 0 {
		return -v
	}
	return v
}

// --- decoder memory ---------------------------------------------------------

func mirageSinusoid(pos float64, dim int) []float32 {
	half := dim / 2
	step := -math.Log(1e4) / (float64(half) - 1)
	out := make([]float32, dim)
	for i := range half {
		a := pos * math.Exp(step*float64(i))
		out[i], out[half+i] = float32(math.Sin(a)), float32(math.Cos(a))
	}
	return out
}

func mirageBoxCode(b [4]float32) []float32 {
	var code []float32
	for _, coord := range b {
		n := mirageBoxDim / 8
		s, c := make([]float32, n), make([]float32, n)
		for k := range n {
			a := float64(coord) * math.Pi * math.Pow(2, float64(k))
			s[k], c[k] = float32(math.Sin(a)), float32(math.Cos(a))
		}
		code = append(append(code, s...), c...)
	}
	return code
}

// mirageRound3 rounds a box to thousandths, as the crate does before using
// it as a key (masks, slot cells).
func mirageRound3(b [4]float32) [4]float32 {
	var r [4]float32
	for i, v := range b {
		r[i] = float32(math.Round(float64(min(max(v, 0), 1)*1000))) * 0.001
	}
	return r
}

// mirageSlot is a reference slot of the decoder memory: a proposal box and
// its token (object k or text line j).
type mirageSlot struct {
	box   [4]float32
	token int
}

// Memory builds the decoder's cross-attention memory: one row per valid
// cell (encoder + gated 2-D sinusoid), then one per proposal slot.
func (m *Mirage) Memory(e *MirageEncoded, dn *MirageDense, objects, texts []MirageProposal) (*tensor.Tensor, error) {
	o := &iop{}
	c := &m.Cfg
	d, g, side := c.Dim, c.grid(), c.side()
	cellPx := float32(c.Canvas / g)
	valid := mirageValid(e.H, e.W, g)
	gate := mirageSigmoid(m.peGate)
	pos := make([]float32, g*g*d)
	var live []int64
	for cell := range g * g {
		p := append(mirageSinusoid(float64(cell/g), d/2), mirageSinusoid(float64(cell%g), d/2)...)
		for j, v := range p {
			pos[cell*d+j] = gate * v
		}
		if valid[cell] {
			live = append(live, int64(cell))
		}
	}
	rows := o.gather(o.add(e.Encoder, m.upload(o, pos, g*g, d)), m.uploadIdx(o, live))
	var slots []mirageSlot
	for k, p := range objects {
		slots = append(slots, mirageSlot{p.Box, c.refBase() + k})
	}
	for j, p := range texts {
		slots = append(slots, mirageSlot{p.Box, c.refBase() + c.Detections + j})
	}
	if len(slots) == 0 {
		return rows, o.err
	}
	n := len(slots)
	headIdx := make([]int64, n)
	codes := make([]float32, 0, n*mirageBoxDim)
	pool := make([]float32, n*g*g)
	embRows := make([]float32, 0, n*d)
	root := float32(math.Sqrt(float64(d)))
	for s, sl := range slots {
		b := mirageRound3(sl.box)
		cell := func(lo, hi float32, size int) int { return min(int(float32(size)*(lo+hi)/2), size-1) }
		headIdx[s] = int64(cell(b[1], b[3], side)*side + cell(b[0], b[2], side))
		codes = append(codes, mirageBoxCode(b)...)
		canvas := float32(g) * cellPx
		var picked []int
		for cc := range g * g {
			cx := float32(cc%g)*cellPx + cellPx/2
			cy := float32(cc/g)*cellPx + cellPx/2
			if valid[cc] && b[0]*canvas <= cx && cx <= b[2]*canvas && b[1]*canvas <= cy && cy <= b[3]*canvas {
				picked = append(picked, cc)
			}
		}
		if len(picked) == 0 {
			picked = []int{cell(b[1], b[3], g)*g + cell(b[0], b[2], g)}
		}
		for _, cc := range picked {
			pool[s*g*g+cc] = 1 / float32(len(picked))
		}
		for _, v := range m.emb[sl.token*d : (sl.token+1)*d] {
			embRows = append(embRows, root*v)
		}
	}
	projIn := o.cat(1, o.gather(dn.HeadIn, m.uploadIdx(o, headIdx)), m.upload(o, codes, n, mirageBoxDim))
	pooled := o.mm(m.upload(o, pool, n, g*g), e.Encoder)
	u := o.add(o.mm(projIn, m.slot.proj), o.mm(pooled, m.slot.pool))
	sm := o.add(o.zc(u, m.slot.norm), m.upload(o, embRows, n, d))
	return o.cat(0, rows, sm), o.err
}

// --- text reader ------------------------------------------------------------

const (
	mirageWinH   = 48
	mirageWinW   = 320
	mirageFrames = 80
	mirageStep   = 224
)

// ReadWindow runs the CTC reader on one 48 x 320 RGB window: logits
// (80 frames, 307 classes) on the host.
func (m *Mirage) ReadWindow(win []byte) ([]float32, error) {
	if len(win) != mirageWinH*mirageWinW*3 {
		return nil, fmt.Errorf("mirage reader: want a 320x48 RGB window")
	}
	o := &iop{}
	rd := &m.reader
	x := make([]float32, len(win))
	for i, p := range win {
		x[i] = float32(p)/127.5 - 1
	}
	t := o.conv3(m.upload(o, x, mirageWinH, mirageWinW, 3), rd.w0, 2)
	t = o.silu(o.zc(t, rd.stageNorm[0]))
	strides := [3][2]int{{2, 2}, {2, 1}, {2, 1}}
	for i, s := range strides {
		t = o.silu(o.zc(o.xw(o.dwConv(t, rd.dw[i], s[0], s[1]), rd.pw[i]), rd.stageNorm[i+1]))
	}
	seq := o.do(func() (*tensor.Tensor, error) { return ops.Mean(t, ops.ReduceOptions{Axes: []int{0}}) })
	if o.err != nil {
		return nil, o.err
	}
	frames, r := seq.Dim(0), m.Cfg.ReaderDim
	for _, b := range rd.blocks {
		n := o.reshape(o.zc(seq, b.norm), 1, frames, r)
		h := o.reshape(o.dwConv(n, b.mix, 1, 1), frames, r)
		uv := o.mm(h, b.up)
		gated := o.mul(o.narrow(uv, 1, 0, r), o.silu(o.narrow(uv, 1, r, r)))
		seq = o.add(seq, o.mm(gated, b.down))
	}
	out := o.add(o.mm(o.zc(seq, rd.finalNorm), rd.out), rd.bias)
	return o.toHost(out), o.err
}

// ReadLine reads the text in rect (x0, y0, x1, y1 pixels) of an RGB image:
// the crop resized to 48 px high, 320 px windows every 224 px, greedy CTC.
func (m *Mirage) ReadLine(rgb []byte, h, w int, rect [4]int) (string, error) {
	x0, y0, x1, y1 := rect[0], rect[1], rect[2], rect[3]
	if x1 <= x0 || y1 <= y0 || x1 > w || y1 > h || len(rgb) != h*w*3 {
		return "", fmt.Errorf("mirage reader: crop %v is empty or outside the %dx%d image", rect, w, h)
	}
	cw, ch := x1-x0, y1-y0
	crop := make([]byte, 0, cw*ch*3)
	for y := y0; y < y1; y++ {
		crop = append(crop, rgb[(y*w+x0)*3:(y*w+x1)*3]...)
	}
	width := max(int(math.RoundToEven(float64(mirageWinH)*float64(cw)/float64(ch))), 1)
	strip := mirageResample(crop, ch, cw, mirageWinH, width, mirageBilinearTaps(mirageWinH, ch), mirageBilinearTaps(width, cw))
	count := 1
	if width > mirageWinW {
		count = (width-mirageWinW+mirageStep-1)/mirageStep + 1
	}
	var text []rune
	prev := 0
	for j := range count {
		xs := j * mirageStep
		win := make([]byte, mirageWinH*mirageWinW*3)
		for i := range win {
			win[i] = 127
		}
		n := min(max(width-xs, 0), mirageWinW)
		for y := range mirageWinH {
			copy(win[y*mirageWinW*3:y*mirageWinW*3+n*3], strip[(y*width+xs)*3:])
		}
		lg, err := m.ReadWindow(win)
		if err != nil {
			return "", err
		}
		lo, hi := 0, 68
		if xs > 0 {
			lo = 12
		}
		if xs+mirageWinW >= width {
			hi = (width - xs + 3) / 4
		}
		for f := lo; f < min(hi, mirageFrames); f++ {
			row := lg[f*mirageReaderClass : (f+1)*mirageReaderClass]
			label := 0
			for i, v := range row {
				if v > row[label] {
					label = i
				}
			}
			if label != 0 && label != prev && label-1 < len(m.Charset) {
				text = append(text, m.Charset[label-1])
			}
			prev = label
		}
	}
	return string(text), nil
}

// --- preprocessing ----------------------------------------------------------

// MirageImage is an RGB image resized to fit the 512 canvas (sides
// multiples of 32), placed at its top-left corner.
type MirageImage struct {
	RGB  []byte
	H, W int
}

type mirageTaps []struct {
	first int
	w     []float64
}

func mirageAreaTaps(nOut, nIn int) mirageTaps {
	scale := float64(nIn) / float64(nOut)
	t := make(mirageTaps, nOut)
	for o := range nOut {
		a, b := float64(o)*scale, float64(o+1)*scale
		first, last := int(math.Floor(a)), min(int(math.Ceil(b)), nIn)
		var w []float64
		tot := 0.0
		for i := first; i < last; i++ {
			v := max(math.Min(b, float64(i+1))-math.Max(a, float64(i)), 0)
			w = append(w, v)
			tot += v
		}
		for i := range w {
			w[i] /= tot
		}
		t[o].first, t[o].w = first, w
	}
	return t
}

func mirageBilinearTaps(nOut, nIn int) mirageTaps {
	scale := float64(nIn) / float64(nOut)
	t := make(mirageTaps, nOut)
	for o := range nOut {
		x := min(max((float64(o)+0.5)*scale-0.5, 0), float64(nIn-1))
		i0 := int(math.Floor(x))
		i1 := min(i0+1, nIn-1)
		f := x - float64(i0)
		t[o].first = i0
		if i1 == i0 {
			t[o].w = []float64{1}
		} else {
			t[o].w = []float64{1 - f, f}
		}
	}
	return t
}

func mirageResample(rgb []byte, h, w, oh, ow int, ty, tx mirageTaps) []byte {
	rows := make([]float64, oh*w*3)
	for o, tp := range ty {
		for k, wt := range tp.w {
			src := rgb[min(tp.first+k, h-1)*w*3:]
			dst := rows[o*w*3 : (o+1)*w*3]
			for i := range dst {
				dst[i] += wt * float64(src[i])
			}
		}
	}
	out := make([]byte, oh*ow*3)
	for y := range oh {
		for x, tp := range tx {
			for c := range 3 {
				v := 0.0
				for k, wt := range tp.w {
					v += wt * rows[(y*w+tp.first+k)*3+c]
				}
				out[(y*ow+x)*3+c] = byte(min(max(math.Floor(v+0.5), 0), 255))
			}
		}
	}
	return out
}

// MirageLetterbox resizes an h x w RGB image so it fits the 512 canvas with
// sides rounded to 32 (area filter when shrinking, bilinear otherwise).
func MirageLetterbox(rgb []byte, h, w int) (*MirageImage, error) {
	if h <= 0 || w <= 0 || h > 1<<14 || w > 1<<14 || len(rgb) != h*w*3 {
		return nil, fmt.Errorf("mirage: %dx%d is not a usable RGB image", w, h)
	}
	scale := math.Min(mirageCanvas/float64(w), mirageCanvas/float64(h))
	sideOf := func(dim int) int {
		t := scale * float64(dim)
		up := min(int(math.Ceil(t/32))*32, mirageCanvas)
		if up < 1 || float64(up)/math.Max(t, 1e-6) > 1.08 {
			return max(int(math.Floor(t/32))*32, 32)
		}
		return up
	}
	oh, ow := sideOf(h), sideOf(w)
	var ty, tx mirageTaps
	if ow < w || oh < h {
		ty, tx = mirageAreaTaps(oh, h), mirageAreaTaps(ow, w)
	} else {
		ty, tx = mirageBilinearTaps(oh, h), mirageBilinearTaps(ow, w)
	}
	return &MirageImage{RGB: mirageResample(rgb, h, w, oh, ow, ty, tx), H: oh, W: ow}, nil
}
