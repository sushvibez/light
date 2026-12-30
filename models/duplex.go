package models

import (
	"encoding/json"
	"fmt"
	"math"
	"os"
	"path/filepath"

	"github.com/sushvibez/light/internal/parallel"
	"github.com/sushvibez/light/internal/simd"
)

// RightNow Duplex v0 (RightNowAI/duplex-v0): the turn controller of a
// full-duplex voice endpoint. Two small causal transformers trained by the
// release, as the release's controller/ code runs them:
//
//   - a streaming audio encoder (38.7M): 16 kHz audio, a causal log-mel front
//     end (400-point Hann frames every 10 ms, no look-ahead, a fixed floor),
//     four mel frames per token, 12 pre-LN blocks with rotary positions and a
//     banded causal window of 250 tokens, then one 1280-wide vector every
//     40 ms (a distilled copy of Step-Audio R1.1's audio encoder);
//   - the controller (89.0M): per 80 ms frame the encoder's two vectors of the
//     caller's audio and of the agent's own output audio, summed through two
//     input projections, 12 blocks with a 375-frame window (30 s), and four
//     logits: WAIT, START, STOP, BACKCHANNEL.
//
// Offline (Forward over a whole clip) and frame by frame (DuplexSession.Step)
// are the same function, as in the release. The speech model behind the
// endpoint (Step-Audio R1.1, 33B) and its audio decoder are not part of the
// release and not here.

// DuplexLabels are the controller's classes, in logit order.
var DuplexLabels = [4]string{"WAIT", "START", "STOP", "BACKCHANNEL"}

const (
	dxSR        = 16000
	dxHop       = 160
	dxFFT       = 400
	dxMels      = 128
	dxPatch     = 4
	dxTail      = dxFFT - dxHop // 240 samples of history per new mel frame
	DuplexFrame = 1280          // samples of 16 kHz audio per 80 ms controller frame
	dxTokSamp   = dxHop * dxPatch
)

// dxBlock is the release's streaming.Block: pre-LN attention with a fused
// qkv projection and rotary (even, odd) pairs, then a GELU MLP.
type dxBlock struct {
	ln1W, ln1B, ln2W, ln2B []float32
	qkv, out, fc1, fc2     taLinear
}

type dxTransformer struct {
	dim, heads, window int
	blocks             []dxBlock
	inv                []float64 // rotary inverse frequencies (head dim / 2)
}

// DuplexEncoder is the release's StudentEncoder.
type DuplexEncoder struct {
	window, fb []float32 // Hann window (400), filterbank (128 x 201)
	inp, head  taLinear
	lnW, lnB   []float32
	tf         dxTransformer
	OutDim     int
	dftCos     []float32 // 201 x 400
	dftSin     []float32
}

// DuplexController is the release's Controller.
type DuplexController struct {
	inCaller, inSelf, head taLinear
	lnW, lnB               []float32
	tf                     dxTransformer
}

// DuplexV0 is the encoder and the controller together.
type DuplexV0 struct {
	Enc *DuplexEncoder
	Ctl *DuplexController
}

type dxCfgFile struct {
	Cfg map[string]int `json:"cfg"`
}

func readDxCfg(path string) (map[string]int, error) {
	raw, err := os.ReadFile(path)
	if err != nil {
		return nil, err
	}
	var c dxCfgFile
	if err := json.Unmarshal(raw, &c); err != nil {
		return nil, fmt.Errorf("duplex: %s: %w", path, err)
	}
	return c.Cfg, nil
}

// DuplexCheckpoints names the four files of a release folder: the
// checkpoints/ folder inside dir when there is one, else dir itself.
func DuplexCheckpoints(dir string) (encST, encJSON, ctlST, ctlJSON string) {
	base := dir
	if st, err := os.Stat(filepath.Join(dir, "checkpoints")); err == nil && st.IsDir() {
		base = filepath.Join(dir, "checkpoints")
	}
	return filepath.Join(base, "encoder.safetensors"), filepath.Join(base, "encoder.json"),
		filepath.Join(base, "controller.safetensors"), filepath.Join(base, "controller.json")
}

// LoadDuplexV0 loads a release folder (or one holding encoder.* and
// controller.* side by side).
func LoadDuplexV0(dir string) (*DuplexV0, error) {
	es, ej, cs, cj := DuplexCheckpoints(dir)
	enc, err := LoadDuplexEncoder(es, ej)
	if err != nil {
		return nil, err
	}
	ctl, err := LoadDuplexController(cs, cj)
	if err != nil {
		return nil, err
	}
	if ctl.inCaller.K != dxTokPerFrame*enc.OutDim {
		return nil, fmt.Errorf("duplex: controller reads %d-wide frames, the encoder writes %d x %d", ctl.inCaller.K, dxTokPerFrame, enc.OutDim)
	}
	return &DuplexV0{Enc: enc, Ctl: ctl}, nil
}

const dxTokPerFrame = DuplexFrame / dxTokSamp // 2

type dxWeights map[string]tinyASRTensor

func (w dxWeights) vec(k string, n int) ([]float32, error) {
	t, ok := w[k]
	if !ok {
		return nil, fmt.Errorf("duplex: tensor %s is missing", k)
	}
	if len(t.Data) != n {
		return nil, fmt.Errorf("duplex: tensor %s has %d values, want %d", k, len(t.Data), n)
	}
	return t.Data, nil
}

func (w dxWeights) lin(k string, n, kk int, bias bool) (taLinear, error) {
	W, err := w.vec(k+".weight", n*kk)
	if err != nil {
		return taLinear{}, err
	}
	l := taLinear{W: W, N: n, K: kk}
	if bias {
		if l.B, err = w.vec(k+".bias", n); err != nil {
			return taLinear{}, err
		}
	}
	return l, nil
}

func (w dxWeights) ln(k string, n int) ([]float32, []float32, error) {
	a, err := w.vec(k+".weight", n)
	if err != nil {
		return nil, nil, err
	}
	b, err := w.vec(k+".bias", n)
	return a, b, err
}

func loadDxTransformer(w dxWeights, dim, layers, heads, window int) (dxTransformer, error) {
	if dim <= 0 || heads <= 0 || dim%heads != 0 || (dim/heads)%2 != 0 || window < 1 {
		return dxTransformer{}, fmt.Errorf("duplex: bad transformer settings dim %d heads %d window %d", dim, heads, window)
	}
	tf := dxTransformer{dim: dim, heads: heads, window: window}
	dh := dim / heads
	tf.inv = make([]float64, dh/2)
	for i := range tf.inv {
		tf.inv[i] = 1.0 / math.Pow(10000.0, float64(2*i)/float64(dh))
	}
	for l := 0; l < layers; l++ {
		p := fmt.Sprintf("tf.blocks.%d.", l)
		var b dxBlock
		var err error
		if b.ln1W, b.ln1B, err = w.ln(p+"ln1", dim); err != nil {
			return tf, err
		}
		if b.ln2W, b.ln2B, err = w.ln(p+"ln2", dim); err != nil {
			return tf, err
		}
		if b.qkv, err = w.lin(p+"qkv", 3*dim, dim, true); err != nil {
			return tf, err
		}
		if b.out, err = w.lin(p+"out", dim, dim, true); err != nil {
			return tf, err
		}
		if b.fc1, err = w.lin(p+"mlp.0", 4*dim, dim, true); err != nil {
			return tf, err
		}
		if b.fc2, err = w.lin(p+"mlp.2", dim, 4*dim, true); err != nil {
			return tf, err
		}
		tf.blocks = append(tf.blocks, b)
	}
	if _, ok := w[fmt.Sprintf("tf.blocks.%d.qkv.weight", layers)]; ok {
		return tf, fmt.Errorf("duplex: the checkpoint has more than %d blocks", layers)
	}
	return tf, nil
}

func cfgInt(cfg map[string]int, k string) (int, error) {
	v, ok := cfg[k]
	if !ok || v <= 0 {
		return 0, fmt.Errorf("duplex: config setting %s is missing", k)
	}
	return v, nil
}

func cfgInts(cfg map[string]int, keys ...string) ([]int, error) {
	out := make([]int, len(keys))
	for i, k := range keys {
		v, err := cfgInt(cfg, k)
		if err != nil {
			return nil, err
		}
		out[i] = v
	}
	return out, nil
}

// LoadDuplexEncoder loads encoder.safetensors with its encoder.json.
func LoadDuplexEncoder(st, js string) (*DuplexEncoder, error) {
	cfg, err := readDxCfg(js)
	if err != nil {
		return nil, err
	}
	c, err := cfgInts(cfg, "dim", "layers", "heads", "window", "out_dim")
	if err != nil {
		return nil, err
	}
	w := dxWeights{}
	if err := readF32Safetensors(st, w); err != nil {
		return nil, err
	}
	e := &DuplexEncoder{OutDim: c[4]}
	if e.window, err = w.vec("mel.window", dxFFT); err != nil {
		return nil, err
	}
	if e.fb, err = w.vec("mel.fb", dxMels*(dxFFT/2+1)); err != nil {
		return nil, err
	}
	if e.inp, err = w.lin("inp", c[0], dxPatch*dxMels, true); err != nil {
		return nil, err
	}
	if e.lnW, e.lnB, err = w.ln("ln", c[0]); err != nil {
		return nil, err
	}
	if e.head, err = w.lin("head", c[4], c[0], true); err != nil {
		return nil, err
	}
	if e.tf, err = loadDxTransformer(w, c[0], c[1], c[2], c[3]); err != nil {
		return nil, err
	}
	e.initDFT()
	return e, nil
}

// LoadDuplexController loads controller.safetensors with its controller.json.
func LoadDuplexController(st, js string) (*DuplexController, error) {
	cfg, err := readDxCfg(js)
	if err != nil {
		return nil, err
	}
	c, err := cfgInts(cfg, "feat_dim", "dim", "layers", "heads", "window")
	if err != nil {
		return nil, err
	}
	w := dxWeights{}
	if err := readF32Safetensors(st, w); err != nil {
		return nil, err
	}
	m := &DuplexController{}
	in := dxTokPerFrame * c[0]
	if m.inCaller, err = w.lin("in_caller", c[1], in, true); err != nil {
		return nil, err
	}
	if m.inSelf, err = w.lin("in_self", c[1], in, true); err != nil {
		return nil, err
	}
	if m.lnW, m.lnB, err = w.ln("ln", c[1]); err != nil {
		return nil, err
	}
	if m.head, err = w.lin("head", len(DuplexLabels), c[1], true); err != nil {
		return nil, err
	}
	if m.tf, err = loadDxTransformer(w, c[1], c[2], c[3], c[4]); err != nil {
		return nil, err
	}
	return m, nil
}

// ---------------------------------------------------------------------------
// transformer

func dxLayerNorm(x []float32, rows, d int, w, b, out []float32) {
	for r := 0; r < rows; r++ {
		row := x[r*d : (r+1)*d]
		var mean float64
		for _, v := range row {
			mean += float64(v)
		}
		mean /= float64(d)
		var vr float64
		for _, v := range row {
			dv := float64(v) - mean
			vr += dv * dv
		}
		inv := 1 / math.Sqrt(vr/float64(d)+1e-5)
		o := out[r*d : (r+1)*d]
		for i, v := range row {
			o[i] = float32((float64(v)-mean)*inv)*w[i] + b[i]
		}
	}
}

// rope rotates the (even, odd) pairs of every head of t rows of q/k
// (row stride ld, offset off) at positions pos0.. as the release does: float64
// angles, float32 cos / sin.
func (tf *dxTransformer) rope(x []float32, t, ld, off int, pos0 int) {
	dh := tf.dim / tf.heads
	half := dh / 2
	cs := make([]float32, half)
	sn := make([]float32, half)
	for r := 0; r < t; r++ {
		p := float64(pos0 + r)
		for i := 0; i < half; i++ {
			a := p * tf.inv[i]
			cs[i], sn[i] = float32(math.Cos(a)), float32(math.Sin(a))
		}
		for h := 0; h < tf.heads; h++ {
			v := x[r*ld+off+h*dh : r*ld+off+(h+1)*dh]
			for i := 0; i < half; i++ {
				x1, x2 := v[2*i], v[2*i+1]
				v[2*i] = x1*cs[i] - x2*sn[i]
				v[2*i+1] = x1*sn[i] + x2*cs[i]
			}
		}
	}
}

// dxKV is one layer's keys and values (already rotated) of the most
// recent tokens, row-major [n, dim], with the position of row 0.
type dxKV struct {
	k, v []float32
	pos0 int
}

// attend computes attention of t query rows (positions qpos0..) over the
// keys in kv (positions kv.pos0..), each query seeing the keys at distances
// 0..window-1 behind it. q is [t, dim]; the result goes into out [t, dim].
func (tf *dxTransformer) attend(q []float32, t, qpos0 int, kv *dxKV, out []float32) {
	d, H := tf.dim, tf.heads
	dh := d / H
	n := len(kv.k) / d
	scale := float32(1 / math.Sqrt(float64(dh)))
	parallel.For(t*H, max(1, 8192/(tf.window*dh+1)), func(lo, hi int) {
		sc := make([]float32, n)
		acc := make([]float64, dh)
		for job := lo; job < hi; job++ {
			r, h := job/H, job%H
			p := qpos0 + r
			j0 := max(0, p-tf.window+1-kv.pos0)
			j1 := min(n, p-kv.pos0+1)
			qv := q[r*d+h*dh : r*d+(h+1)*dh]
			o := out[r*d+h*dh : r*d+(h+1)*dh]
			if j1 <= j0 {
				for i := range o {
					o[i] = 0
				}
				continue
			}
			m := float32(math.Inf(-1))
			for j := j0; j < j1; j++ {
				s := simd.Dot(qv, kv.k[j*d+h*dh:j*d+(h+1)*dh]) * scale
				sc[j] = s
				if s > m {
					m = s
				}
			}
			var sum float64
			for j := j0; j < j1; j++ {
				e := math.Exp(float64(sc[j] - m))
				sc[j] = float32(e)
				sum += e
			}
			for i := range acc {
				acc[i] = 0
			}
			for j := j0; j < j1; j++ {
				wj := float64(sc[j])
				vv := kv.v[j*d+h*dh : j*d+(h+1)*dh]
				for i, x := range vv {
					acc[i] += wj * float64(x)
				}
			}
			for i := range o {
				o[i] = float32(acc[i] / sum)
			}
		}
	})
}

// forward runs t new tokens x [t, dim] at positions pos0.. through every
// block. With caches nil the tokens see only each other (an offline clip);
// with caches (one per block) they also see the cached tokens, and the
// caches keep the last window-1 tokens afterwards.
func (tf *dxTransformer) forward(x []float32, t, pos0 int, caches []dxKV) []float32 {
	d := tf.dim
	h := make([]float32, t*d)
	qkv := make([]float32, t*3*d)
	att := make([]float32, t*d)
	for bi := range tf.blocks {
		b := &tf.blocks[bi]
		dxLayerNorm(x, t, d, b.ln1W, b.ln1B, h)
		b.qkv.applyInto(h, t, qkv)
		tf.rope(qkv, t, 3*d, 0, pos0)
		tf.rope(qkv, t, 3*d, d, pos0)
		q := make([]float32, t*d)
		kn := make([]float32, t*d)
		vn := make([]float32, t*d)
		for r := 0; r < t; r++ {
			copy(q[r*d:(r+1)*d], qkv[r*3*d:r*3*d+d])
			copy(kn[r*d:(r+1)*d], qkv[r*3*d+d:r*3*d+2*d])
			copy(vn[r*d:(r+1)*d], qkv[r*3*d+2*d:r*3*d+3*d])
		}
		kv := dxKV{k: kn, v: vn, pos0: pos0}
		if caches != nil {
			c := &caches[bi]
			kv = dxKV{k: append(append([]float32(nil), c.k...), kn...), v: append(append([]float32(nil), c.v...), vn...), pos0: pos0 - len(c.k)/d}
		}
		tf.attend(q, t, pos0, &kv, att)
		if caches != nil {
			keep := min(tf.window-1, len(kv.k)/d)
			n := len(kv.k) / d
			caches[bi] = dxKV{k: kv.k[(n-keep)*d:], v: kv.v[(n-keep)*d:], pos0: kv.pos0 + n - keep}
		}
		o := b.out.apply(att, t)
		for i := range x {
			x[i] += o[i]
		}
		dxLayerNorm(x, t, d, b.ln2W, b.ln2B, h)
		m := b.fc1.apply(h, t)
		simd.GELUErf(m, m)
		o = b.fc2.apply(m, t)
		for i := range x {
			x[i] += o[i]
		}
	}
	return x
}

// ---------------------------------------------------------------------------
// encoder

func (e *DuplexEncoder) initDFT() {
	nb := dxFFT/2 + 1
	e.dftCos = make([]float32, nb*dxFFT)
	e.dftSin = make([]float32, nb*dxFFT)
	for f := 0; f < nb; f++ {
		for n := 0; n < dxFFT; n++ {
			a := 2 * math.Pi * float64((f*n)%dxFFT) / dxFFT
			e.dftCos[f*dxFFT+n] = float32(math.Cos(a))
			e.dftSin[f*dxFFT+n] = float32(math.Sin(a))
		}
	}
}

// LogMel is the release's StreamingMel: wav (a multiple of 160 samples)
// after tail (240 samples of history; nil: zeros) to len(wav)/160 frames of
// 128 log-mels, and the new tail.
func (e *DuplexEncoder) LogMel(wav, tail []float32) ([]float32, []float32) {
	if len(wav)%dxHop != 0 {
		panic("duplex: LogMel needs a multiple of 160 samples")
	}
	if tail == nil {
		tail = make([]float32, dxTail)
	}
	x := append(append(make([]float32, 0, dxTail+len(wav)), tail...), wav...)
	nf := len(wav) / dxHop
	nb := dxFFT/2 + 1
	out := make([]float32, nf*dxMels)
	parallel.For(nf, 8, func(lo, hi int) {
		fr := make([]float32, dxFFT)
		pw := make([]float32, nb)
		for i := lo; i < hi; i++ {
			seg := x[i*dxHop : i*dxHop+dxFFT]
			for n := range fr {
				fr[n] = seg[n] * e.window[n]
			}
			for f := 0; f < nb; f++ {
				var re, im float64
				cr, ci := e.dftCos[f*dxFFT:(f+1)*dxFFT], e.dftSin[f*dxFFT:(f+1)*dxFFT]
				for n, v := range fr {
					re += float64(v) * float64(cr[n])
					im += float64(v) * float64(ci[n])
				}
				pw[f] = float32(re*re + im*im)
			}
			o := out[i*dxMels : (i+1)*dxMels]
			for m := 0; m < dxMels; m++ {
				s := simd.Dot(pw, e.fb[m*nb:(m+1)*nb])
				if s < 1e-6 {
					s = 1e-6
				}
				o[m] = (float32(math.Log10(float64(s))) + 4) / 4
			}
		}
	})
	return out, append([]float32(nil), x[len(x)-dxTail:]...)
}

// fromMel runs logmel frames (a multiple of 4) at token position pos0
// through the encoder; caches as in dxTransformer.forward.
func (e *DuplexEncoder) fromMel(logmel []float32, pos0 int, caches []dxKV) []float32 {
	t := len(logmel) / (dxPatch * dxMels)
	x := e.inp.apply(logmel, t)
	x = e.tf.forward(x, t, pos0, caches)
	h := make([]float32, len(x))
	dxLayerNorm(x, t, e.tf.dim, e.lnW, e.lnB, h)
	return e.head.apply(h, t)
}

// Forward encodes a whole clip of 16 kHz audio (a multiple of 640
// samples): len(wav)/640 rows of OutDim, 25 per second.
func (e *DuplexEncoder) Forward(wav []float32) []float32 {
	if len(wav)%dxTokSamp != 0 {
		panic("duplex: the encoder needs a multiple of 640 samples")
	}
	mel, _ := e.LogMel(wav, nil)
	return e.fromMel(mel, 0, nil)
}

// ---------------------------------------------------------------------------
// controller

// Forward maps whole-clip encoder features of the caller and of the agent's
// own audio ([2T, featDim] each) to T rows of 4 logits.
func (c *DuplexController) Forward(caller, own []float32) []float32 {
	return c.run(caller, own, 0, nil)
}

func (c *DuplexController) run(caller, own []float32, pos0 int, caches []dxKV) []float32 {
	t := len(caller) / c.inCaller.K
	x := c.inCaller.apply(caller, t)
	y := c.inSelf.apply(own, t)
	for i := range x {
		x[i] += y[i]
	}
	x = c.tf.forward(x, t, pos0, caches)
	h := make([]float32, len(x))
	dxLayerNorm(x, t, c.tf.dim, c.lnW, c.lnB, h)
	return c.head.apply(h, t)
}

// Logits runs the whole pipeline offline: caller and own audio (16 kHz,
// equal lengths, a multiple of 1280 samples) to one row of 4 logits per
// 80 ms frame. The encoder features come back too ([2T, OutDim] each).
func (m *DuplexV0) Logits(caller, own []float32) (logits, fCaller, fOwn []float32) {
	fCaller = m.Enc.Forward(caller)
	fOwn = m.Enc.Forward(own)
	return m.Ctl.Forward(fCaller, fOwn), fCaller, fOwn
}

// DuplexSession is the release's DuplexController session: one Step per
// 80 ms frame of caller audio and of the agent's own output audio.
type DuplexSession struct {
	m              *DuplexV0
	tails          [2][]float32
	encCache       [2][]dxKV
	ctlCache       []dxKV
	encPos, ctlPos int
}

// NewSession starts a streaming session.
func (m *DuplexV0) NewSession() *DuplexSession {
	s := &DuplexSession{m: m, ctlCache: make([]dxKV, len(m.Ctl.tf.blocks))}
	for i := range s.encCache {
		s.encCache[i] = make([]dxKV, len(m.Enc.tf.blocks))
	}
	return s
}

// Step takes one 80 ms frame (1280 samples at 16 kHz) of each stream and
// returns the four logits for that frame.
func (s *DuplexSession) Step(caller, own []float32) [4]float32 {
	if len(caller) != DuplexFrame || len(own) != DuplexFrame {
		panic("duplex: Step needs 1280 samples per stream")
	}
	var feats [2][]float32
	for i, w := range [2][]float32{caller, own} {
		var mel []float32
		mel, s.tails[i] = s.m.Enc.LogMel(w, s.tails[i])
		feats[i] = s.m.Enc.fromMel(mel, s.encPos, s.encCache[i])
	}
	s.encPos += dxTokPerFrame
	lg := s.m.Ctl.run(feats[0], feats[1], s.ctlPos, s.ctlCache)
	s.ctlPos++
	return [4]float32{lg[0], lg[1], lg[2], lg[3]}
}

// DuplexSoftmax turns a row of logits into probabilities.
func DuplexSoftmax(l [4]float32) [4]float32 {
	m := max(l[0], l[1], l[2], l[3])
	var e [4]float64
	var s float64
	for i, v := range l {
		e[i] = math.Exp(float64(v - m))
		s += e[i]
	}
	var p [4]float32
	for i := range p {
		p[i] = float32(e[i] / s)
	}
	return p
}

// DuplexEvent is a run of frames with the same argmax label.
type DuplexEvent struct {
	Label      string
	Start, End float64 // seconds
	Frames     int
}

// DuplexTimeline groups per-frame argmax labels into runs.
func DuplexTimeline(logits []float32) []DuplexEvent {
	var ev []DuplexEvent
	for f := 0; f*4 < len(logits); f++ {
		row := logits[f*4 : f*4+4]
		best := 0
		for i := 1; i < 4; i++ {
			if row[i] > row[best] {
				best = i
			}
		}
		t0 := float64(f) * 0.08
		if n := len(ev); n > 0 && ev[n-1].Label == DuplexLabels[best] {
			ev[n-1].End = t0 + 0.08
			ev[n-1].Frames++
			continue
		}
		ev = append(ev, DuplexEvent{Label: DuplexLabels[best], Start: t0, End: t0 + 0.08, Frames: 1})
	}
	return ev
}

// IsDuplexV0 reports whether dir looks like a duplex-v0 release.
func IsDuplexV0(dir string) bool {
	es, _, cs, _ := DuplexCheckpoints(dir)
	_, e1 := os.Stat(es)
	_, e2 := os.Stat(cs)
	return e1 == nil && e2 == nil
}
