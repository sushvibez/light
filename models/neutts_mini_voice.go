package models

import (
	"fmt"
	"math"
	"math/cmplx"
	"slices"
	"sort"
)

// NeuTTS Mini's voice cloning: the voice encoder (GGUF arch "voiceenc", a
// strided SEANet and a windowed transformer to the decoder's latents) and
// the release's voice making (runtime/.../minitts/voice_make.cpp), which
// times the transcript's words on the recording with two of the
// backbone's attention heads, trims and levels the recording, and writes
// the latents with a timed stream (an MTV1 voice).

// NeuTTSMiniEncoder is the voice encoder.
type NeuTTSMiniEncoder struct {
	Dim, Heads, Window, SR int
	eps                    float32
	stages, context, spf   int
	convs                  []ntEncConv
	layers                 []ntEncLayer
	down                   []float32
	ropeInv                []float32
}

// ntEncConv is a strided conv on im2col rows: w[o*(k*cin)+tap*cin+c].
type ntEncConv struct {
	w, b                 []float32
	k, stride, cin, cout int
}

type ntEncLayer struct{ n1, n1b, qkv, o, ls1, n2, n2b, fc1, fc2, ls2 []float32 }

// LoadNeuTTSMiniEncoder reads neutts-voice-encoder-q8_0.gguf.
func LoadNeuTTSMiniEncoder(path string) (*NeuTTSMiniEncoder, error) {
	g, fh, err := openNtGGUF(path)
	if err != nil {
		return nil, err
	}
	defer fh.Close()
	if a := g.str("general.architecture"); a != "voiceenc" {
		return nil, fmt.Errorf("%s: not a voice encoder (general.architecture %q)", path, a)
	}
	e := &NeuTTSMiniEncoder{Dim: g.u("voiceenc.dim"), Heads: g.u("voiceenc.heads"), Window: g.u("voiceenc.window"), SR: g.u("voiceenc.sample_rate")}
	e.eps = float32(g.fl("voiceenc.norm_eps"))
	ratios := g.ints("voiceenc.ratios")
	if g.err != nil {
		return nil, g.err
	}
	e.stages = len(ratios)
	conv := func(p string, stride, cin int) int {
		dims := g.dims(p + ".weight")
		c := ntEncConv{w: g.t(p + ".weight"), b: g.t(p + ".bias"), stride: stride, cin: cin}
		if g.err != nil {
			return 0
		}
		c.k, c.cout = dims[0]/cin, dims[1]
		if dims[0]%cin != 0 || len(c.b) != c.cout || c.k < stride {
			g.err = fmt.Errorf("%s: bad shape of %s", path, p)
			return 0
		}
		e.convs = append(e.convs, c)
		return c.cout
	}
	ch, hop := conv("conv0", 1, 1), 1
	if g.err != nil {
		return nil, g.err
	}
	ctx := e.convs[0].k - 1
	for s := 0; s < e.stages; s++ {
		p := fmt.Sprintf("st%d", s)
		mid := conv(p+".res1", 1, ch)
		if conv(p+".res2", 1, mid) != ch && g.err == nil {
			return nil, fmt.Errorf("%s: bad residual unit %s", path, p)
		}
		if g.err != nil {
			return nil, g.err
		}
		ctx += (e.convs[len(e.convs)-2].k - 1) * hop
		ch = conv(p+".down", ratios[s], ch)
		if g.err != nil {
			return nil, g.err
		}
		ctx += (e.convs[len(e.convs)-1].k - ratios[s]) * hop
		hop *= ratios[s]
	}
	if conv("last", 1, ch) != e.Dim && g.err == nil {
		return nil, fmt.Errorf("%s: bad last conv", path)
	}
	if g.err != nil {
		return nil, g.err
	}
	ctx += (e.convs[len(e.convs)-1].k - 1) * hop
	e.spf = 2 * hop
	e.context = (ctx + e.spf - 1) / e.spf
	for l := 0; l < g.u("voiceenc.layers"); l++ {
		p := fmt.Sprintf("tf.%d.", l)
		e.layers = append(e.layers, ntEncLayer{g.t(p + "n1"), g.t(p + "n1b"), g.t(p + "qkv"), g.t(p + "o"), g.t(p + "ls1"),
			g.t(p + "n2"), g.t(p + "n2b"), g.t(p + "fc1"), g.t(p + "fc2"), g.t(p + "ls2")})
	}
	e.down = g.t("down.weight")
	if g.err != nil {
		return nil, g.err
	}
	if len(e.down) != 4*e.Dim*512 {
		return nil, fmt.Errorf("%s: bad down.weight", path)
	}
	half := e.Dim / e.Heads / 2
	for i := 0; i < half; i++ {
		e.ropeInv = append(e.ropeInv, 1/float32(math.Pow(10000, float64(float32(i)/float32(half)))))
	}
	return e, nil
}

func (c *ntEncConv) apply(x []float32, T int) []float32 {
	pad := c.k - c.stride
	e := x
	if pad > 0 {
		e = append(make([]float32, pad*c.cin), x...)
	}
	n := T / c.stride
	y := make([]float32, n*c.cout)
	K := c.k * c.cin
	ntParallel(n, func(t int) {
		col := e[t*c.stride*c.cin : t*c.stride*c.cin+K]
		for o := 0; o < c.cout; o++ {
			y[t*c.cout+o] = ntDot(col, c.w[o*K:o*K+K]) + c.b[o]
		}
	})
	return y
}

func ntElu(x []float32) []float32 {
	out := make([]float32, len(x))
	for i, v := range x {
		if v > 0 {
			out[i] = v
		} else {
			out[i] = float32(math.Expm1(float64(v)))
		}
	}
	return out
}

func (e *NeuTTSMiniEncoder) seanet(pcm []float32, context, frames int) []float32 {
	n := (context + frames) * e.spf
	x := e.convs[0].apply(pcm[:n], n)
	T := n
	for s := 0; s < e.stages; s++ {
		cv := e.convs[1+3*s:]
		h := cv[0].apply(ntElu(x), T)
		h = cv[1].apply(ntElu(h), T)
		for i := range x {
			x[i] += h[i]
		}
		x = cv[2].apply(ntElu(x), T)
		T /= cv[2].stride
	}
	x = e.convs[len(e.convs)-1].apply(ntElu(x), T)
	return x[2*context*e.Dim : 2*(context+frames)*e.Dim]
}

func (e *NeuTTSMiniEncoder) transformer(x []float32, frames int) []float32 {
	dim, H := e.Dim, e.Heads
	dh := dim / H
	T := 2 * frames
	h := make([]float32, T*dim)
	qkv := make([]float32, T*3*dim)
	att := make([]float32, T*dim)
	tmp := make([]float32, T*dim)
	scale := 1 / float32(math.Sqrt(float64(dh)))
	for _, L := range e.layers {
		ff := len(L.fc1) / dim
		for i := 0; i < T; i++ {
			ntLayerNorm(h[i*dim:i*dim+dim], x[i*dim:i*dim+dim], L.n1, L.n1b, e.eps)
		}
		ntLinear(qkv, h, T, dim, L.qkv, 3*dim, nil)
		for i := 0; i < T; i++ {
			for hh := 0; hh < 2*H; hh++ {
				ntRopeOps(qkv[i*3*dim+hh*dh:i*3*dim+hh*dh+dh], e.ropeInv, i)
			}
		}
		ntParallel(T*H, func(job int) {
			i, hh := job/H, job%H
			q := qkv[i*3*dim+hh*dh : i*3*dim+hh*dh+dh]
			j0 := max(0, i-e.Window+1)
			s := make([]float32, i-j0+1)
			for j := j0; j <= i; j++ {
				s[j-j0] = ntDot(q, qkv[j*3*dim+dim+hh*dh:j*3*dim+dim+hh*dh+dh])
			}
			ntSoftmaxRow(s, scale)
			o := att[i*dim+hh*dh : i*dim+hh*dh+dh]
			for c := range o {
				o[c] = 0
			}
			for j := j0; j <= i; j++ {
				v := qkv[j*3*dim+2*dim+hh*dh:]
				for c := range o {
					o[c] += s[j-j0] * v[c]
				}
			}
		})
		ntLinear(tmp, att, T, dim, L.o, dim, nil)
		for i := range x {
			x[i] += tmp[i] * L.ls1[i%dim]
		}
		for i := 0; i < T; i++ {
			ntLayerNorm(h[i*dim:i*dim+dim], x[i*dim:i*dim+dim], L.n2, L.n2b, e.eps)
		}
		f := make([]float32, T*ff)
		ntLinear(f, h, T, dim, L.fc1, ff, nil)
		for i, v := range f {
			f[i] = 0.5 * v * (1 + float32(math.Erf(float64(v*float32(1/math.Sqrt2)))))
		}
		ntLinear(tmp, f, T, ff, L.fc2, dim, nil)
		for i := range x {
			x[i] += tmp[i] * L.ls2[i%dim]
		}
	}
	cat := append(append(slices.Clone(x[:dim]), x[:dim]...), x...)
	y := make([]float32, frames*512)
	cols := make([]float32, frames*4*dim)
	for f := 0; f < frames; f++ {
		copy(cols[f*4*dim:], cat[2*f*dim:2*f*dim+4*dim])
	}
	ntLinear(y, cols, frames, 4*dim, e.down, 512, nil)
	return y
}

// Encode maps audio at the encoder's rate to latents (frames, 512), one
// frame per 0.08 s.
func (e *NeuTTSMiniEncoder) Encode(pcm []float32) ([]float32, int, error) {
	frames := (len(pcm) + e.spf - 1) / e.spf
	if frames <= 0 {
		return nil, 0, fmt.Errorf("voice encoder: no audio")
	}
	w := make([]float32, frames*e.spf)
	copy(w, pcm)
	x := make([]float32, 2*frames*e.Dim)
	const chunk = 12
	for f := 0; f < frames; f += chunk {
		before := min(f, e.context)
		copy(x[2*f*e.Dim:], e.seanet(w[(f-before)*e.spf:], before, min(chunk, frames-f)))
	}
	return e.transformer(x, frames), frames, nil
}

// ---------------------------------------------------------------- voice making

// The release's voice warnings (NEUTTS_VOICE_WARN_*).
const (
	NeuTTSVoiceShort      = 1 << 0
	NeuTTSVoiceLong       = 1 << 1
	NeuTTSVoiceEdgeNoise  = 1 << 2
	NeuTTSVoiceTiming     = 1 << 3
	NeuTTSVoiceTranscript = 1 << 4
	NeuTTSVoiceNoisy      = 1 << 5
	NeuTTSVoicePhone      = 1 << 6
	NeuTTSVoiceEcho       = 1 << 7
)

type ntRefusal struct{ msg string }

func (r *ntRefusal) Error() string { return r.msg }

func ntBesselI0(x float64) float64 {
	s, t := 1.0, 1.0
	for k := 1; t > 1e-12*s; k++ {
		t *= (x / float64(2*k)) * (x / float64(2*k))
		s += t
	}
	return s
}

func ntGCD(a, b int) int {
	for b != 0 {
		a, b = b, a%b
	}
	return a
}

// ntResample is the runtime's Kaiser-windowed polyphase resampler.
func ntResample(x []float32, from, to int) []float32 {
	if from == to {
		return slices.Clone(x)
	}
	g := ntGCD(from, to)
	L, M := int64(to/g), int64(from/g)
	ratio := math.Min(1, float64(to)/float64(from))
	cut, half, beta := 0.955*ratio, 80/ratio, 12.0
	H := int64(math.Ceil(half))
	bank := make([][]float32, L)
	i0 := ntBesselI0(beta)
	for p := int64(0); p < L; p++ {
		var h []float64
		sum := 0.0
		for k := -H + 1; k <= H; k++ {
			t := float64(k) - float64(p)/float64(L)
			u, a := t/half, math.Pi*cut*t
			v := 0.0
			if math.Abs(u) < 1 {
				sinc := 1.0
				if a != 0 {
					sinc = math.Sin(a) / a
				}
				v = cut * sinc * ntBesselI0(beta*math.Sqrt(1-u*u)) / i0
			}
			h = append(h, v)
			sum += v
		}
		for _, v := range h {
			bank[p] = append(bank[p], float32(v/sum))
		}
	}
	n := int64(len(x))
	y := make([]float32, (n*L+M/2)/M)
	for i := range y {
		at := int64(i) * M
		q := at / L
		h := bank[at%L]
		lo, hi := max(0, q-H+1), min(n-1, q+H)
		s := 0.0
		for k := lo; k <= hi; k++ {
			s += float64(x[k]) * float64(h[k-q+H-1])
		}
		y[i] = float32(s)
	}
	return y
}

func ntSpeechLevels(x []float32, sr int) (e []float64, level float64, ok bool) {
	hop := sr / 100
	m := len(x) / hop
	if m < 10 {
		return nil, 0, false
	}
	p := make([]float64, m)
	e = make([]float64, m)
	for i := 0; i < m; i++ {
		for k := i * hop; k < (i+1)*hop; k++ {
			p[i] += float64(x[k]) * float64(x[k]) / float64(hop)
		}
	}
	for i := 0; i < m; i++ {
		e[i] = 10 * math.Log10((p[max(i-1, 0)]+p[i]+p[min(i+1, m-1)])/3+1e-10)
	}
	s := slices.Clone(e)
	sort.Float64s(s)
	loud, quiet := s[int(0.95*float64(m-1))], s[int(0.05*float64(m-1))]
	if loud < -60 {
		return nil, 0, false
	}
	return e, math.Max(loud-35, math.Min(quiet+8, loud-15)), true
}

func ntFindSpeech(x []float32, sr int) (start, end float64, ok bool) {
	e, level, ok := ntSpeechLevels(x, sr)
	if !ok {
		return 0, 0, false
	}
	m := len(e)
	const run = 6
	runAt := func(i int) bool {
		for k := i; k < i+run; k++ {
			if k >= m || e[k] <= level {
				return false
			}
		}
		return true
	}
	a, b := 0, m
	for a < m && !runAt(a) {
		a++
	}
	if a < m {
		for b-run > a && !runAt(b-run) {
			b--
		}
	} else {
		a = 0
		for e[a] <= level {
			a++
		}
		for e[b-1] <= level {
			b--
		}
	}
	return float64(a) * 0.01, float64(b) * 0.01, true
}

func ntToRMS(y []float32) []float32 {
	s := 0.0
	for _, v := range y {
		s += float64(v) * float64(v)
	}
	g := math.Pow(10, -25.0/20) / math.Max(math.Sqrt(s/float64(max(1, len(y)))), 1e-9)
	out := make([]float32, len(y))
	for i, v := range y {
		out[i] = float32(float64(v) * g)
	}
	return out
}

func ntPercentile(v []float64, q float64) float64 {
	v = slices.Clone(v)
	sort.Float64s(v)
	at := float64(len(v)-1) * (q / 100)
	i := int(at)
	if i+1 >= len(v) {
		return v[len(v)-1]
	}
	t, d := at-float64(i), v[i+1]-v[i]
	if t >= 0.5 {
		return v[i+1] - d*(1-t)
	}
	return v[i] + d*t
}

func ntFrameDB(w []float32, sr int) []float64 {
	h, win := max(1, int(0.005*float64(sr))), max(2, int(0.010*float64(sr)))
	n := 1
	if len(w) >= win {
		n = (len(w)-win)/h + 1
	}
	db := make([]float64, n)
	for i := range db {
		a, b := min(len(w), i*h), min(len(w), i*h+win)
		s := 0.0
		for k := a; k < b; k++ {
			s += float64(w[k]) * float64(w[k])
		}
		db[i] = float64(float32(20 * math.Log10(math.Max(math.Sqrt(s/float64(max(1, b-a))), 1e-9))))
	}
	return db
}

type ntSpan struct{ a, b float64 }

type ntLoose struct{ rel, t0, t1 float64 }

const ntSR16 = 16000

func ntLooseSound(w16 []float32, spans []ntSpan) []ntLoose {
	const hop = 0.005
	db := ntFrameDB(w16, ntSR16)
	n := len(db)
	dt := float64(int(hop*ntSR16)) / ntSR16
	low, p95 := ntPercentile(db, 5), ntPercentile(db, 95)
	floor := low + 0.4*math.Max(p95-low, 1)
	free := make([]bool, n)
	for i := range free {
		free[i] = !(db[i] < floor)
	}
	g := func(t float64) int { return int(math.Min(math.Max(math.RoundToEven(t/hop), 0), float64(n))) }
	for _, s := range spans {
		if !math.IsNaN(s.a) {
			for i := g(s.a); i < g(s.b); i++ {
				free[i] = false
			}
		}
	}
	var out []ntLoose
	for i, j := 0, 0; i < n; i = j {
		for j = i + 1; free[i] && j < n && free[j]; {
			j++
		}
		if !free[i] {
			continue
		}
		t0, t1 := float64(i)*hop, float64(j)*hop
		if 1000*(t1-t0) < 20 {
			continue
		}
		a := int(t0 / dt)
		b := min(n, max(int(t1/dt), a+1))
		out = append(out, ntLoose{slices.Max(db[a:b]) - p95, t0, t1})
	}
	return out
}

func ntHits(r []ntSpan, a, b float64) bool {
	if !(a < b) {
		return false
	}
	for _, s := range r {
		if s.a < b && s.b > a {
			return true
		}
	}
	return false
}

const (
	ntTailS      = 0.48
	ntLoudDB     = -9.0
	ntLoudMS     = 40.0
	ntEpsS       = 1e-6
	ntLongS      = 2.0
	ntKeepS      = 0.3
	ntWordCapS   = 1.98
	ntShortWords = 1.0
	ntPreS       = 0.16
	ntMaxS       = 20.0
	ntWarnShortS = 3.0
	ntWarnLongS  = 15.0
	ntMatchMin   = 0.45
	ntGapCloseS  = 0.05
	ntTooMany    = "too many words for the recording's length"
	ntMaxPieces  = 6.0
)

func ntTrimFrames(first, last float64, n int, T float64, loud, anyS []ntSpan) (from, to int, ok bool) {
	f0, e0 := int(math.Floor(first/ntF+1e-9)), min(int(math.Ceil(last/ntF-1e-9)), n)
	start, end := 0, 0
	switch {
	case f0 >= 1 && !ntHits(loud, float64(f0-1)*ntF, first):
		start = f0 - 1
	case !ntHits(loud, float64(f0)*ntF, first):
		start = f0
	default:
		return 0, 0, false
	}
	switch {
	case e0+1 <= n && !ntHits(loud, last, float64(e0+1)*ntF):
		end = e0 + 1
	case !ntHits(loud, last, float64(e0)*ntF):
		end = e0
	default:
		return 0, 0, false
	}
	r := T
	for _, s := range anyS {
		if s.a >= last {
			r = math.Min(r, s.a)
		}
	}
	e := min(max(end, int(math.Floor(math.Min(math.Min(last+ntTailS, r), T)/ntF+1e-9))), n)
	blocked := func() bool {
		for _, s := range anyS {
			if s.a < float64(e)*ntF-ntEpsS && s.b > float64(end)*ntF+ntEpsS {
				return true
			}
		}
		return false
	}
	for e > end && blocked() {
		e--
	}
	return start, max(e, end), true
}

func ntRoom(y []float32, sr int, n int) []float32 {
	h := int(0.05 * float64(sr))
	stop := 1
	if len(y) > h {
		stop = max(1, len(y)-h)
	}
	best := 0
	low := math.Inf(1)
	for i := 0; i < stop; i += max(1, h/2) {
		b := min(len(y), i+h)
		s := 0.0
		for k := i; k < b; k++ {
			s += float64(y[k]) * float64(y[k])
		}
		if b > i && s/float64(b-i) < low {
			low = s / float64(b-i)
			best = i
		}
	}
	out := make([]float32, n)
	l := min(len(y), best+h) - min(len(y), best)
	for k := 0; l > 0 && k < n; k++ {
		out[k] = y[best+k%l]
	}
	return out
}

func ntSplice(y []float32, sr int, a, b, keep float64) []float32 {
	i := min(len(y), int(a*float64(sr)))
	j := max(i, min(int(b*float64(sr)), len(y)))
	x := int(0.01 * float64(sr))
	mid := ntRoom(y, sr, int(keep*float64(sr)))
	if len(mid) > 2*x && i+x <= len(y) && j >= x {
		step := 0.0
		if x > 1 {
			step = 1 / float64(x-1)
		}
		for k := 0; k < x; k++ {
			f := float64(k) * step
			if k+1 == x {
				f = 1
			}
			hd, tl := &mid[k], &mid[len(mid)-x+k]
			*hd = float32(float64(*hd)*f + float64(y[i+k])*(1-f))
			*tl = float32(float64(*tl)*(1-f) + float64(y[j-x+k])*f)
		}
	}
	out := slices.Clone(y[:i])
	out = append(out, mid...)
	return append(out, y[j:]...)
}

func ntQuietRuns(seg []float32, sr int) []ntSpan {
	h := sr / 100
	n := len(seg)
	if n < h || h == 0 {
		return nil
	}
	off, last := (h-1)/2, n-1
	var en []float64
	for i := 0; i < n; i += h {
		c := i + off
		hi := min(last, c)
		s := 0.0
		for t := max(0, c-h+1); t <= hi; t++ {
			s += float64(seg[t]*seg[t]) * (1 / float64(h))
		}
		en = append(en, 10*math.Log10(s+1e-10))
	}
	quiet := ntPercentile(en, 95) - 30
	var runs []ntSpan
	st := -1
	for i := 0; i <= len(en); i++ {
		q := i < len(en) && en[i] < quiet
		if q && st < 0 {
			st = i
		}
		if !q && st >= 0 {
			if float64(i-st)*0.01 > ntKeepS {
				runs = append(runs, ntSpan{float64(st) * 0.01, float64(i) * 0.01})
			}
			st = -1
		}
	}
	return runs
}

type ntSection [6]float64

func ntHighpass(sr int) [2]ntSection {
	wn := 80.0 / (float64(sr) / 2)
	warped := 4 * math.Tan(math.Pi*wn/2)
	prodP, prodB := complex(1, 0), complex(1, 0)
	var pz [4]complex128
	for k := 0; k < 4; k++ {
		p := -cmplx.Exp(complex(0, math.Pi*float64(2*k-3)/8))
		hp := complex(warped, 0) / p
		prodP *= -p
		prodB *= 4 - hp
		pz[k] = (4 + hp) / (4 - hp)
	}
	gain := real(1/prodP) * real(complex(math.Pow(4, 4), 0)/prodB)
	pole := [2]complex128{pz[0], pz[1]}
	if math.Abs(1-cmplx.Abs(pole[0])) < math.Abs(1-cmplx.Abs(pole[1])) {
		pole[0], pole[1] = pole[1], pole[0]
	}
	var sos [2]ntSection
	for s := 0; s < 2; s++ {
		g := 1.0
		if s == 0 {
			g = gain
		}
		sos[s] = ntSection{g, -2 * g, g, 1, -2 * real(pole[s]), real(pole[s])*real(pole[s]) + imag(pole[s])*imag(pole[s])}
	}
	return sos
}

func ntSOSFilt(sos [2]ntSection, x []float64, z [2][2]float64) {
	for i, v := range x {
		cur := v
		for s := 0; s < 2; s++ {
			c := sos[s]
			next := c[0]*cur + z[s][0]
			z[s][0] = c[1]*cur - c[4]*next + z[s][1]
			z[s][1] = c[2]*cur - c[5]*next
			cur = next
		}
		x[i] = cur
	}
}

func ntLevel(y []float32, sr int) ([]float32, error) {
	const pad = 15
	if len(y) <= pad {
		return nil, &ntRefusal{"the recording is silent"}
	}
	sos := ntHighpass(sr)
	var zi [2][2]float64
	scale := 1.0
	for s := 0; s < 2; s++ {
		c := sos[s]
		b0, b1, b2, a1, a2 := c[0]/c[3], c[1]/c[3], c[2]/c[3], c[4]/c[3], c[5]/c[3]
		B0, B1 := b1-a1*b0, b2-a2*b0
		z0 := (B0 + B1) / (1 + a1 + a2)
		zi[s] = [2]float64{scale * z0, scale * (B1 - a2*z0)}
		scale *= (c[0] + c[1] + c[2]) / (c[3] + c[4] + c[5])
	}
	n := len(y)
	ext := make([]float64, 0, n+2*pad)
	for k := pad; k >= 1; k-- {
		ext = append(ext, 2*float64(y[0])-float64(y[k]))
	}
	for _, v := range y {
		ext = append(ext, float64(v))
	}
	for k := 2; k <= pad+1; k++ {
		ext = append(ext, 2*float64(y[n-1])-float64(y[n-k]))
	}
	times := func(v float64) [2][2]float64 {
		z := zi
		for s := range z {
			z[s] = [2]float64{z[s][0] * v, z[s][1] * v}
		}
		return z
	}
	ntSOSFilt(sos, ext, times(ext[0]))
	slices.Reverse(ext)
	ntSOSFilt(sos, ext, times(ext[0]))
	slices.Reverse(ext)
	sum, peak := 0.0, 0.0
	for i := pad; i < pad+n; i++ {
		sum += ext[i] * ext[i]
	}
	g := math.Pow(10, -25.0/20) / math.Max(math.Sqrt(sum/float64(n)), 1e-9)
	for i := pad; i < pad+n; i++ {
		peak = math.Max(peak, math.Abs(ext[i]*g))
	}
	top := 1.0
	if peak > 0.97 {
		top = 0.97 / peak
	}
	out := make([]float32, n)
	for i := range out {
		if top < 1 {
			out[i] = float32(ext[pad+i] * g * top)
		} else {
			out[i] = float32(ext[pad+i] * g)
		}
	}
	return out, nil
}

// unitIDs is each unit's 1 + piece ids.
func (m *NeuTTSMini) unitIDs(units []string) [][]int32 {
	out := make([][]int32, len(units))
	for i, u := range units {
		for _, p := range m.pieces(u) {
			out[i] = append(out[i], 1+p)
		}
	}
	return out
}

var ntAttnHeads = [][2]int{{3, 4}, {5, 2}}

const (
	ntAttnStart = 0.122
	ntAttnEnd   = 0.099
	ntAttnMin   = 0.02
)

// textAttention is the averaged attention of the frames to the text, from
// the given (schedule app, head) pairs: (frames, len(text)).
func (m *NeuTTSMini) textAttention(prefix, text []int32, x []float32, n int, heads [][2]int) ([]float32, error) {
	H, X := m.HP.Heads, m.HP.XDim
	P := len(prefix) + len(text)
	N := P + 1 + n
	T := len(text)
	if n < 1 || T < 1 {
		return nil, fmt.Errorf("neutts: text attention needs frames and text")
	}
	probs := map[int][]float32{}
	for _, lh := range heads {
		if lh[0] >= len(m.schedule) || lh[1] >= H {
			return nil, fmt.Errorf("neutts: no attention head %d of app %d", lh[1], lh[0])
		}
		probs[lh[0]] = nil
	}
	var els []ntElem
	for _, id := range prefix {
		els = append(els, ntElem{id: id})
	}
	for _, id := range text {
		els = append(els, ntElem{id: id})
	}
	els = append(els, ntElem{id: ntBOSIn})
	for f := 0; f < n; f++ {
		els = append(els, ntElem{id: ntFrameIn, x: x[f*X : f*X+X]})
	}
	m.forward(nil, m.embed(els), N, probs)
	out := make([]float32, n*T)
	for _, lh := range heads {
		pr := probs[lh[0]]
		for f := 0; f < n; f++ {
			row := pr[(lh[1]*N+P+1+f)*N:]
			for t := 0; t < T; t++ {
				out[f*T+t] += row[len(prefix)+t]
			}
		}
	}
	for i := range out {
		out[i] /= float32(len(heads))
	}
	return out, nil
}

func ntWordProbs(A []float32, frames int, word []int, nWords int) []float64 {
	T := len(word)
	P := make([]float64, frames*nWords)
	for f := 0; f < frames; f++ {
		p := P[f*nWords : f*nWords+nWords]
		for t := 0; t < T; t++ {
			p[word[t]] += float64(A[f*T+t])
		}
		sum := 0.0
		for _, v := range p {
			sum += v
		}
		for w := range p {
			p[w] /= math.Max(sum, 1e-9)
		}
	}
	return P
}

func ntWordPath(P []float64, frames, n int) (first, last []int) {
	S := n + 2
	ls, ninf := math.Log(0.02), math.Inf(-1)
	first, last = make([]int, n), make([]int, n)
	for i := range first {
		first[i], last[i] = -1, -1
	}
	if frames < 1 || n < 1 {
		return
	}
	D := make([]float64, S)
	for i := range D {
		D[i] = ninf
	}
	fromPrev := make([]bool, frames*S)
	D[0] = ls
	D[1] = math.Log(P[0] + 1e-6)
	for t := 1; t < frames; t++ {
		prev := slices.Clone(D)
		for s := 0; s < S; s++ {
			stay, move := prev[s], ninf
			if s > 0 {
				move = prev[s-1]
			}
			fromPrev[t*S+s] = move > stay
			emit := ls
			if s != 0 && s != n+1 {
				emit = math.Log(P[t*n+s-1] + 1e-6)
			}
			D[s] = math.Max(stay, move) + emit
		}
	}
	s := n
	if D[n+1] >= D[n] {
		s = n + 1
	}
	for t := frames - 1; t >= 0; t-- {
		if s >= 1 && s <= n {
			first[s-1] = t
			if last[s-1] < 0 {
				last[s-1] = t
			}
		}
		if fromPrev[t*S+s] {
			s--
		}
	}
	return
}

func (m *NeuTTSMini) attentionSpans(iso string, words []string, x []float32, frames int, duration float64, within *ntSpan, match *float64) ([]ntSpan, error) {
	li := m.LangIndex(iso)
	if li < 0 {
		return nil, fmt.Errorf("neutts: language %s isn't one of the model's", iso)
	}
	if len(words) == 0 || frames < 1 {
		return nil, fmt.Errorf("neutts: no words or no frames to time")
	}
	var text []int32
	var word []int
	for w, ids := range m.unitIDs(words) {
		for _, id := range ids {
			text = append(text, id)
			word = append(word, w)
		}
	}
	A, err := m.textAttention([]int32{int32(m.HP.Lang0 + li)}, text, x, frames, ntAttnHeads)
	if err != nil {
		return nil, err
	}
	nw := len(words)
	P := ntWordProbs(A, frames, word, nw)
	first, last := ntWordPath(P, frames, nw)
	if match != nil {
		byFrame, byWord, timed := 0.0, 0.0, 0
		for w := 0; w < nw; w++ {
			if first[w] < 0 {
				continue
			}
			s := 0.0
			for f := first[w]; f <= last[w]; f++ {
				s += P[f*nw+w]
			}
			byFrame += s
			byWord += s / float64(last[w]-first[w]+1)
			timed += last[w] - first[w] + 1
		}
		*match = math.Min(byFrame/float64(max(timed, 1)), byWord/float64(nw))
	}
	var out []ntSpan
	end := 0.0
	for w := 0; w < nw; w++ {
		if first[w] < 0 {
			out = append(out, ntSpan{math.NaN(), math.NaN()})
			continue
		}
		a := math.Min(float64(first[w])*ntF+ntAttnStart, duration-0.04)
		b := math.Min(float64(last[w]+1)*ntF+ntAttnEnd, duration)
		if within != nil {
			a = math.Min(math.Max(a, within.a), within.b-ntAttnMin)
			b = math.Max(math.Min(b, within.b), within.a+ntAttnMin)
		}
		a = math.Max(a, end)
		end = math.Max(b, a+ntAttnMin)
		out = append(out, ntSpan{a, end})
	}
	return out, nil
}

type ntTimingErr struct{ msg string }

func (e *ntTimingErr) Error() string { return e.msg }

func ntTimingStream(spans []ntSpan, frames int) ([]int32, error) {
	T := frames * ntSteps
	grid := func(t float64) int { return min(T, max(0, int(math.Floor(t/ntRes+0.5+1e-9)))) }
	g := make([][2]int, len(spans))
	for k, s := range spans {
		g[k] = [2]int{grid(s.a), grid(s.b)}
	}
	for k := range g {
		a, b := g[k][0], g[k][1]
		if b > a {
			continue
		}
		next, prev := T, 0
		if k+1 < len(g) {
			next = g[k+1][0]
		}
		if k > 0 {
			prev = g[k-1][1]
		}
		switch {
		case a+1 <= next:
			g[k][1] = a + 1
		case a-1 >= prev:
			g[k][1] = a
			g[k][0] = a - 1
		case k+1 < len(g) && g[k+1][1]-g[k+1][0] >= 2:
			g[k][1] = a + 1
			g[k+1][0] = a + 1
		case k > 0 && g[k-1][1]-g[k-1][0] >= 2:
			g[k][1] = a
			g[k][0] = a - 1
			g[k-1][1] = a - 1
		default:
			return nil, &ntTimingErr{ntTooMany}
		}
	}
	var out []int32
	f := 0
	event := func(t, first int) {
		for ; f < t/ntSteps; f++ {
			out = append(out, -1)
		}
		out = append(out, int32(first+t%ntSteps))
	}
	for k := range g {
		next := T
		if k+1 < len(g) {
			next = g[k+1][0]
		}
		gap, d := next-g[k][1], g[k][1]-g[k][0]
		if gap < 0 {
			return nil, &ntTimingErr{"the words' times overlap"}
		}
		if d > ntDurMax {
			return nil, &ntTimingErr{"a word seems to last over 2 seconds: check that the transcript has every word, and cut long pauses, and noises before or after the speech"}
		}
		if gap > ntDurMax {
			return nil, &ntTimingErr{"the recording has a pause of over 2 seconds"}
		}
		event(g[k][0], ntStart0)
		out = append(out, int32(ntDur0+d))
		event(g[k][1], ntEnd0)
		if gap > 0 {
			out = append(out, int32(ntDur0+gap))
		}
	}
	for ; f < frames; f++ {
		out = append(out, -1)
	}
	return out, nil
}

type ntTimer struct {
	m      *NeuTTSMini
	enc    *NeuTTSMiniEncoder
	iso    string
	within bool
}

func (tm *ntTimer) time(y []float32, sr int, words []string, latents *[]float32, match *float64) ([]ntSpan, error) {
	esr := tm.enc.SR
	pcm := ntResample(y, sr, esr)
	if len(pcm) == 0 {
		return nil, &ntRefusal{"the recording is silent"}
	}
	dur := float64(len(pcm)) / float64(esr)
	var bound *ntSpan
	if tm.within {
		if s, e, ok := ntFindSpeech(ntToRMS(pcm), esr); ok {
			bound = &ntSpan{math.Max(0, s-0.08), math.Min(dur, e+0.1)}
		}
	}
	Y, frames, err := tm.enc.Encode(pcm)
	if err != nil {
		return nil, err
	}
	x := tm.m.XOfY(Y, frames)
	sp, err := tm.m.attentionSpans(tm.iso, words, x, frames, dur, bound, match)
	if err != nil {
		return nil, err
	}
	if latents != nil {
		*latents = Y
	}
	return sp, nil
}

func ntPlaced(sp []ntSpan) (first, last float64, ok bool) {
	first, last = math.Inf(1), math.Inf(-1)
	for _, s := range sp {
		if !math.IsNaN(s.a) {
			first = math.Min(first, s.a)
			last = math.Max(last, s.b)
		}
	}
	return first, last, first <= last
}

type ntMadeVoice struct {
	y        []float32
	frames   int
	stream   []int32
	warnings uint32
}

func ntPrepare(tm *ntTimer, words []string, x []float32, sr int, speech float64) (*ntMadeVoice, string, error) {
	v := &ntMadeVoice{}
	if tm.within {
		v.warnings = NeuTTSVoiceTiming
	}
	y := slices.Clone(x)
	for pass := 0; pass < 2; pass++ {
		sp, err := tm.time(y, sr, words, nil, nil)
		if err != nil {
			return nil, "", err
		}
		first, last, ok := ntPlaced(sp)
		if !ok {
			return nil, "", &ntRefusal{ntTooMany}
		}
		var loud, anyS []ntSpan
		for _, r := range ntLooseSound(ntResample(y, sr, ntSR16), sp) {
			anyS = append(anyS, ntSpan{r.t0, r.t1})
			if r.rel >= ntLoudDB && 1000*(r.t1-r.t0) >= ntLoudMS {
				loud = append(loud, ntSpan{r.t0, r.t1})
			}
		}
		dur := float64(len(y)) / float64(sr)
		from, to, ok := ntTrimFrames(first, last, int(math.Ceil(dur/ntF)), dur, loud, anyS)
		if !ok {
			from, to = int(math.Floor(first/ntF)), int(math.Ceil(last/ntF))
			v.warnings |= NeuTTSVoiceEdgeNoise
		}
		b := min(len(y), int(float64(to)*ntF*float64(sr)))
		a := min(b, int(float64(from)*ntF*float64(sr)))
		y = slices.Clone(y[a:b])
	}
	var sp []ntSpan
	var err error
	for round := 0; round < 3; round++ {
		if sp, err = tm.time(y, sr, words, nil, nil); err != nil {
			return nil, "", err
		}
		done := true
		for k := len(sp) - 1; k >= 0; k-- {
			a, b := sp[k].a, sp[k].b
			if math.IsNaN(a) {
				continue
			}
			if k+1 < len(sp) && !math.IsNaN(sp[k+1].a) && sp[k+1].a-b > ntLongS {
				y = ntSplice(y, sr, b+0.1, sp[k+1].a-0.1, ntKeepS)
				done = false
			} else if b-a > ntLongS {
				i := min(len(y), int(a*float64(sr)))
				j := max(i, min(len(y), int(b*float64(sr))))
				runs := ntQuietRuns(y[i:j], sr)
				for r := len(runs) - 1; r >= 0; r-- {
					y = ntSplice(y, sr, a+runs[r].a, a+runs[r].b, ntKeepS)
				}
				if len(runs) > 0 {
					done = false
				}
			}
		}
		if done {
			break
		}
	}
	if first, last, ok := ntPlaced(sp); ok && last-first < ntShortWords {
		pre := math.Max(0, ntPreS-first)
		post := math.Max(0, ntTailS-(float64(len(y))/float64(sr)-last))
		padded := ntRoom(y, sr, int(pre*float64(sr)))
		after := ntRoom(y, sr, int(post*float64(sr)))
		padded = append(padded, y...)
		y = append(padded, after...)
	}
	if y, err = ntLevel(y, sr); err != nil {
		return nil, "", err
	}
	esr := tm.enc.SR
	y24 := ntResample(y, sr, esr)
	s, e, ok := ntFindSpeech(y24, esr)
	if !ok {
		return nil, "", &ntRefusal{"the recording is silent"}
	}
	if e-s > ntMaxS {
		return nil, "", &ntRefusal{fmt.Sprintf("the recording has %.1f s of speech: use at most 20, best 5 to 8", e-s)}
	}
	from, to := math.Max(0, s-0.1), math.Min(float64(len(y24))/float64(esr), e+0.45)
	cut := y24[int(from*float64(esr)):int(to*float64(esr))]
	match := 1.0
	if sp, err = tm.time(cut, esr, words, &v.y, &match); err != nil {
		return nil, "", err
	}
	if match < ntMatchMin {
		v.warnings |= NeuTTSVoiceTranscript
	}
	v.frames = len(v.y) / 512
	for k := range sp {
		if math.IsNaN(sp[k].a) {
			return nil, "", &ntRefusal{ntTooMany}
		}
		if sp[k].b-sp[k].a > ntWordCapS {
			sp[k].b = sp[k].a + ntWordCapS
			v.warnings |= NeuTTSVoiceTiming
		}
	}
	for k := 1; k < len(sp); k++ {
		if sp[k].a-sp[k-1].b < ntGapCloseS {
			mid := (sp[k-1].b + sp[k].a) / 2
			sp[k-1].b, sp[k].a = mid, mid
		}
	}
	_, last, _ := ntPlaced(sp)
	if keep := int(math.Ceil((last + ntTailS) / ntF)); keep < v.frames && float64(v.frames)*ntF-last > ntLongS {
		v.frames = keep
		v.y = v.y[:keep*512]
	}
	st, err := ntTimingStream(sp, v.frames)
	if err != nil {
		return nil, err.Error(), nil
	}
	v.stream = st
	if speech < ntWarnShortS {
		v.warnings |= NeuTTSVoiceShort
	}
	if speech > ntWarnLongS {
		v.warnings |= NeuTTSVoiceLong
	}
	return v, "", nil
}

const (
	ntFFTN   = 256
	ntFFTHop = 160
)

func ntSpectra(x []float32) [][ntFFTN/2 + 1]float64 {
	var win [ntFFTN]float64
	var tw [ntFFTN / 2]complex128
	norm := 0.0
	for i := range win {
		win[i] = 0.5 - 0.5*math.Cos(2*math.Pi*float64(i)/ntFFTN)
		norm += win[i] * win[i] * ntFFTN
	}
	for i := range tw {
		tw[i] = cmplx.Rect(1, -2*math.Pi*float64(i)/ntFFTN)
	}
	nf := 0
	if len(x) >= ntFFTN {
		nf = (len(x)-ntFFTN)/ntFFTHop + 1
	}
	out := make([][ntFFTN/2 + 1]float64, nf)
	var a [ntFFTN]complex128
	for f := range out {
		r := 0
		for i := 0; i < ntFFTN; i++ {
			a[r] = complex(win[i]*float64(x[f*ntFFTHop+i]), 0)
			bit := ntFFTN >> 1
			for ; r&bit != 0; bit >>= 1 {
				r ^= bit
			}
			r |= bit
		}
		for l := 2; l <= ntFFTN; l *= 2 {
			for i := 0; i < ntFFTN; i += l {
				for k := 0; k < l/2; k++ {
					u, v := a[i+k], a[i+k+l/2]*tw[k*(ntFFTN/l)]
					a[i+k] = u + v
					a[i+k+l/2] = u - v
				}
			}
		}
		for k := 0; k <= ntFFTN/2; k++ {
			out[f][k] = (real(a[k])*real(a[k]) + imag(a[k])*imag(a[k])) / norm
		}
	}
	return out
}

func ntSoundFaults(x []float32, sr int) (uint32, error) {
	const steadyDB, noisyDB, noisyFlat, phoneDB = 3.0, 18.0, 0.1, -38.0
	const echoDB, echoRangeDB, deepEchoDB = 11.0, 25.0, 8.0
	const minFrames, drop = 100, 5
	P := ntSpectra(ntResample(x, sr, ntSR16))
	m := len(P)
	if m < minFrames {
		return 0, nil
	}
	dB := func(v float64) float64 { return 10 * math.Log10(v+1e-20) }
	band := func(f int, lo, hi float64) float64 {
		s := 0.0
		for k := int(lo / 62.5); k < int(hi/62.5); k++ {
			s += P[f][k]
		}
		return s
	}
	all, level := make([]float64, m), make([]float64, m)
	for f := range all {
		all[f] = band(f, 125, 7500)
	}
	for f := range level {
		level[f] = dB((all[max(f-1, 0)] + all[f] + all[min(f+1, m-1)]) / 3)
	}
	top := ntPercentile(level, 95)
	rng := top - ntPercentile(level, 10)
	if top < -90 {
		return 0, nil
	}
	if rng < steadyDB {
		return 0, &ntRefusal{"the recording has no speech, only a steady sound"}
	}
	var faults uint32
	var flat []float64
	low, high := 0.0, 0.0
	for f := 0; f < m; f++ {
		low += band(f, 3000, 3812.5) / 13
		high += band(f, 4625, 7000) / 38
		if level[f] <= top-25 {
			continue
		}
		logs, sum := 0.0, 0.0
		for k := 2; k < 120; k++ {
			logs += math.Log(P[f][k] + 1e-20)
			sum += P[f][k] + 1e-20
		}
		flat = append(flat, math.Exp(logs/118)/(sum/118))
	}
	hiss := len(flat) > 0 && ntPercentile(flat, 50) > noisyFlat
	if rng < noisyDB && hiss {
		faults |= NeuTTSVoiceNoisy
	}
	if dB(high)-dB(low) < phoneDB {
		faults |= NeuTTSVoicePhone
	}
	dropSum := 0.0
	for lo := 250.0; lo < 4000; lo *= 2 {
		l := make([]float64, m)
		var falls []float64
		for f := range l {
			l[f] = dB(band(f, lo, 2*lo))
		}
		loud := ntPercentile(l, 95) - 15
		for f := 0; f+drop < m; f++ {
			if l[f] > loud {
				falls = append(falls, l[f]-l[f+drop])
			}
		}
		if len(falls) == 0 {
			return faults, nil
		}
		dropSum += ntPercentile(falls, 97) / 4
	}
	lim := deepEchoDB
	if rng > echoRangeDB {
		lim = echoDB
	}
	if !hiss && dropSum < lim {
		faults |= NeuTTSVoiceEcho
	}
	return faults, nil
}

// MakeVoice is the release's voice making: samples (mono, -1..1) at
// sampleRate saying transcript (normalised) in language iso, to a voice and
// its warnings (NeuTTSVoice* bits).
func (e *NeuTTSMiniTTS) MakeVoice(enc *NeuTTSMiniEncoder, samples []float32, sampleRate int, transcript, iso string) (*NeuTTSMiniVoice, uint32, error) {
	m := e.Model
	if len(samples) == 0 {
		return nil, 0, fmt.Errorf("neutts: no audio")
	}
	if sampleRate < 8000 || sampleRate > 192000 {
		return nil, 0, fmt.Errorf("neutts: a sample rate of %d Hz isn't supported (8000 to 192000)", sampleRate)
	}
	if m.LangIndex(iso) < 0 {
		return nil, 0, fmt.Errorf("neutts: language %q isn't one of the model's", iso)
	}
	var words []string
	for _, u := range ntWhitespaceUnits(ntQuoteMap(transcript)) {
		if !ntIsNonspeech(u) {
			words = append(words, u)
		}
	}
	if len(words) == 0 {
		return nil, 0, fmt.Errorf("neutts: the transcript has no words")
	}
	if len(samples) > sampleRate*60 {
		return nil, 0, fmt.Errorf("neutts: the recording is over a minute long: 5 to 8 seconds are enough")
	}
	for _, v := range samples {
		f := float64(v)
		if math.IsNaN(f) || math.IsInf(f, 0) {
			return nil, 0, fmt.Errorf("neutts: the recording has samples that aren't numbers")
		}
		if math.Abs(f) > 10 {
			return nil, 0, fmt.Errorf("neutts: the recording's samples should be between -1 and 1")
		}
	}
	n := len(samples)
	frames := math.Ceil((float64(n)/float64(sampleRate)+ntPreS+ntTailS)/ntF) + 1
	if float64(len(words)) > frames {
		return nil, 0, &ntRefusal{ntTooMany}
	}
	pieces := 0
	for _, w := range m.unitIDs(words) {
		pieces += len(w)
	}
	if float64(pieces) > ntMaxPieces*frames {
		return nil, 0, &ntRefusal{"the transcript is too long for the recording's length"}
	}
	speech := 0.0
	if s, e, ok := ntFindSpeech(ntToRMS(samples), sampleRate); ok {
		speech = e - s
	}
	faults, err := ntSoundFaults(samples, sampleRate)
	if err != nil {
		return nil, 0, err
	}
	v, limit, err := ntPrepare(&ntTimer{m, enc, iso, false}, words, samples, sampleRate, speech)
	if err != nil {
		return nil, 0, err
	}
	if limit != "" {
		if v, limit, err = ntPrepare(&ntTimer{m, enc, iso, true}, words, samples, sampleRate, speech); err != nil {
			return nil, 0, err
		}
		if limit != "" {
			return nil, 0, &ntRefusal{limit}
		}
	}
	return &NeuTTSMiniVoice{Frames: v.frames, Y: v.y, Stream: v.stream}, v.warnings | faults, nil
}
