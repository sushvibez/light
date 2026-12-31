package audio

import (
	"fmt"
	"math"
)

// Segment is pydub's AudioSegment (0.25.1) on integer PCM: interleaved
// samples on the scale of Width bytes (16-bit: -32768..32767). Its
// methods follow pydub's arithmetic exactly, including lengths in whole
// milliseconds and audioop's integer RMS, so silence detection on it cuts
// where pydub cuts.
type Segment struct {
	Samples  []int32
	Channels int
	Rate     int
	Width    int // bytes per sample: 1, 2 or 4
}

// SegmentFromFloat is the 16-bit segment of mono samples in [-1, 1] as
// DecodeWAV reads a 16-bit file (s/32768), so a 16-bit WAV comes back
// exactly; other inputs are rounded to 16 bits.
func SegmentFromFloat(x []float32, rate int) Segment {
	s := make([]int32, len(x))
	for i, v := range x {
		s[i] = int32(min(32767, max(-32768, math.RoundToEven(float64(v)*32768))))
	}
	return Segment{Samples: s, Channels: 1, Rate: rate, Width: 2}
}

// Float is the segment's samples over 2^(8·Width−1), as torchaudio.load
// reads the exported WAV.
func (s Segment) Float() []float32 {
	scale := float32(math.Ldexp(1, 8*s.Width-1))
	out := make([]float32, len(s.Samples))
	for i, v := range s.Samples {
		out[i] = float32(v) / scale
	}
	return out
}

// Frames is the number of frames.
func (s Segment) Frames() int { return len(s.Samples) / s.Channels }

// Len is len(segment): the length in milliseconds, rounded half to even.
func (s Segment) Len() int {
	return int(math.RoundToEven(1000 * (float64(s.Frames()) / float64(s.Rate))))
}

// DurationSeconds is segment.duration_seconds.
func (s Segment) DurationSeconds() float64 {
	if s.Rate == 0 {
		return 0
	}
	return float64(s.Frames()) / float64(s.Rate)
}

func (s Segment) spawn(samples []int32) Segment {
	return Segment{Samples: samples, Channels: s.Channels, Rate: s.Rate, Width: s.Width}
}

// position is _parse_position: milliseconds to a frame index.
func (s Segment) position(ms int) int {
	if ms < 0 {
		ms = s.Len() + ms
	}
	return int(float64(ms) * (float64(s.Rate) / 1000.0))
}

// pySlice is Python's x[a:b] bounds on a sequence of n items.
func pySlice(n, a, b int) (int, int) {
	clamp := func(i int) int {
		if i < 0 {
			i += n
			if i < 0 {
				i = 0
			}
		}
		return min(i, n)
	}
	a, b = clamp(a), clamp(b)
	return a, max(a, b)
}

// Slice is segment[start:end] in milliseconds: frames from
// int(ms·rate/1000), and the end filled with silent frames when the
// millisecond length runs past the data (as pydub does, up to 2 ms).
func (s Segment) Slice(start, end int) Segment {
	l := s.Len()
	start, end = min(start, l), min(end, l)
	return s.slice(start, end)
}

// At is segment[ms]: the millisecond at ms.
func (s Segment) At(ms int) Segment { return s.slice(ms, ms+1) }

// bounds is __getitem__'s sample range [a, b) for start..end ms and the
// number of silent samples it appends.
func (s Segment) bounds(start, end int) (a, b, pad int) {
	ch := s.Channels
	sf, ef := s.position(start), s.position(end)
	a, b = pySlice(len(s.Samples), sf*ch, ef*ch)
	if missing := (ef - sf) - (b-a)/ch; missing > 0 {
		if float64(missing) > 2*(float64(s.Rate)/1000.0) {
			panic(fmt.Sprintf("audio: pydub would refuse to fill %d missing frames", missing))
		}
		if b > a {
			pad = missing * ch
		}
	}
	return a, b, pad
}

func (s Segment) slice(start, end int) Segment {
	a, b, pad := s.bounds(start, end)
	data := make([]int32, b-a+pad)
	copy(data, s.Samples[a:b])
	return s.spawn(data)
}

// RMS is audioop.rms: the root mean square of all samples, truncated to
// an integer.
func (s Segment) RMS() int {
	var sum float64
	for _, v := range s.Samples {
		f := float64(v)
		sum += float64(f * f) // float64(): no FMA on arm64, as audioop sums
	}
	return rmsOf(sum, len(s.Samples))
}

func rmsOf(sum float64, n int) int {
	if n == 0 {
		return 0
	}
	return int(uint32(math.Sqrt(sum / float64(n))))
}

// windowRMS returns s.Slice(start, end).RMS() without copying: for widths
// up to 2 bytes the squares' sums are exact integers in float64 whatever
// the order, so prefix sums give audioop's value.
func (s Segment) windowRMS() func(start, end int) int {
	if s.Width > 2 {
		return func(start, end int) int { return s.Slice(start, end).RMS() }
	}
	pre := make([]int64, len(s.Samples)+1)
	for i, v := range s.Samples {
		pre[i+1] = pre[i] + int64(v)*int64(v)
	}
	l := s.Len()
	return func(start, end int) int {
		a, b, pad := s.bounds(min(start, l), min(end, l))
		return rmsOf(float64(pre[b]-pre[a]), b-a+pad)
	}
}

// MaxPossibleAmplitude is 2^(8·Width)/2.
func (s Segment) MaxPossibleAmplitude() float64 { return math.Ldexp(1, 8*s.Width-1) }

// DBFS is segment.dBFS (−Inf for silence).
func (s Segment) DBFS() float64 {
	r := s.RMS()
	if r == 0 {
		return math.Inf(-1)
	}
	return ratioToDB(float64(r) / s.MaxPossibleAmplitude())
}

// ratioToDB is pydub's ratio_to_db: 20·math.log(ratio, 10), which Python
// computes as log(ratio)/log(10).
func ratioToDB(r float64) float64 {
	if r == 0 {
		return math.Inf(-1)
	}
	return 20 * (logCR(r) / math.Ln10)
}

// dbToFloat is pydub's db_to_float: 10 ** (db / 20).
func dbToFloat(db float64) float64 { return pow10(db / 20) }

// ApplyGain is segment.apply_gain(db): audioop.mul by 10^(db/20), each
// sample clipped to the width's range and floored.
func (s Segment) ApplyGain(db float64) Segment {
	f := dbToFloat(db)
	maxv := math.Ldexp(1, 8*s.Width-1) - 1
	minv := -maxv - 1
	out := make([]int32, len(s.Samples))
	for i, v := range s.Samples {
		x := float64(v) * f
		switch {
		case math.IsNaN(x): // C's (int)NaN is INT_MIN on x86; its low bytes are 0
			if s.Width == 4 {
				out[i] = math.MinInt32
			}
			continue
		case x > maxv:
			x = maxv
		case x < minv+1:
			x = minv
		}
		out[i] = int32(math.Floor(x))
	}
	return s.spawn(out)
}

// Silent is AudioSegment.silent(duration, rate): mono 16-bit zeros.
func Silent(durationMs, rate int) Segment {
	n := int(float64(rate) * (float64(durationMs) / 1000.0))
	return Segment{Samples: make([]int32, n), Channels: 1, Rate: rate, Width: 2}
}

// Append is a + b (append without crossfade): both converted to the
// larger channel count, rate and width (pydub's _sync: tostereo or
// duplicated mono channels, audioop.ratecv, audioop.lin2lin), then
// concatenated.
func Append(a, b Segment) (Segment, error) {
	ch, rate, w := max(a.Channels, b.Channels), max(a.Rate, b.Rate), max(a.Width, b.Width)
	var err error
	if a, err = a.sync(ch, rate, w); err != nil {
		return Segment{}, err
	}
	if b, err = b.sync(ch, rate, w); err != nil {
		return Segment{}, err
	}
	out := make([]int32, 0, len(a.Samples)+len(b.Samples))
	out = append(append(out, a.Samples...), b.Samples...)
	return a.spawn(out), nil
}

func (s Segment) sync(ch, rate, w int) (Segment, error) {
	if s.Channels != ch {
		if s.Channels != 1 {
			return Segment{}, fmt.Errorf("audio: pydub joins %d- and %d-channel audio by mixing down; not ported", s.Channels, ch)
		}
		out := make([]int32, len(s.Samples)*ch)
		for i, v := range s.Samples {
			for c := range ch {
				out[i*ch+c] = v
			}
		}
		s = Segment{Samples: out, Channels: ch, Rate: s.Rate, Width: s.Width}
	}
	if s.Rate != rate {
		if len(s.Samples) > 0 {
			s.Samples = ratecv(s.Samples, s.Width, s.Channels, s.Rate, rate)
		}
		s.Rate = rate
	}
	if s.Width != w {
		shift := 8 * (w - s.Width)
		out := make([]int32, len(s.Samples))
		for i, v := range s.Samples {
			out[i] = v << shift
		}
		s.Samples, s.Width = out, w
	}
	return s, nil
}

func gcd(a, b int) int {
	for b != 0 {
		a, b = b, a%b
	}
	return a
}

// ratecv is audioop.ratecv with no state and weights (1, 0): linear
// interpolation between input frames on the 32-bit scale, truncated, then
// shifted back to the width.
func ratecv(x []int32, width, ch, inRate, outRate int) []int32 {
	g := gcd(inRate, outRate)
	inRate, outRate = inRate/g, outRate/g
	shift := 32 - 8*width
	prev, cur := make([]int64, ch), make([]int64, ch)
	n := len(x) / ch
	var out []int32
	d := -outRate
	p := 0
	for {
		for d < 0 {
			if n == 0 {
				return out
			}
			for c := range ch {
				prev[c] = cur[c]
				cur[c] = int64(x[p]) << shift
				p++
			}
			n--
			d += outRate
		}
		for d >= 0 {
			for c := range ch {
				o := int64((float64(float64(prev[c])*float64(d)) + float64(float64(cur[c])*float64(outRate-d))) / float64(outRate))
				out = append(out, int32(int32(o)>>shift))
			}
			d -= inRate
		}
	}
}

// DetectSilence is pydub.silence.detect_silence: [start, end] ranges in
// ms of at least minSilenceLen ms whose RMS is at or under thresh dBFS,
// tried every seekStep ms (and at the last start).
func DetectSilence(s Segment, minSilenceLen int, thresh float64, seekStep int) [][2]int {
	segLen := s.Len()
	if segLen < minSilenceLen {
		return nil
	}
	t := dbToFloat(thresh) * s.MaxPossibleAmplitude()
	last := segLen - minSilenceLen
	var starts []int
	rms := s.windowRMS()
	try := func(i int) {
		if float64(rms(i, i+minSilenceLen)) <= t {
			starts = append(starts, i)
		}
	}
	for i := 0; i <= last; i += seekStep {
		try(i)
	}
	if last%seekStep != 0 {
		try(last)
	}
	if len(starts) == 0 {
		return nil
	}
	var ranges [][2]int
	prev := starts[0]
	cur := prev
	for _, i := range starts[1:] {
		continuous := i == prev+seekStep
		gap := i > prev+minSilenceLen
		if !continuous && gap {
			ranges = append(ranges, [2]int{cur, prev + minSilenceLen})
			cur = i
		}
		prev = i
	}
	return append(ranges, [2]int{cur, prev + minSilenceLen})
}

// DetectNonsilent is pydub.silence.detect_nonsilent: the ranges between
// DetectSilence's.
func DetectNonsilent(s Segment, minSilenceLen int, thresh float64, seekStep int) [][2]int {
	sil := DetectSilence(s, minSilenceLen, thresh, seekStep)
	l := s.Len()
	if len(sil) == 0 {
		return [][2]int{{0, l}}
	}
	if sil[0][0] == 0 && sil[0][1] == l {
		return nil
	}
	var out [][2]int
	prevEnd, end := 0, 0
	for _, r := range sil {
		out = append(out, [2]int{prevEnd, r[0]})
		prevEnd, end = r[1], r[1]
	}
	if end != l {
		out = append(out, [2]int{prevEnd, l})
	}
	if out[0] == [2]int{0, 0} {
		out = out[1:]
	}
	return out
}

// SplitOnSilence is pydub.silence.split_on_silence: the non-silent
// ranges widened by keepSilence ms each side (overlaps split at their
// midpoint), cut out of s.
func SplitOnSilence(s Segment, minSilenceLen int, thresh float64, keepSilence, seekStep int) []Segment {
	rs := DetectNonsilent(s, minSilenceLen, thresh, seekStep)
	for i := range rs {
		rs[i] = [2]int{rs[i][0] - keepSilence, rs[i][1] + keepSilence}
	}
	for i := 0; i+1 < len(rs); i++ {
		if rs[i+1][0] < rs[i][1] {
			m := floorDiv(rs[i][1]+rs[i+1][0], 2)
			rs[i][1], rs[i+1][0] = m, m
		}
	}
	l := s.Len()
	out := make([]Segment, len(rs))
	for i, r := range rs {
		out[i] = s.Slice(max(r[0], 0), min(r[1], l))
	}
	return out
}

func floorDiv(a, b int) int {
	q := a / b
	if (a%b != 0) && ((a < 0) != (b < 0)) {
		q--
	}
	return q
}

// DetectLeadingSilence is pydub.silence.detect_leading_silence: the ms
// where the first chunkSize-ms chunk at or over thresh dBFS starts.
func DetectLeadingSilence(s Segment, thresh float64, chunkSize int) int {
	trim := 0
	l := s.Len()
	for s.Slice(trim, trim+chunkSize).DBFS() < thresh && trim < l {
		trim += chunkSize
	}
	return min(trim, l)
}

// SoundfilePCM16 is soundfile.write's float32 to 16-bit PCM (libsndfile
// 1.2's clipping conversion): x·2^31 in float32, clipped, rounded to an
// int32 and shifted down 16 bits.
func SoundfilePCM16(x []float32) []int32 {
	out := make([]int32, len(x))
	for i, v := range x {
		s := v * float32(1<<31)
		out[i] = sfShort(float64(s))
	}
	return out
}

// SoundfilePCM16Double is SoundfilePCM16 for float64 samples (libsndfile's
// double path).
func SoundfilePCM16Double(x []float64) []int32 {
	out := make([]int32, len(x))
	for i, v := range x {
		s := v * float64(1<<31)
		out[i] = sfShort(s)
	}
	return out
}

func sfShort(s float64) int32 {
	switch {
	case s >= 2147483647:
		return 32767
	case s <= -2147483648:
		return -32768
	}
	return int32(math.RoundToEven(s)) >> 16
}

// Python's 10 ** x and math.log go to the C library, whose results are
// (all but always) the correctly rounded ones; Go's math.Pow and math.Log
// can be an ulp off, which moves a gain by a sample step. These work in
// double-double precision and round once. Products are wrapped in
// float64() so arm64 does not fuse them into FMAs (the Go spec allows it),
// which would change the error terms and so the last bit.

type dd struct{ hi, lo float64 }

func twoSum(a, b float64) dd {
	s := a + b
	bb := s - a
	return dd{s, (a - (s - bb)) + (b - bb)}
}

func ddAdd(a, b dd) dd {
	s := twoSum(a.hi, b.hi)
	s.lo += a.lo + b.lo
	return twoSum(s.hi, s.lo)
}

func ddMul(a, b dd) dd {
	p := float64(a.hi * b.hi)
	e := math.FMA(a.hi, b.hi, -p) + (float64(a.hi*b.lo) + float64(a.lo*b.hi))
	return twoSum(p, e)
}

var (
	ln2DD  = dd{0.6931471805599453, 2.319046813846299558e-17}
	ln10DD = dd{2.302585092994046, -2.170756223382249351e-16}
)

// expDD is e^x for a double-double x.
func expDD(x dd) dd {
	n := math.Round(x.hi / ln2DD.hi)
	r := ddAdd(x, ddMul(dd{-n, 0}, ln2DD))
	const k = 10
	r = dd{math.Ldexp(r.hi, -k), math.Ldexp(r.lo, -k)}
	// Taylor series of e^r − 1 on |r| < 2^-11.
	sum, term := dd{}, dd{1, 0}
	for i := 1; i <= 12; i++ {
		term = ddDiv(ddMul(term, r), float64(i))
		sum = ddAdd(sum, term)
	}
	// (1+s)^(2^k) − 1 by squaring: (1+s)² − 1 = 2s + s².
	for range k {
		sum = ddAdd(ddAdd(sum, sum), ddMul(sum, sum))
	}
	sum = ddAdd(sum, dd{1, 0})
	return dd{math.Ldexp(sum.hi, int(n)), math.Ldexp(sum.lo, int(n))}
}

// ddDiv is t/d in double-double: the quotient and one correction from
// the exact remainder.
func ddDiv(t dd, d float64) dd {
	q := t.hi / d
	p := float64(q * d)
	e := math.FMA(q, d, -p)
	return twoSum(q, ((t.hi-p)-e+t.lo)/d)
}

// pow10 is 10^y correctly rounded (but for the rarest ties).
func pow10(y float64) float64 {
	if math.IsInf(y, 0) || math.IsNaN(y) || math.Abs(y) > 300 {
		return math.Pow(10, y)
	}
	e := expDD(ddMul(dd{y, 0}, ln10DD))
	return e.hi + e.lo
}

// logCR is the natural log correctly rounded (but for the rarest ties).
func logCR(x float64) float64 {
	y := math.Log(x)
	if x <= 0 || math.IsInf(x, 0) || math.IsNaN(x) || x < 1e-300 || x > 1e300 {
		return y
	}
	e := expDD(dd{y, 0})
	s := twoSum(x, -e.hi)
	s.lo -= e.lo
	return y + (s.hi+s.lo)/x
}
