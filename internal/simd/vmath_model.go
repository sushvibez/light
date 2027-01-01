package simd

import (
	"math"
	"unsafe"
)

// Lane-by-lane Go forms of the vector transcendentals' kernels
// (vmath_amd64.s, vmath_arm64.s): the same float32 operations in the same
// order, each fused multiply-add through fma32 and every other product or
// sum rounded on its own (the float32() conversions keep the compiler from
// fusing them). The AVX2 and NEON kernels both follow these, so arm64 gives
// amd64's bits; the tests hold each kernel to them (NaN payloads aside),
// and where the NEON assembly is not built they stand in for it.

// fma32 is x·y + z rounded once to float32. The float64 product is exact;
// the float64 sum is made round-to-odd from its exact error (TwoSum), so
// the final rounding to float32 is correct.
func fma32(x, y, z float32) float32 {
	p := float64(float64(x) * float64(y))
	c := float64(z)
	s := float64(p + c)
	if math.IsInf(s, 0) || math.IsNaN(s) {
		return float32(s)
	}
	bb := float64(s - p)
	e := float64(float64(p-float64(s-bb)) + float64(c-bb))
	if e != 0 {
		b := math.Float64bits(s)
		if b&1 == 0 {
			if (e > 0) == (s > 0) {
				b++
			} else {
				b--
			}
			s = math.Float64frombits(b)
		}
	}
	return float32(s)
}

// vc is lane 0 of vconst[i].
func vc(i int) float32 { return vconst[i][0] }

// minPS and maxPS are x86's MINPS / MAXPS with the constant first: a when
// it is the smaller (larger), else x (so a NaN x comes through).
func minPS(a, x float32) float32 {
	if a < x {
		return a
	}
	return x
}

func maxPS(a, x float32) float32 {
	if a > x {
		return a
	}
	return x
}

func negSign(x float32) bool { return math.Float32bits(x)>>31 != 0 }

// expPolyM is EXPPOLY: e^r · 2ⁿ, n integral.
func expPolyM(r, n float32) float32 {
	p := vc(4)
	for i := 5; i <= 9; i++ {
		p = fma32(p, r, vc(i))
	}
	p = fma32(p, float32(r*r), r)
	p = float32(p + vc(0))
	ni := int32(n)
	if n != n {
		ni = 0
	}
	h := ni >> 1
	s1 := math.Float32frombits(uint32(h+127) << 23)
	s2 := math.Float32frombits(uint32(ni-h+127) << 23)
	return float32(float32(p*s1) * s2)
}

func roundEven(x float32) float32 { return float32(math.RoundToEven(float64(x))) }

// expM is EXPY0.
func expM(x float32) float32 {
	x = maxPS(vc(12), minPS(vc(11), x))
	n := roundEven(float32(x * vc(1)))
	r := fma32(-n, vc(2), x)
	r = fma32(-n, vc(3), r)
	return expPolyM(r, n)
}

// exp2M is EXP2Y0: e^{a + b}.
func exp2M(a, b float32) float32 {
	n := roundEven(float32(float32(a+b) * vc(1)))
	a = fma32(-n, vc(2), a)
	a = float32(a + b)
	a = fma32(-n, vc(3), a)
	return expPolyM(a, n)
}

// sigmoidM is SIGNUM; siluM multiplies the numerator by x first.
func sigmoidM(x float32) float32 {
	e := expM(-float32(math.Abs(float64(x))))
	d := float32(e + 1)
	num := float32(1)
	if negSign(x) {
		num = e
	}
	return num / d
}

func siluM(x float32) float32 {
	e := expM(-float32(math.Abs(float64(x))))
	d := float32(e + 1)
	num := float32(1)
	if negSign(x) {
		num = e
	}
	return float32(num*x) / d
}

func geluTanhM(x float32) float32 {
	t := fma32(vc(35), float32(x*x), vc(36))
	e := expM(float32(t * x))
	return x / float32(e+1)
}

// erfSmallM is ERFSMALL: z · P(s).
func erfSmallM(s, z float32) float32 {
	o := vc(22)
	for i := 21; i >= 16; i-- {
		o = fma32(o, s, vc(i))
	}
	return float32(o * z)
}

// fPolyM is FPOLY: F(w), v = w − FW0.
func fPolyM(v float32) float32 {
	o := vc(41)
	for i := 32; i >= 24; i-- {
		o = fma32(o, v, vc(i))
	}
	return o
}

func erfM(x float32) float32 {
	small := erfSmallM(float32(x*x), x)
	z := minPS(vc(14), float32(math.Abs(float64(x))))
	hi := float32(z * z)
	lo := fma32(z, z, -hi)
	w := 1 / fma32(vc(13), z, 1)
	f := float32(fPolyM(float32(w-vc(23))) - lo)
	e := float32(exp2M(-hi, f) * w)
	e = float32(1 - e)
	e = math.Float32frombits(math.Float32bits(e) | math.Float32bits(x)&(1<<31))
	if z < 1 {
		return small
	}
	return e
}

func geluErfM(x float32) float32 {
	t := float32(x * vc(15))
	small := fma32(vc(13), erfSmallM(float32(t*t), t), vc(13))
	useSmall := t < 1 && t > vc(38)
	xc := maxPS(-vc(37), minPS(vc(37), x))
	hi := float32(xc * xc)
	lo := fma32(xc, xc, -hi)
	z := float32(float32(math.Abs(float64(xc))) * vc(15))
	w := 1 / fma32(vc(13), z, 1)
	f := fma32(-lo, vc(13), fPolyM(float32(w-vc(23))))
	e := float32(exp2M(float32(hi*vc(38)), f) * w)
	c2 := float32(e * vc(13))
	y := float32(1 - c2)
	if negSign(x) {
		y = c2
	}
	if useSmall {
		y = small
	}
	return float32(y * x)
}

// laneModel runs a lane function over n values (the kernels' contract).
func laneModel(f func(float32) float32, dst, src *float32, n int) {
	d, s := unsafe.Slice(dst, n), unsafe.Slice(src, n)
	for i, v := range s {
		d[i] = f(v)
	}
}

// expSumM is expSum's kernel: e^{src[i] − sub} and the 8 float32 lane sums
// a[l] (element i into lane i % 8), reduced as
// ((a0 + a4) + (a1 + a5)) + ((a2 + a6) + (a3 + a7)); n a multiple of 8.
func expSumM(dst, src *float32, n int, sub float32) float32 {
	d, s := unsafe.Slice(dst, n), unsafe.Slice(src, n)
	var a [8]float32
	for i, v := range s {
		e := expM(float32(v - sub))
		d[i] = e
		a[i%8] = float32(a[i%8] + e)
	}
	return float32(float32(float32(a[0]+a[4])+float32(a[1]+a[5])) + float32(float32(a[2]+a[6])+float32(a[3]+a[7])))
}
