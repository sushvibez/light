package models

import (
	"encoding/json"
	"fmt"
	"github.com/sushvibez/light/internal/testfix"
	"math"
	"math/rand/v2"
	"os"
	"os/exec"
	"path/filepath"
	"slices"
	"testing"
	"unsafe"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/internal/registry"
	"github.com/sushvibez/light/internal/testtmp"
	"github.com/sushvibez/light/nn"
	"github.com/sushvibez/light/ops"
	"github.com/sushvibez/light/safetensors"
	"github.com/sushvibez/light/tensor"
)

// The fused CUDA path of MiniMax-H3 (minimax_h3_fused.go) is Go code around
// five kernels. These reference versions of them for the CPU (the formulas
// of kernels/cuda/src/h3.cu, gated.cu and flash_attn_bf16.cu) let the Go
// side - which path runs, the shared buffers, row slices, FP8, streaming -
// be tested without a GPU. They are registered in a child process only:
// other models would pick them up.
const h3CPUKernelsEnv = "LIGHT_TEST_H3_CPU_KERNELS"

// h3WithCPUKernels reports whether this process has the kernels; the parent
// runs the test again in one that does and returns false.
func h3WithCPUKernels(t *testing.T) bool {
	t.Helper()
	if os.Getenv(h3CPUKernelsEnv) != "" {
		registerH3CPUKernels()
		return true
	}
	cmd := exec.Command(os.Args[0], "-test.run=^"+t.Name()+"$", "-test.v", "-test.count=1")
	cmd.Env = append(os.Environ(), h3CPUKernelsEnv+"=1")
	out, err := cmd.CombinedOutput()
	t.Logf("%s", out)
	if err != nil {
		t.Fatal(err)
	}
	return false
}

// h3CPUF32 is n values of t's storage from its offset on, past a narrowed
// view's columns too (as the kernels' pointers see it).
func h3CPUF32(t *tensor.Tensor, n int) []float32 {
	b := t.Storage().CPUBytes()
	return unsafe.Slice((*float32)(unsafe.Pointer(&b[0])), len(b)/4)[t.Offset() : t.Offset()+n]
}

func h3CPUU16(t *tensor.Tensor) []uint16 {
	b := t.Storage().CPUBytes()
	return unsafe.Slice((*uint16)(unsafe.Pointer(&b[0])), len(b)/2)[t.Offset():]
}

func h3CPUI64(t *tensor.Tensor) []int64 {
	b := t.Storage().CPUBytes()
	return unsafe.Slice((*int64)(unsafe.Pointer(&b[0])), len(b)/8)[t.Offset():]
}

func registerH3CPUKernels() {
	cpu := device.KindCPU
	registry.Register(registry.Key{Op: "h3_res_rms", Dev: cpu, DType: dtype.F32}, func(ctx *registry.Context) error {
		in, x := ctx.Inputs, ctx.Output
		S, D := x.Dim(0), x.Dim(1)
		xv := h3CPUF32(x, S*D)
		for s := range S {
			r := xv[s*D : (s+1)*D]
			if in[0] != nil {
				y, g := h3CPUF32(in[0], S*D)[s*D:], h3CPUF32(in[1], 1)
				i := int(h3CPUI64(in[2])[s]) * ctx.Attrs["gstride"].(int)
				g = h3CPUF32(in[1], i+D)[i:]
				for d := range r {
					r[d] += y[d] * g[d]
				}
			}
			if in[7] == nil {
				continue
			}
			sum := float32(0)
			for _, v := range r {
				sum += v * v
			}
			inv := float32(1 / math.Sqrt(float64(sum/float32(D)+float32(ctx.Attrs["eps"].(float64)))))
			i := int(h3CPUI64(in[6])[s]) * ctx.Attrs["nstride"].(int)
			w, sc, sh := h3CPUF32(in[3], D), h3CPUF32(in[4], i+D)[i:], h3CPUF32(in[5], i+D)[i:]
			for d, v := range r {
				o := v*inv*w[d]*(sc[d]+1) + sh[d]
				if in[7].DType() == dtype.BF16 {
					h3CPUU16(in[7])[s*D+d] = uint16(dtype.BF16FromF32(o))
				} else {
					h3CPUF32(in[7], S*D)[s*D+d] = o
				}
			}
		}
		return nil
	})
	registry.Register(registry.Key{Op: "h3_qk", Dev: cpu, DType: dtype.BF16}, func(ctx *registry.Context) error {
		in, H, R := ctx.Inputs, ctx.Attrs["heads"].(int), ctx.Attrs["r"].(int)
		S := in[0].Dim(0)
		y, w, out := h3CPUF32(in[0], S*H*128), h3CPUF32(in[1], 128), h3CPUU16(ctx.Output)
		cos, sin := h3CPUF32(in[2], S*R), h3CPUF32(in[3], S*R)
		for i := range S * H {
			var z [128]float32
			sum := float32(0)
			for c := range z {
				z[c] = y[i*128+c]
				sum += z[c] * z[c]
			}
			inv := float32(1 / math.Sqrt(float64(sum/128+float32(ctx.Attrs["eps"].(float64)))))
			for c := range z {
				z[c] *= inv * w[c]
			}
			r := z
			for c := range R / 2 {
				cs, sn := cos[i/H*R+c], sin[i/H*R+c]
				r[c] = z[c]*cs - z[c+R/2]*sn
				cs, sn = cos[i/H*R+c+R/2], sin[i/H*R+c+R/2]
				r[c+R/2] = z[c+R/2]*cs + z[c]*sn
			}
			for c := range r {
				out[i*128+c] = uint16(dtype.BF16FromF32(r[c]))
			}
		}
		return nil
	})
	registry.Register(registry.Key{Op: "silu_mul_bf16", Dev: cpu, DType: dtype.F32}, func(ctx *registry.Context) error {
		n := ctx.Output.NumElements()
		g, u, out := h3CPUF32(ctx.Inputs[0], n), h3CPUF32(ctx.Inputs[1], n), h3CPUU16(ctx.Output)
		for i := range n {
			out[i] = uint16(dtype.BF16FromF32(g[i] / (1 + float32(math.Exp(float64(-g[i])))) * u[i]))
		}
		return nil
	})
	registry.Register(registry.Key{Op: "flash_attention_bf16", Dev: cpu, DType: dtype.BF16}, func(ctx *registry.Context) error {
		h3FlashCalls++
		q := ctx.Inputs[0]
		seqMajor, _ := ctx.Attrs["seq_major"].(bool)
		var p [3]*tensor.Tensor
		for i, x := range ctx.Inputs { // (1, S, H, Dh) or (H, S, Dh) → F32 (1, H, S, Dh)
			f, err := ops.Cast(x, dtype.F32)
			if err == nil && seqMajor {
				p[i], err = permuteContig(f, 0, 2, 1, 3)
			} else if err == nil {
				p[i], err = f.Reshape(1, x.Dim(0), x.Dim(1), x.Dim(2))
			}
			if err != nil {
				return err
			}
		}
		var mask *tensor.Tensor
		var err error
		if ctx.Attrs["causal"].(bool) {
			if mask, err = nn.CausalMask(q.Dim(1), q.Device()); err != nil {
				return err
			}
			if prior, _ := ctx.Attrs["prior"].(int); prior > 0 {
				if mask, err = chunkMask(mask, prior); err != nil {
					return err
				}
			}
		}
		o, err := nn.SDPA(p[0], p[1], p[2], mask)
		if err == nil && seqMajor {
			o, err = permuteContig(o, 0, 2, 1, 3)
		}
		if err != nil {
			return err
		}
		copy(h3CPUF32(ctx.Output, q.NumElements()), tensor.MustSlice[float32](o))
		return nil
	})
}

// h3FlashCalls counts the calls of the CPU flash attention.
var h3FlashCalls int

// h3WideCfg is a small model in the real one's proportions: 128-wide heads
// (the fused path's), hidden < inner, ffn = 2 · inner.
var h3WideCfg = MiniMaxH3Config{NumHeads: 2, HeadDim: 128, Hidden: 64, NumLayers: 3, NumRefiner: 1, FFNDim: 512,
	InChannels: 4, AudioChannels: 6, PatchSize: []int{1, 2, 2}, TextDim: 16, FreqDim: 32, TimeHidden: 24, TimeDim: 16,
	RopeFreqDim: 16, RopeTheta: 10000, NormEps: 1e-5, QKNormEps: 1e-5, FinalNormEps: 1e-5}

// h3WideDir writes a random h3WideCfg checkpoint (its block linears FP8 with
// a per-tensor scale when fp8).
func h3WideDir(t *testing.T, fp8 bool) string {
	t.Helper()
	c := h3WideCfg
	rng := rand.New(rand.NewPCG(5, 6))
	out := map[string]*tensor.Tensor{}
	put := func(name string, center, std float64, shape ...int) {
		n := 1
		for _, d := range shape {
			n *= d
		}
		v := make([]float32, n)
		for i := range v {
			v[i] = float32(center + std*rng.NormFloat64())
		}
		x, err := tensor.New(v, shape, device.CPU())
		if err != nil {
			t.Fatal(err)
		}
		out[name+".weight"] = x
	}
	lin := func(name string, in, o int, bias bool) {
		put(name, 0, 0.6/math.Sqrt(float64(in)), o, in)
		if bias {
			w := out[name+".weight"]
			put(name+".b", 0, 0.1, o)
			out[name+".bias"] = out[name+".b.weight"]
			delete(out, name+".b.weight")
			out[name+".weight"] = w
		}
	}
	D, inner := c.Hidden, c.NumHeads*c.HeadDim
	block := func(p string, ada bool) {
		put(p+".norm1", 1, 0.2, D)
		put(p+".norm2", 1, 0.2, D)
		put(p+".attn.norm_q", 1, 0.2, c.HeadDim)
		put(p+".attn.norm_k", 1, 0.2, c.HeadDim)
		for _, n := range []string{"to_q", "to_k", "to_v"} {
			lin(p+".attn."+n, D, inner, false)
		}
		lin(p+".attn.to_out.0", inner, D, false)
		lin(p+".ff.net.0.proj", D, 2*c.FFNDim, false)
		lin(p+".ff.net.2", c.FFNDim, D, false)
		if ada {
			lin(p+".adaln_proj.linear", c.TimeDim, 18*D, true)
		}
	}
	lin("proj_in", c.PatchDim(), D, true)
	lin("audio_proj_in", c.AudioChannels, D, true)
	lin("context_embedder", c.TextDim, D, true)
	lin("time_embedder.linear_1", c.FreqDim, c.TimeHidden, true)
	lin("time_embedder.linear_2", c.TimeHidden, c.TimeDim, true)
	for i := range c.NumRefiner {
		block(fmt.Sprintf("token_refiner.refiner_blocks.%d", i), false)
	}
	put("token_refiner.final_norm", 1, 0.2, D)
	for i := range c.NumLayers {
		block(fmt.Sprintf("transformer_blocks.%d", i), true)
	}
	put("norm_out.norm", 1, 0.2, D)
	lin("norm_out.linear", c.TimeDim, 2*D, true)
	lin("proj_out", D, c.PatchDim(), true)
	lin("audio_proj_out", D, c.AudioChannels, true)
	if fp8 {
		for i := range c.NumLayers {
			for _, n := range []string{"attn.to_q", "attn.to_k", "attn.to_v", "attn.to_out.0", "ff.net.0.proj", "ff.net.2"} {
				k := fmt.Sprintf("transformer_blocks.%d.%s.weight", i, n)
				w, err := ops.Affine(out[k], 1024, 0)
				if err == nil {
					out[k], err = ops.Cast(w, dtype.F8E4M3)
				}
				if err == nil {
					out[k+"_scale"], err = tensor.New([]float32{1.0 / 1024}, []int{1}, device.CPU())
				}
				if err != nil {
					t.Fatal(err)
				}
			}
		}
	}
	dir := testtmp.Dir(t)
	raw, err := json.Marshal(c)
	if err == nil {
		err = os.WriteFile(filepath.Join(dir, "config.json"), raw, 0o644)
	}
	if err != nil {
		t.Fatal(err)
	}
	f, err := os.Create(filepath.Join(dir, "diffusion_pytorch_model.safetensors"))
	if err != nil {
		t.Fatal(err)
	}
	defer f.Close()
	if err := safetensors.Write(f, out, nil); err != nil {
		t.Fatal(err)
	}
	return dir
}

// h3WideInputs is a packed sequence of 20 text, 240 video and 40 audio rows
// at two timesteps.
func h3WideInputs(t *testing.T) (v, a, x *tensor.Tensor, l *MiniMaxH3Layout) {
	t.Helper()
	rng := rand.New(rand.NewPCG(7, 8))
	mk := func(shape ...int) *tensor.Tensor {
		d := make([]float32, shape[0]*shape[1])
		for i := range d {
			d[i] = float32(rng.NormFloat64())
		}
		r, err := tensor.New(d, shape, device.CPU())
		if err != nil {
			t.Fatal(err)
		}
		return r
	}
	const nt, nv, na = 20, 240, 40
	l = &MiniMaxH3Layout{Timesteps: []float32{0.2, 0.45}}
	for i := range nt + na + nv {
		pos, tag, ts := [3]float64{float64(i)}, MiniMaxH3TagText, 0
		switch {
		case i < nt:
			l.TextIdx = append(l.TextIdx, i)
		case i < nt+na:
			l.AudioIdx = append(l.AudioIdx, i)
			tag, ts = MiniMaxH3TagAudio, 1
		default:
			l.VideoIdx = append(l.VideoIdx, i)
			k := i - nt - na
			pos, tag = [3]float64{nt + float64(k/48), float64(k / 8 % 6), float64(k % 8)}, MiniMaxH3TagVideo
		}
		l.Pos, l.Tags, l.TimestepIdx = append(l.Pos, pos), append(l.Tags, tag), append(l.TimestepIdx, ts)
	}
	return mk(nv, h3WideCfg.PatchDim()), mk(na, h3WideCfg.AudioChannels), mk(nt, h3WideCfg.TextDim), l
}

// h3LoadWide loads dir at BF16 storage with 16-bit compute, as `-bf16` does.
func h3LoadWide(t *testing.T, dir string, o MiniMaxH3TransformerLoadOptions) *MiniMaxH3Transformer {
	t.Helper()
	return h3LoadWideOn(t, dir, device.CPU(), o)
}

func h3LoadWideOn(t *testing.T, dir string, dev device.Device, o MiniMaxH3TransformerLoadOptions) *MiniMaxH3Transformer {
	t.Helper()
	var m *MiniMaxH3Transformer
	if err := nn.WithWeightStorage16Mixed(dtype.BF16, func() (err error) {
		m, err = LoadMiniMaxH3TransformerOpts(dir, dev, o)
		return
	}); err != nil {
		t.Fatal(err)
	}
	return m
}

// h3RunWide is one forward's two outputs, concatenated.
func h3RunWide(t *testing.T, m *MiniMaxH3Transformer) []float32 {
	t.Helper()
	v, a, x, l := h3WideInputs(t)
	if m.HostAdaLN() {
		if err := m.PrecomputeAdaLN([][]float32{l.Timesteps}); err != nil {
			t.Fatal(err)
		}
	}
	for _, p := range []**tensor.Tensor{&v, &a, &x} {
		var err error
		if *p, err = (*p).To(m.ProjIn.W.Device()); err != nil {
			t.Fatal(err)
		}
	}
	ov, oa, err := m.Forward(v, a, x, l)
	if err != nil {
		t.Fatal(err)
	}
	return append(slices.Clone(h3F32(t, ov)), h3F32(t, oa)...)
}

func h3RelL2(got, want []float32) float64 {
	d, n := 0.0, 0.0
	for i := range want {
		d += math.Pow(float64(got[i])-float64(want[i]), 2)
		n += math.Pow(float64(want[i]), 2)
	}
	return math.Sqrt(d / n)
}

// The fused path with the feed-forward in row slices against the whole
// sequence at once: bit-identical for BF16 and kept-FP8 weights, resident
// and streamed, at the buffer-free slice and others; and close to the
// unfused path (which rounds no activation on the CPU).
func TestMiniMaxH3FusedSlicedFF(t *testing.T) {
	if !h3WithCPUKernels(t) {
		return
	}
	_, _, _, l := h3WideInputs(t)
	S := l.S()
	for _, c := range []struct {
		name string
		fp8  bool
		o    MiniMaxH3TransformerLoadOptions
	}{{"bf16", false, MiniMaxH3TransformerLoadOptions{}},
		{"bf16 streamed, host AdaLN", false, MiniMaxH3TransformerLoadOptions{Stream: true, Resident: 1, HostAdaLN: true}},
		{"fp8", true, MiniMaxH3TransformerLoadOptions{KeepFP8: true}},
		{"fp8 streamed", true, MiniMaxH3TransformerLoadOptions{KeepFP8: true, Stream: true}}} {
		m := h3LoadWide(t, h3WideDir(t, c.fp8), c.o)
		x, err := tensor.Zeros(dtype.F32, []int{S, m.Cfg.Hidden}, device.CPU())
		if err != nil {
			t.Fatal(err)
		}
		if !m.fusedOK(x) {
			t.Fatalf("%s: the fused path does not run", c.name)
		}
		m.FFRows = -1
		whole := h3RunWide(t, m)
		for _, rows := range []int{0, 4, 64, 100, 148, 5000} {
			m.FFRows = rows
			if got := h3RunWide(t, m); !slices.Equal(got, whole) {
				t.Errorf("%s: %d rows at a time (slice %d) differ from the whole sequence: relative L2 %.3g", c.name, rows,
					m.ffRowsFused(S, 0), h3RelL2(got, whole))
			}
		}
		t.Setenv("LIGHT_H3_UNFUSED", "1")
		m.FFRows = -1
		un := h3RunWide(t, m)
		t.Setenv("LIGHT_H3_UNFUSED", "")
		r := h3RelL2(whole, un)
		t.Logf("%s: sliced = whole (bit-identical); fused vs unfused relative L2 %.3g", c.name, r)
		if r == 0 || r > 0.02 {
			t.Errorf("%s: fused vs unfused relative L2 %.3g, want BF16 rounding", c.name, r)
		}
	}
}

// The unfused feed-forward in row slices on every device: the tiny model's
// velocities keep every bit on the CPU with slices of multiples of 4 rows,
// its matmul's tile; other counts, and WebGPU (which picks its matmul shader
// by the row count), sum some rows in another order: the last bit.
func TestMiniMaxH3UnfusedSlicedFF(t *testing.T) {
	testfix.Need(t)
	ref := h3Ref(t)
	l := h3TinyLayout(t, ref)
	for _, dev := range h3Devices() {
		for _, st := range []bool{false, true} {
			var m *MiniMaxH3Transformer
			load := func() (err error) { m, err = LoadMiniMaxH3Transformer(h3TinyDir+"/transformer", dev); return }
			err := load()
			if st {
				err = nn.WithWeightStorage16(dtype.BF16, load)
			}
			if err != nil {
				t.Fatal(err)
			}
			var whole []float32
			for _, rows := range []int{-1, 1, 5, 16} {
				m.FFRows = rows
				var in [3]*tensor.Tensor
				for i, n := range []string{"dit_video", "dit_audio", "dit_text"} {
					if in[i], err = ref[n].To(dev); err != nil {
						t.Fatal(err)
					}
				}
				v, a, err := m.Forward(in[0], in[1], in[2], l)
				if err != nil {
					t.Fatal(err)
				}
				got := append(slices.Clone(h3F32(t, v)), h3F32(t, a)...)
				if rows < 0 {
					whole = got
					continue
				}
				r := h3RelL2(got, whole)
				t.Logf("%v bf16=%v: %d rows at a time vs the whole sequence, relative L2 %.3g", dev, st, rows, r)
				if r > 2e-7 || (r > 0 && rows%4 == 0 && dev.Kind() == device.KindCPU) {
					t.Errorf("%v bf16=%v: %d rows at a time differ from the whole sequence", dev, st, rows)
				}
			}
		}
	}
}

// The fused path's buffers for the real model at 1344x768x124 (37,750
// rows), as h3ScratchPlan allocates them: whole, they are what they were
// before the feed-forward could be sliced; the buffer-free slice needs
// under half.
func TestMiniMaxH3ScratchBytes(t *testing.T) {
	c := MiniMaxH3Config{NumHeads: 56, HeadDim: 128, Hidden: 5376, FFNDim: 14336}
	for _, s := range []struct {
		what string
		S    int
	}{{"672x384x124", 9750}, {"1344x768x124", 37750}, {"1344x768x345", 104000}} {
		whole := newH3ScratchPlan(c, s.S, s.S)
		// Before: two F32 (S, ffn), BF16 (S, D), (S, ffn) and three (S, inner).
		before := int64(s.S) * (2*4*14336 + 2*(5376+14336+3*7168))
		if whole.Bytes() != before {
			t.Errorf("%s: %d bytes whole, %d before", s.what, whole.Bytes(), before)
		}
		sl := newH3ScratchPlan(c, s.S, h3FreeRows(c, s.S))
		if sl.M != 0 || sl.A != s.S*7168 || 2*sl.Bytes() > before {
			t.Errorf("%s: sliced plan %+v", s.what, sl)
		}
		// FP8 weights wrote their GEMM outputs to tensors of their own: up
		// and gate, (S, ffn) F32 each, were live on top of the buffers.
		t.Logf("%s, %d rows: %.2f GB whole (%.2f with FP8 weights before), %.2f GB in slices of %d rows", s.what, s.S,
			float64(before)/1e9, float64(before+int64(s.S)*2*4*14336)/1e9, float64(sl.Bytes())/1e9, sl.FFRows)
	}
	m := &MiniMaxH3Transformer{Cfg: c}
	for _, g := range []struct {
		gib    int64
		sliced bool
	}{{16, true}, {24, true}, {48, true}, {80, false}, {141, false}} {
		if r := m.ffRowsFused(37750, g.gib<<30); (r < 37750) != g.sliced {
			t.Errorf("%d GiB: %d of 37750 rows at a time, want sliced %v", g.gib, r, g.sliced)
		}
	}
}
