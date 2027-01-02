package models

import (
	"bytes"
	"fmt"
	"math/rand/v2"
	"testing"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/internal/testfix"
	"github.com/sushvibez/light/nn"
	"github.com/sushvibez/light/ops"
	"github.com/sushvibez/light/tensor"
)

// zImageRandom is a Z-Image transformer of cfg on dev with random weights:
// BF16 Mixed16 linears (as the pipeline loads them with 16-bit storage),
// F32 norms, biases and pad tokens.
func zImageRandom(t *testing.T, cfg ZImageConfig, dev device.Device, seed uint64) *ZImageTransformer {
	t.Helper()
	m, err := newZImageTransformer(cfg, dev, true)
	if err != nil {
		t.Fatal(err)
	}
	rng := rand.New(rand.NewPCG(seed, 11))
	rnd := func(scale, mean float32, dims ...int) *tensor.Tensor {
		n := 1
		for _, d := range dims {
			n *= d
		}
		x := make([]float32, n)
		for i := range x {
			x[i] = mean + float32(rng.NormFloat64())*scale
		}
		t0, err := tensor.New(x, dims, dev)
		if err != nil {
			t.Fatal(err)
		}
		return t0
	}
	lin := func(l *nn.Linear) {
		in, out := l.InFeatures(), l.OutFeatures()
		w, err := ops.Cast(rnd(1/float32(in)*4, 0, out, in), dtype.BF16)
		if err != nil {
			t.Fatal(err)
		}
		if err := l.SetWeight(w); err != nil {
			t.Fatal(err)
		}
		if l.B != nil {
			l.B = rnd(0.1, 0, out)
		}
		l.Mixed16 = true
	}
	norm := func(n *nn.RMSNorm) { n.Weight = rnd(0.2, 1, n.Weight.NumElements()) }
	for _, l := range []*nn.Linear{m.XEmbed, m.FinalMod, m.FinalLinear, m.TimeL1, m.TimeL2, m.CapLinear} {
		lin(l)
	}
	norm(m.CapNorm)
	m.XPad, m.CapPad = rnd(1, 0, 1, cfg.Dim), rnd(1, 0, 1, cfg.Dim)
	for _, bs := range [][]*zImageBlock{m.NoiseRefiner, m.CtxRefiner, m.Layers} {
		for _, b := range bs {
			for _, l := range []*nn.Linear{b.Attn.Q, b.Attn.K, b.Attn.V, b.Out, b.W1, b.W2, b.W3, b.Mod} {
				if l != nil {
					lin(l)
				}
			}
			for _, n := range []*nn.RMSNorm{b.Attn.NormQ, b.Attn.NormK, b.AttnNorm1, b.AttnNorm2, b.FFNNorm1, b.FFNNorm2} {
				norm(n)
			}
		}
	}
	return m
}

// The transformer loaded group by group through the range reader
// (buffered and direct reads) has every tensor of the one loaded from the
// mapped files, bit for bit (tiny checkpoint; CPU, and WebGPU and CUDA
// where present, at F32 and with 16-bit storage).
func TestZImageLoadReaderMatchesMapped(t *testing.T) {
	testfix.Need(t)
	dir := testfix.Path("testdata/zimage-tiny")
	devs := []device.Device{device.CPU()}
	if g, err := device.WebGPU(0); err == nil {
		devs = append(devs, g)
	}
	if g, err := device.CUDA(0); err == nil {
		devs = append(devs, g)
	}
	dump := func(m *ZImageTransformer) map[string][]byte {
		out := map[string][]byte{}
		add := func(name string, x *tensor.Tensor) {
			if x == nil {
				return
			}
			c, err := x.To(device.CPU())
			if err != nil {
				t.Fatal(err)
			}
			out[name] = bytes.Clone(c.Storage().CPUBytes()[:c.DType().ByteSize(c.NumElements())])
		}
		lin := func(name string, l *nn.Linear) { add(name+".w", l.W); add(name+".b", l.B) }
		for _, l := range []struct {
			n string
			l *nn.Linear
		}{{"x", m.XEmbed}, {"fm", m.FinalMod}, {"fl", m.FinalLinear}, {"t1", m.TimeL1}, {"t2", m.TimeL2}, {"cap", m.CapLinear}} {
			lin(l.n, l.l)
		}
		add("capnorm", m.CapNorm.Weight)
		add("xpad", m.XPad)
		add("cappad", m.CapPad)
		for gi, bs := range [][]*zImageBlock{m.NoiseRefiner, m.CtxRefiner, m.Layers} {
			for i, b := range bs {
				p := fmt.Sprintf("%d.%d.", gi, i)
				for k, l := range []*nn.Linear{b.Attn.Q, b.Attn.K, b.Attn.V, b.Out, b.W1, b.W2, b.W3, b.Mod} {
					if l != nil {
						lin(p+fmt.Sprint(k), l)
					}
				}
				for k, n := range []*nn.RMSNorm{b.Attn.NormQ, b.Attn.NormK, b.AttnNorm1, b.AttnNorm2, b.FFNNorm1, b.FFNNorm2} {
					add(p+"n"+fmt.Sprint(k), n.Weight)
				}
			}
		}
		return out
	}
	for _, dev := range devs {
		for _, s16 := range []bool{false, true} {
			load := func(mode string) map[string][]byte {
				t.Setenv("LIGHT_STREAM_READ", mode)
				var m *ZImageTransformer
				f := func() (err error) { m, err = LoadZImageTransformer(dir, dev); return }
				var err error
				if s16 {
					err = nn.WithWeightStorage16Mixed(dtype.BF16, f)
				} else {
					err = f()
				}
				if err != nil {
					t.Fatalf("%v, LIGHT_STREAM_READ=%s: %v", dev, mode, err)
				}
				return dump(m)
			}
			want := load("off")
			for _, mode := range []string{"buffered", "direct"} {
				got := load(mode)
				if len(got) != len(want) {
					t.Fatalf("%v %s: %d tensors, want %d", dev, mode, len(got), len(want))
				}
				for k, w := range want {
					if !bytes.Equal(got[k], w) {
						t.Errorf("%v, 16-bit %v, %s: tensor %s differs from the mapped load's", dev, s16, mode, k)
					}
				}
			}
		}
	}
}

// The fused block (blockFused, CUDA) gives the unfused block's output bit
// for bit: a whole transformer forward (noise and context refiners, joint
// layers, padded sequences) at three widths: 2 x 64 and 4 x 128, whose
// rows take the warp-reduced norms, and the released 30 x 128 (3840 wide,
// block-reduced norms), fused against noFused, over two timesteps.
func TestZImageFusedBlock(t *testing.T) {
	dev, err := device.CUDA(0)
	if err != nil {
		t.Skip("needs CUDA")
	}
	if !ops.ZImageFusedOn(dev) {
		t.Fatal("the fused Z-Image kernels are not registered on CUDA")
	}
	for _, c := range []struct{ heads, dh, layers, refiners, h, w, capLen int }{{2, 64, 2, 2, 6, 10, 7}, {4, 128, 3, 2, 16, 14, 45}, {30, 128, 1, 1, 12, 12, 20}} {
		for _, fp8 := range []bool{false, true} {
			t.Run(fmt.Sprintf("%dx%d fp8 %v", c.heads, c.dh, fp8), func(t *testing.T) {
				D := c.heads * c.dh
				axes := []int{c.dh / 4, c.dh * 3 / 8, c.dh * 3 / 8}
				cfg := ZImageConfig{PatchSizes: []int{2}, FPatchSizes: []int{1}, InChannels: 4, Dim: D, NumLayers: c.layers, NumRefiner: c.refiners,
					NumHeads: c.heads, NumKVHeads: c.heads, NormEps: 1e-5, QKNorm: true, CapFeatDim: 96, RopeTheta: 256, TScale: 1000,
					AxesDims: axes, AxesLens: []int{1536, 512, 512}}
				m := zImageRandom(t, cfg, dev, uint64(D))
				if fp8 {
					zImageFP8(t, m)
				}
				rng := rand.New(rand.NewPCG(5, uint64(D)))
				rnd := func(dims ...int) *tensor.Tensor {
					n := 1
					for _, d := range dims {
						n *= d
					}
					x := make([]float32, n)
					for i := range x {
						x[i] = float32(rng.NormFloat64())
					}
					t0, err := tensor.New(x, dims, dev)
					if err != nil {
						t.Fatal(err)
					}
					return t0
				}
				lat, capt := rnd(cfg.InChannels, c.h, c.w), rnd(c.capLen, cfg.CapFeatDim)
				if !m.fusedOK(m.Layers[0], rnd(1, 32, D)) {
					t.Fatal("fusedOK: false")
				}
				run := func(fused bool) [][]byte {
					m.noFused = !fused
					var outs [][]byte
					for _, tm := range []float32{0.1, 0.7} {
						o, err := m.Forward(lat, capt, tm)
						if err != nil {
							t.Fatal(err)
						}
						c, err := o.To(device.CPU())
						if err != nil {
							t.Fatal(err)
						}
						outs = append(outs, bytes.Clone(c.Storage().CPUBytes()[:4*c.NumElements()]))
					}
					return outs
				}
				want, got := run(false), run(true)
				for i := range want {
					if bytes.Equal(got[i], want[i]) {
						continue
					}
					a, b := f32s(want[i]), f32s(got[i])
					var md float32
					nd := 0
					for j := range a {
						if a[j] != b[j] {
							nd++
							md = max(md, abs32(a[j]-b[j]))
						}
					}
					t.Errorf("timestep %d: %d of %d values differ from the unfused forward's (max %.3g)", i, nd, len(a), md)
				}
			})
		}
	}
}

// zImageFP8 gives m's block linears random weight-only FP8 weights with
// per-tensor scales, as `light convert` writes them and -fp8 loads them.
func zImageFP8(t *testing.T, m *ZImageTransformer) {
	t.Helper()
	rng := rand.New(rand.NewPCG(9, 3))
	for _, bs := range [][]*zImageBlock{m.NoiseRefiner, m.CtxRefiner, m.Layers} {
		for _, b := range bs {
			for _, l := range []*nn.Linear{b.Attn.Q, b.Attn.K, b.Attn.V, b.Out, b.W1, b.W2, b.W3} {
				in, out := l.InFeatures(), l.OutFeatures()
				x := make([]float32, in*out)
				for i := range x {
					x[i] = float32(rng.NormFloat64()) * 60 // inside FP8's 448
				}
				c, err := tensor.New(x, []int{out, in}, device.CPU())
				if err != nil {
					t.Fatal(err)
				}
				if c, err = ops.Cast(c, dtype.F8E4M3); err != nil {
					t.Fatal(err)
				}
				if c, err = c.To(l.W.Device()); err != nil {
					t.Fatal(err)
				}
				l.W, l.WScale, l.F8WeightOnly = c, 0.04/float32(in), true
			}
		}
	}
}
