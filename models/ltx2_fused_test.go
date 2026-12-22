package models

import (
	"fmt"
	"math"
	"math/rand"
	"reflect"
	"testing"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/nn"
	"github.com/sushvibez/light/ops"
	"github.com/sushvibez/light/tensor"
)

// TestLTX2FusedBlocksCUDA: the fused CUDA blocks (ltx2_fused.go) against
// the unfused ones (LIGHT_LTX2_UNFUSED=1) on random LTX-2.5-shaped
// transformers with flash-sized heads (64), BF16 linears: with and without
// cross_attn_mod and the gated attention, a batch of 2 with per-frame
// timesteps (G > 1), and isolated modalities. The fused path differs in
// the cross-attentions (BF16 flash instead of F32 SDPA) and the order of
// F32 rounding; the outputs must agree to 2 %.
func TestLTX2FusedBlocksCUDA(t *testing.T) {
	dev, err := device.CUDA(0)
	if err != nil || !ops.LTXFusedOn(dev) {
		t.Skip("needs CUDA with the fused LTX-2 kernels")
	}
	for _, mod := range []bool{true, false} {
		cfg, err := ReadLTX2Config("../diffusion/testdata/ltx2.5-tiny-transformer")
		if err != nil {
			t.Fatal(err)
		}
		cfg.NumHeads, cfg.HeadDim, cfg.AudioNumHeads, cfg.AudioHeadDim = 2, 64, 2, 64
		cfg.CrossAttentionDim, cfg.AudioCrossAttentionDim, cfg.CaptionChannels = 128, 128, 128
		cfg.CrossAttnMod, cfg.AudioCrossAttnMod, cfg.GatedAttn, cfg.AudioGatedAttn = mod, mod, mod, mod
		m, err := newLTX2Transformer(cfg, dev)
		if err != nil {
			t.Fatal(err)
		}
		m.Blocks = make([]*ltx2Block, cfg.NumLayers)
		b := newLTX2Builder(cfg.NormEps, dev)
		for i := range m.Blocks {
			m.Blocks[i] = b.block(cfg)
		}
		if b.err != nil {
			t.Fatal(b.err)
		}
		rng := rand.New(rand.NewSource(1))
		ltx2FillRandom(t, reflect.ValueOf(m).Elem(), rng, dev)
		for _, c := range []struct {
			name              string
			B                 int
			perFrame, isolate bool
		}{{"one", 1, false, false}, {"cfg, per-frame timesteps", 2, true, false}, {"isolated", 1, false, true}} {
			t.Run(fmt.Sprintf("mod=%v/%s", mod, c.name), func(t *testing.T) {
				F, H, W, A, L := 3, 4, 4, 8, 12
				S := F * H * W
				rnd := func(shape ...int) *tensor.Tensor {
					n := 1
					for _, d := range shape {
						n *= d
					}
					v := make([]float32, n)
					for i := range v {
						v[i] = float32(rng.NormFloat64())
					}
					x, err := tensor.New(v, shape, dev)
					if err != nil {
						t.Fatal(err)
					}
					return x
				}
				in := LTX2Inputs{Video: rnd(c.B, S, cfg.InChannels), Audio: rnd(c.B, A, cfg.AudioInChannels),
					Text: rnd(c.B, L, cfg.inner()), AText: rnd(c.B, L, cfg.audioInner()), F: F, H: H, W: W, FPS: 24,
					Timesteps: []float32{700}, Isolate: c.isolate}
				if c.perFrame {
					in.Timesteps = []float32{0, 700, 700, 0, 650, 650}
					in.AudioTimesteps, in.Sigma = []float32{700, 650}, []float32{700, 650}
				}
				run := func(unfused bool) ([]float32, []float32) {
					if unfused {
						t.Setenv("LIGHT_LTX2_UNFUSED", "1")
					} else {
						t.Setenv("LIGHT_LTX2_UNFUSED", "")
					}
					before := ltx2FusedCount
					vo, ao, err := m.Forward(in)
					if err != nil {
						t.Fatal(err)
					}
					if ran := ltx2FusedCount - before; unfused != (ran == 0) || (!unfused && ran != cfg.NumLayers) {
						t.Fatalf("unfused %v: %d fused blocks ran", unfused, ran)
					}
					return hostF32(t, vo), hostF32(t, ao)
				}
				wv, wa := run(true)
				gv, ga := run(false)
				for _, p := range []struct {
					what      string
					got, want []float32
				}{{"video", gv, wv}, {"audio", ga, wa}} {
					var d2, w2 float64
					for i := range p.want {
						d := float64(p.got[i]) - float64(p.want[i])
						d2, w2 = d2+d*d, w2+float64(p.want[i])*float64(p.want[i])
					}
					rel := math.Sqrt(d2 / math.Max(w2, 1e-30))
					t.Logf("%s: fused vs unfused relative RMS %.3g", p.what, rel)
					if rel > 2e-2 || math.IsNaN(rel) {
						t.Errorf("%s: fused vs unfused relative RMS %.3g > 0.02", p.what, rel)
					}
				}
			})
		}
	}
}

// ltx2FillRandom gives every exported linear (BF16 weight, Mixed16, F32
// bias), RMSNorm and table of v random values.
func ltx2FillRandom(t *testing.T, v reflect.Value, rng *rand.Rand, dev device.Device) {
	t.Helper()
	newF32 := func(shape []int, mean, scale float64) *tensor.Tensor {
		n := 1
		for _, d := range shape {
			n *= d
		}
		x := make([]float32, n)
		for i := range x {
			x[i] = float32(mean + scale*rng.NormFloat64())
		}
		r, err := tensor.New(x, shape, dev)
		if err != nil {
			t.Fatal(err)
		}
		return r
	}
	linT, normT, tenT := reflect.TypeOf(&nn.Linear{}), reflect.TypeOf(&nn.RMSNorm{}), reflect.TypeOf(&tensor.Tensor{})
	var walk func(v reflect.Value)
	walk = func(v reflect.Value) {
		switch {
		case v.Type() == linT:
			if v.IsNil() {
				return
			}
			l := v.Interface().(*nn.Linear)
			w := newF32([]int{l.OutFeatures(), l.InFeatures()}, 0, 1/math.Sqrt(float64(l.InFeatures())))
			wb, err := ops.Cast(w, dtype.BF16)
			if err == nil {
				err = l.SetWeight(wb)
			}
			if err != nil {
				t.Fatal(err)
			}
			l.Mixed16 = true
			if l.B != nil {
				l.B = newF32([]int{l.OutFeatures()}, 0, 0.05)
			}
		case v.Type() == normT:
			if !v.IsNil() {
				n := v.Interface().(*nn.RMSNorm)
				n.Weight = newF32(n.Weight.Shape().Dims(), 1, 0.1)
			}
		case v.Type() == tenT:
			if !v.IsNil() && v.CanSet() {
				v.Set(reflect.ValueOf(newF32(v.Interface().(*tensor.Tensor).Shape().Dims(), 0, 0.1)))
			}
		case v.Kind() == reflect.Pointer:
			if !v.IsNil() {
				walk(v.Elem())
			}
		case v.Kind() == reflect.Struct:
			for i := range v.NumField() {
				if v.Type().Field(i).IsExported() {
					walk(v.Field(i))
				}
			}
		case v.Kind() == reflect.Slice:
			for i := range v.Len() {
				walk(v.Index(i))
			}
		}
	}
	walk(v)
}
