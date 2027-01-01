package models

import (
	"os"
	"path/filepath"
	"slices"
	"testing"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/internal/devtest"
	"github.com/sushvibez/light/nn"
	"github.com/sushvibez/light/ops"
	"github.com/sushvibez/light/tensor"
)

// Tiny-random Ministral 3 from `scripts/verify/ref_ministral.py
// --make-tiny`, laid out like mistralai/Ministral-3-3B-Instruct-2512: a
// mistral3 wrapper (tiny Pixtral tower, skipped), `language_model.model.*`
// names, per-tensor FP8 linears (BF16 weight_scale_inv / activation_scale)
// and YaRN RoPE with llama_4_scaling_beta 0.1 over an
// original_max_position_embeddings of 8, so the Llama 4 query scaling is
// live from position 8 of the 18-token prompt. Reference from
// `ref_ministral.py testdata/ministral/tiny f32 --ids …` (transformers
// 5.21 dequantizes the FP8 weights to BF16 on the CPU, then .float()).
func TestMinistralTinyMatchesTransformers(t *testing.T) {
	ids := []int64{5, 17, 300, 42, 8, 499, 13, 77, 256, 3, 64, 250, 19, 6, 400, 41, 2, 90}
	ref := []struct {
		id    int
		logit float32
	}{{90, 1.0388}, {457, 0.4979}, {491, 0.4756}, {479, 0.4706}, {332, 0.3981}}
	greedyRef := []int64{90, 90, 90, 90, 90, 90, 90, 90}
	cpu := device.CPU()
	m, err := LoadCausalLMFromHF("testdata/ministral/tiny", cpu, dtype.F32)
	if err != nil {
		t.Fatal(err)
	}
	c := m.Cfg
	if c.Llama4ScalingBeta != 0.1 || c.Llama4ScalingOrig != 8 || c.RopeScaling == nil || c.RopeScaling.Type != "yarn" ||
		c.RopeScaling.Factor != 16 || c.RopeBase != 1e6 || c.HeadDim != 16 || c.NumKVHeads != 2 || !c.TieEmbed {
		t.Fatalf("config %+v (rope scaling %+v)", c, c.RopeScaling)
	}
	full := lastLogits(t, m, ids, NewKVCache(m.NumLayers()), cpu)
	got := top5(full)
	for i, w := range ref {
		if i < 3 && got[i] != w.id {
			t.Errorf("top-%d: got %d (%.4f), want %d (%.4f)", i+1, got[i], full[got[i]], w.id, w.logit)
		}
		if d := full[w.id] - w.logit; d > 2e-4 || d < -2e-4 {
			t.Errorf("logit[%d] = %.5f, want %.4f", w.id, full[w.id], w.logit)
		}
	}
	cache := NewKVCache(m.NumLayers())
	step := lastLogits(t, m, ids, cache, cpu)
	var greedy []int64
	for len(greedy) < len(greedyRef) {
		next := int64(top5(step)[0])
		greedy = append(greedy, next)
		step = lastLogits(t, m, []int64{next}, cache, cpu)
	}
	if !slices.Equal(greedy, greedyRef) {
		t.Errorf("greedy %v, want %v", greedy, greedyRef)
	}
	var gpus []device.Device
	if device.CUDAAvailable() {
		g, err := device.CUDA(0)
		if err != nil {
			t.Fatal(err)
		}
		gpus = append(gpus, g)
	} else if g, err := device.WebGPU(0); err == nil {
		gpus = append(gpus, g)
	}
	for _, gpu := range devtest.AddMetal(gpus) {
		t.Run(gpu.String(), func(t *testing.T) {
			devtest.TraceFallbacks(t, gpu)
			mg, err := LoadCausalLMFromHF("testdata/ministral/tiny", gpu, dtype.F32)
			if err != nil {
				t.Fatal(err)
			}
			cache := NewKVCache(mg.NumLayers())
			step := lastLogits(t, mg, ids, cache, gpu)
			d := maxAbsDiff(full, step)
			t.Logf("%v vs CPU prompt logits: max diff %.2e", gpu, d)
			if d > 1e-4 {
				t.Errorf("%v vs CPU logits differ by %.2e", gpu, d)
			}
			// Two decode steps through the KV cache: the greedy tokens.
			var dec []int64
			for len(dec) < 2 {
				next := int64(top5(step)[0])
				dec = append(dec, next)
				step = lastLogits(t, mg, []int64{next}, cache, gpu)
			}
			if !slices.Equal(dec, greedyRef[:2]) {
				t.Errorf("%v greedy %v, want %v", gpu, dec, greedyRef[:2])
			}
		})
	}
}

// The tiny Ministral in BF16 (weights and activations): the CPU's BF16
// run stays near the F32 logits and keeps their greedy tokens, and on
// Metal the BF16 kernels match the CPU's BF16 run (both round every op's
// result once to BF16, so they differ only where an F32 value sits on a
// rounding boundary) with the same greedy tokens.
func TestMinistralTinyBF16(t *testing.T) {
	ids := []int64{5, 17, 300, 42, 8, 499, 13, 77, 256, 3, 64, 250, 19, 6, 400, 41, 2, 90}
	greedyRef := []int64{90, 90}
	run := func(t *testing.T, dev device.Device, dt dtype.DType) ([]float32, []int64) {
		t.Helper()
		m, err := LoadCausalLMFromHF("testdata/ministral/tiny", dev, dt)
		if err != nil {
			t.Fatal(err)
		}
		cache := NewKVCache(m.NumLayers())
		step := lastLogitsAny(t, m, ids, cache, dev)
		prompt := step
		var dec []int64
		for len(dec) < len(greedyRef) {
			next := int64(top5(step)[0])
			dec = append(dec, next)
			step = lastLogitsAny(t, m, []int64{next}, cache, dev)
		}
		return prompt, dec
	}
	cpu := device.CPU()
	f32, _ := run(t, cpu, dtype.F32)
	bf, dec := run(t, cpu, dtype.BF16)
	d := maxAbsDiff(f32, bf)
	t.Logf("CPU BF16 vs F32 prompt logits: max diff %.3g", d)
	if d > 0.02 { // measured 2.3e-3
		t.Errorf("CPU BF16 vs F32 logits differ by %.3g", d)
	}
	if !slices.Equal(dec, greedyRef) {
		t.Errorf("CPU BF16 greedy %v, want %v", dec, greedyRef)
	}
	if g := devtest.Metal(); g != nil {
		t.Run(g.String(), func(t *testing.T) {
			devtest.TraceFallbacks(t, g)
			got, gdec := run(t, g, dtype.BF16)
			d := maxAbsDiff(bf, got)
			t.Logf("%v BF16 vs CPU BF16 prompt logits: max diff %.3g", g, d)
			if d > 0.02 {
				t.Errorf("%v BF16 vs CPU BF16 logits differ by %.3g", g, d)
			}
			if !slices.Equal(gdec, greedyRef) {
				t.Errorf("%v BF16 greedy %v, want %v", g, gdec, greedyRef)
			}
		})
	}
}

// lastLogitsAny is lastLogits for logits of any float dtype (widened to
// F32 on the CPU).
func lastLogitsAny(t *testing.T, m CausalLM, ids []int64, cache *KVCache, dev device.Device) []float32 {
	t.Helper()
	x, err := tensor.New(ids, []int{1, len(ids)}, dev)
	if err != nil {
		t.Fatal(err)
	}
	logits, err := m.ForwardWithCache(x, cache)
	if err != nil {
		t.Fatal(err)
	}
	c, err := logits.To(device.CPU())
	if err != nil {
		t.Fatal(err)
	}
	if c.DType() != dtype.F32 {
		if c, err = ops.Cast(c, dtype.F32); err != nil {
			t.Fatal(err)
		}
	}
	if c, err = c.Contiguous(); err != nil {
		t.Fatal(err)
	}
	flat := tensor.MustSlice[float32](c)
	V := m.VocabSize()
	return flat[(len(ids)-1)*V : len(ids)*V]
}

// Ministral-3-3B-Instruct-2512 (FP8 checkpoint, dequantized to BF16 at
// load) in BF16 against transformers 5.21 BF16 on the CPU (which also
// dequantizes; `ref_ministral.py mistralai/Ministral-3-3B-Instruct-2512 bf16
// --chat`): top-5 logits and 16 greedy tokens ("The sky appears blue due to
// **Rayleigh scattering**, where shorter blue wavelengths of"). CUDA when
// present, else the CPU.
func TestMinistral3BMatchesTransformersBF16(t *testing.T) {
	if os.Getenv("LIGHT_HEAVY_TESTS") == "" {
		t.Skip("set LIGHT_HEAVY_TESTS=1 (4.4 GB FP8 checkpoint, 7.7 GB in BF16)")
	}
	home, _ := os.UserHomeDir()
	if m, _ := filepath.Glob(filepath.Join(home, ".cache/huggingface/hub/models--mistralai--Ministral-3-3B-Instruct-2512/snapshots/*/model.safetensors")); len(m) == 0 {
		t.Skip("mistralai/Ministral-3-3B-Instruct-2512 not in HF cache")
	}
	requireHostMemGB(t, 12)
	releaseModelMemory(t)
	ids := []int64{1, 17, 4568, 1584, 1261, 104335, 27089, 1046, 18, 3, 2763, 44122, 1294, 1925, 19286, 5782, 1278, 21283, 1395, 10991, 1046, 4}
	ref := []struct {
		id    int
		logit float32
	}{{1784, 18.8750}, {5492, 17.0000}, {99701, 16.5000}, {27236, 16.5000}, {47451, 16.0000}}
	greedyRef := []int64{1784, 21283, 10249, 10991, 3964, 1317, 1603, 51199, 70972, 35805, 6143, 2478, 24701, 10991, 63233, 1307}
	dev := device.CPU()
	if device.CUDAAvailable() {
		g, err := device.CUDA(0)
		if err != nil {
			t.Fatal(err)
		}
		dev = g
	}
	m, err := LoadCausalLMFromHF("mistralai/Ministral-3-3B-Instruct-2512", dev, dtype.BF16)
	if err != nil {
		t.Fatal(err)
	}
	if c := m.Cfg; c.NumLayers != 26 || c.HeadDim != 128 || c.Llama4ScalingBeta != 0.1 || c.Llama4ScalingOrig != 16384 || c.RopeScaling == nil || c.RopeScaling.Type != "yarn" {
		t.Fatalf("config %+v", c)
	}
	cache := NewKVCache(m.NumLayers())
	row := lastLogits(t, m, ids, cache, dev)
	got := top5(row)
	if got[0] != ref[0].id {
		t.Errorf("top-1: got %d (%.3f), want %d (%.3f)", got[0], row[got[0]], ref[0].id, ref[0].logit)
	}
	for _, w := range ref {
		if d := row[w.id] - w.logit; d > 0.5 || d < -0.5 {
			t.Errorf("logit[%d] = %.3f, want %.3f (transformers BF16; tol 0.5)", w.id, row[w.id], w.logit)
		}
	}
	var greedy []int64
	for len(greedy) < len(greedyRef) {
		next := int64(top5(row)[0])
		greedy = append(greedy, next)
		row = lastLogits(t, m, []int64{next}, cache, dev)
	}
	agree := 0
	for agree < len(greedy) && greedy[agree] == greedyRef[agree] {
		agree++
	}
	t.Logf("greedy %v (first %d of %d agree with transformers BF16)", greedy, agree, len(greedy))
	if agree < 12 {
		t.Errorf("greedy %v diverges from transformers BF16 %v after %d tokens", greedy, greedyRef, agree)
	}
}

// TestMinistralTinyKeepsFP8: under 16-bit weight storage the FP8 linears
// stay F8E4M3 (F8WeightOnly + WScale) and give the logits of the BF16
// dequantize-at-load path, which differs only by the BF16 rounding of
// f32(w) · scale; the greedy continuation is the same.
func TestMinistralTinyKeepsFP8(t *testing.T) {
	ids := []int64{5, 17, 300, 42, 8, 499, 13, 77, 256, 3, 64, 250, 19, 6, 400, 41, 2, 90}
	devs := []device.Device{device.CPU()}
	if device.CUDAAvailable() {
		if g, err := device.CUDA(0); err == nil {
			devs = append(devs, g)
		}
	} else if g, err := device.WebGPU(0); err == nil {
		devs = append(devs, g)
	}
	for _, dev := range devs {
		t.Run(dev.String(), func(t *testing.T) {
			var kept *Llama
			if err := nn.WithWeightStorage16(dtype.BF16, func() error {
				var err error
				kept, err = LoadCausalLMFromHF("testdata/ministral/tiny", dev, dtype.F32)
				return err
			}); err != nil {
				t.Fatal(err)
			}
			for name, l := range llamaLinears(kept, "model.") {
				if !l.F8WeightOnly || l.W.DType() != dtype.F8E4M3 || l.WScale == 0 {
					t.Fatalf("%s: %v (weight-only FP8 %v, scale %v); want F8E4M3 kept", name, l.W.DType(), l.F8WeightOnly, l.WScale)
				}
			}
			// The dequantized path (F32 storage): the BF16-rounded weights,
			// as transformers forms them, at F32.
			widened, err := LoadCausalLMFromHF("testdata/ministral/tiny", dev, dtype.F32)
			if err != nil {
				t.Fatal(err)
			}
			if widened.Blocks[0].QProj.W.DType() != dtype.F32 {
				t.Fatalf("widened q_proj %v", widened.Blocks[0].QProj.W.DType())
			}
			kc, wc := NewKVCache(kept.NumLayers()), NewKVCache(widened.NumLayers())
			k, w := lastLogits(t, kept, ids, kc, dev), lastLogits(t, widened, ids, wc, dev)
			worst := maxAbsDiff(k, w)
			for range 6 {
				nk, nw := int64(top5(k)[0]), int64(top5(w)[0])
				if nk != nw {
					t.Fatalf("greedy: kept FP8 %d, dequantized %d", nk, nw)
				}
				k, w = lastLogits(t, kept, []int64{nk}, kc, dev), lastLogits(t, widened, []int64{nw}, wc, dev)
				worst = max(worst, maxAbsDiff(k, w))
			}
			t.Logf("max |Δ| vs the BF16-dequantized weights: %.3g", worst)
			if worst > 5e-3 {
				t.Errorf("kept FP8 logits differ from the dequantized model by %.3g", worst)
			}
		})
	}
}
