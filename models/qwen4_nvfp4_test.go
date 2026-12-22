package models

import (
	"encoding/json"
	"fmt"
	"github.com/sushvibez/light/internal/testfix"
	"github.com/sushvibez/light/internal/testtmp"
	"math"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"testing"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/ops"
	"github.com/sushvibez/light/safetensors"
	"github.com/sushvibez/light/tensor"
)

// writeQwen4NVFP4 writes two checkpoints made from the tiny Qwen4 under
// dir/nvfp4 and dir/dense: the first laid out as RadixArk/Qwen4-35B-A3B-NVFP4
// (Model Optimizer: per-expert NVFP4 weight / weight_scale / weight_scale_2 /
// input_scale, the n-gram table FP8 with an F32 scale, a modelopt
// quantization_config), the second the same model with BF16 fused experts
// holding the NVFP4 values widened. Every global scale is a power of two, so
// the widened values are exact in BF16: the two hold the same model.
func writeQwen4NVFP4(t *testing.T, dir string) (nvfp4, dense string) {
	t.Helper()
	hf, meta, err := safetensors.LoadFiles([]string{filepath.Join(qwen4Tiny, "model.safetensors")}, device.CPU())
	if err != nil {
		t.Fatal(err)
	}
	q, d := map[string]*tensor.Tensor{}, map[string]*tensor.Tensor{}
	f32 := func(x *tensor.Tensor) *tensor.Tensor {
		y, err := ops.Cast(x, dtype.F32)
		if err == nil {
			y, err = y.Contiguous()
		}
		if err != nil {
			t.Fatal(err)
		}
		return y
	}
	pow2 := func(amax float64) float32 { return float32(math.Exp2(math.Floor(math.Log2(amax / (6 * 448))))) }
	// quant rounds one stack of matrices (E, N, K) with a power-of-two global
	// scale each.
	quant := func(w *tensor.Tensor) (ops.NVFP4Weight, *tensor.Tensor) {
		vals := tensor.MustSlice[float32](w)
		E, per := w.Dim(0), w.Dim(1)*w.Dim(2)
		g := make([]float32, E)
		for e := range E {
			var amax float64
			for _, v := range vals[e*per : (e+1)*per] {
				amax = math.Max(amax, math.Abs(float64(v)))
			}
			g[e] = pow2(amax)
		}
		nv, err := ops.QuantizeNVFP4(w, g)
		if err != nil {
			t.Fatal(err)
		}
		wide, err := ops.DequantNVFP4(nv)
		if err != nil {
			t.Fatal(err)
		}
		return nv, wide
	}
	slice := func(w ops.NVFP4Weight, e int) (codes, scales, global *tensor.Tensor) {
		pick := func(x *tensor.Tensor) *tensor.Tensor {
			y, err := x.Narrow(0, e, 1)
			if err == nil {
				y, err = y.Contiguous()
			}
			if err == nil {
				y, err = y.Reshape(x.Shape().Dims()[1:]...)
			}
			if err != nil {
				t.Fatal(err)
			}
			return y
		}
		g, err := tensor.New([]float32{tensor.MustSlice[float32](pick(w.Global))[0]}, []int{}, device.CPU())
		if err != nil {
			t.Fatal(err)
		}
		return pick(w.Codes), pick(w.Scales), g
	}
	one, err := tensor.New([]float32{1}, []int{}, device.CPU())
	if err != nil {
		t.Fatal(err)
	}
	for name, x := range hf {
		switch {
		case strings.HasSuffix(name, "mlp.experts.gate_up_proj") && !strings.HasPrefix(name, "mtp."):
			p := strings.TrimSuffix(name, "gate_up_proj")
			gu := f32(x)
			I := gu.Dim(1) / 2
			var wides []*tensor.Tensor
			var parts []ops.NVFP4Weight
			for _, half := range []int{0, 1} {
				h, err := gu.Narrow(1, half*I, I)
				if err == nil {
					h, err = h.Contiguous()
				}
				if err != nil {
					t.Fatal(err)
				}
				nv, wide := quant(h)
				parts, wides = append(parts, nv), append(wides, wide)
			}
			for e := range gu.Dim(0) {
				for i, proj := range []string{"gate_proj", "up_proj"} {
					c, s, g := slice(parts[i], e)
					pe := p + strconv.Itoa(e) + "." + proj
					q[pe+".weight"], q[pe+".weight_scale"], q[pe+".weight_scale_2"], q[pe+".input_scale"] = c, s, g, one
				}
			}
			wide, err := ops.Concat(wides, 1)
			if err == nil {
				d[name], err = ops.Cast(wide, dtype.BF16)
			}
			if err != nil {
				t.Fatal(err)
			}
		case strings.HasSuffix(name, "mlp.experts.down_proj") && !strings.HasPrefix(name, "mtp."):
			p := strings.TrimSuffix(name, "down_proj")
			nv, wide := quant(f32(x))
			for e := range x.Dim(0) {
				c, s, g := slice(nv, e)
				pe := p + strconv.Itoa(e) + ".down_proj"
				q[pe+".weight"], q[pe+".weight_scale"], q[pe+".weight_scale_2"], q[pe+".input_scale"] = c, s, g, one
			}
			if d[name], err = ops.Cast(wide, dtype.BF16); err != nil {
				t.Fatal(err)
			}
		case strings.Contains(name, "ngram_embedding.shard_"):
			// FP8 rows with a power-of-two scale: F32 in the NVFP4 file, BF16 in the other.
			v := tensor.MustSlice[float32](f32(x))
			var amax float64
			for _, f := range v {
				amax = math.Max(amax, math.Abs(float64(f)))
			}
			sc := float32(math.Exp2(math.Ceil(math.Log2(amax / 448))))
			codes := make([]byte, len(v))
			for i, f := range v {
				codes[i] = byte(dtype.F8FromF32(f / sc))
			}
			c, err := tensor.FromBytes(codes, dtype.F8E4M3, x.Shape().Dims(), device.CPU())
			if err != nil {
				t.Fatal(err)
			}
			q[name], d[name] = c, c
			p := name[:strings.Index(name, "shard_")]
			sq, err := tensor.New([]float32{sc}, []int{1}, device.CPU())
			if err != nil {
				t.Fatal(err)
			}
			sd, err := ops.Cast(sq, dtype.BF16)
			if err != nil {
				t.Fatal(err)
			}
			q[p+"weight_scale"], q[p+"input_scale"], d[p+"weight_scale"] = sq, one, sd
		default:
			q[name], d[name] = x, x
		}
	}
	raw, err := os.ReadFile(filepath.Join(qwen4Tiny, "config.json"))
	if err != nil {
		t.Fatal(err)
	}
	var cfg map[string]any
	if err := json.Unmarshal(raw, &cfg); err != nil {
		t.Fatal(err)
	}
	write := func(sub string, tensors map[string]*tensor.Tensor, c map[string]any) string {
		out := filepath.Join(dir, sub)
		if err := os.MkdirAll(out, 0o755); err != nil {
			t.Fatal(err)
		}
		f, err := os.Create(filepath.Join(out, "model.safetensors"))
		if err != nil {
			t.Fatal(err)
		}
		if err := safetensors.Write(f, tensors, meta); err != nil {
			t.Fatal(err)
		}
		if err := f.Close(); err != nil {
			t.Fatal(err)
		}
		b, err := json.MarshalIndent(c, "", " ")
		if err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(filepath.Join(out, "config.json"), b, 0o644); err != nil {
			t.Fatal(err)
		}
		return out
	}
	dense = write("dense", d, cfg)
	layers := map[string]any{}
	n := int(cfg["text_config"].(map[string]any)["num_hidden_layers"].(float64))
	for i := range n {
		layers[fmt.Sprintf("model.language_model.layers.%d.mlp.experts", i)] = map[string]any{"quant_algo": "NVFP4", "group_size": 16}
	}
	cfg["quantization_config"] = map[string]any{"quant_method": "modelopt", "quant_algo": "MIXED_PRECISION",
		"producer": map[string]any{"name": "modelopt"}, "quantized_layers": layers}
	return write("nvfp4", q, cfg), dense
}

// A Model Optimizer NVFP4 checkpoint loads with its routed experts 4-bit
// (nn.SparseMoE.GateUpFP4) and computes what the same model with the widened
// weights in BF16 computes: the reference's prompt in one forward and as a
// prefill and steps, F32 and BF16 activations, on every device.
func TestQwen4NVFP4MatchesWidened(t *testing.T) {
	testfix.Need(t)
	nvDir, denseDir := writeQwen4NVFP4(t, testtmp.Dir(t))
	ref := qwen4Ref(t)
	ids := tensor.MustSlice[int64](ref["bf16.ids"])
	devs := mtpTestDevices(t)
	if g, err := device.WebGPU(0); err == nil {
		devs = append(devs, g)
	}
	for _, dev := range devs {
		for _, dt := range []dtype.DType{dtype.F32, dtype.BF16} {
			t.Run(fmt.Sprintf("%v/%v", dev, dt), func(t *testing.T) {
				if device.IsWebGPU(dev) && dt == dtype.BF16 {
					t.Skip("Qwen4 needs ops WebGPU lacks at BF16 (concat)")
				}
				q := loadQwen4(t, nvDir, dev, dt)
				for i, b := range q.Blocks {
					if b.MoE != nil && (b.MoE.GateUpFP4 == nil || b.MoE.GateUp != nil) {
						t.Fatalf("layer %d: experts not NVFP4", i)
					}
				}
				want := qwen4Forward(t, loadQwen4(t, denseDir, dev, dt), ids, nil, dev)
				got := qwen4Forward(t, q, ids, nil, dev)
				cache := NewKVCache(q.NumLayers())
				steps := qwen4Forward(t, q, ids[:20], cache, dev)
				for _, id := range ids[20:] {
					steps = append(steps, qwen4Forward(t, q, []int64{id}, cache, dev)...)
				}
				var scale float64
				for _, v := range want {
					scale = math.Max(scale, math.Abs(float64(v)))
				}
				tol, tolMean := 2e-5*scale, 2e-6*scale
				if dt == dtype.BF16 {
					tol, tolMean = math.Inf(1), 0.02*scale // BF16 sums in another order: near ties flip routings
				} else if device.IsCUDA(dev) {
					// CUDA's tensor-core NVFP4 tiles (more than 64 token-expert
					// pairs: the prompt) round F32 activations to BF16, as
					// TestMoEGemmNVFP4 allows; later layers' routings can flip.
					tol, tolMean = math.Inf(1), 5e-3*scale
				}
				for name, g := range map[string][]float32{"one forward": got, "prefill and steps": steps} {
					most, mean := diffs(g, want)
					t.Logf("%s: largest difference %.3g, mean %.3g (logits up to %.3g)", name, most, mean, scale)
					if !(most <= tol) || !(mean <= tolMean) {
						t.Errorf("%s: largest difference %.3g, mean %.3g; want %.3g, %.3g", name, most, mean, tol, tolMean)
					}
				}
			})
		}
	}
}

func TestParseModelOpt(t *testing.T) {
	for _, c := range []struct {
		raw    string
		is, ok bool
	}{
		{``, false, true},
		{`{"quant_method": "fp8"}`, false, true},
		{`{"quant_method": "modelopt", "quant_algo": "NVFP4"}`, true, true},
		{`{"quant_method": "modelopt", "quant_algo": "MIXED_PRECISION", "quantized_layers": {"a.mlp.experts": {"quant_algo": "NVFP4", "group_size": 16}, "b.ngram_embedding": {"quant_algo": "FP8"}}}`, true, true},
		{`{"quant_method": "modelopt", "quant_algo": "W4A8_AWQ"}`, true, false},
		{`{"quant_method": "modelopt", "quantized_layers": {"a.q_proj": {"quant_algo": "FP8"}}}`, true, false},
		{`{"quant_method": "modelopt", "quantized_layers": {"a.mlp.experts": {"quant_algo": "NVFP4", "group_size": 32}}}`, true, false},
	} {
		is, err := parseModelOpt(json.RawMessage(c.raw))
		if is != c.is || (err == nil) != c.ok {
			t.Errorf("%s: modelopt %v, error %v; want %v, ok %v", c.raw, is, err, c.is, c.ok)
		}
	}
}
