package models

import (
	"encoding/json"
	"math"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/ops"
	"github.com/sushvibez/light/safetensors"
	"github.com/sushvibez/light/tensor"
)

// aceFP8Folders writes the tiny looped LM (testdata/ace-music-lm/lm) in the
// layout of the release's lm-fp8 folder: every 2-D projection of the layers
// F8E4M3 with an F32 weight_scale per output row (absmax / 448, as
// compressed-tensors' channel strategy), the embedding and norms as they
// were, and the compressed-tensors quantization_config. It also writes the
// same model with the dequantized weights in F32, the reference.
func aceFP8Folders(t *testing.T) (fp8Dir, refDir string) {
	t.Helper()
	src := filepath.Join("testdata", "ace-music-lm", "lm")
	hf, _, err := safetensors.LoadFiles([]string{filepath.Join(src, "model.safetensors")}, device.CPU())
	if err != nil {
		t.Fatal(err)
	}
	root := t.TempDir()
	fp8Dir, refDir = filepath.Join(root, "lm-fp8"), filepath.Join(root, "lm-ref")
	q, ref := map[string]*tensor.Tensor{}, map[string]*tensor.Tensor{}
	quantized := 0
	for name, w := range hf {
		if !strings.Contains(name, ".layers.") || !strings.HasSuffix(name, "_proj.weight") && !strings.Contains(name, "in_proj_") || w.Rank() != 2 {
			q[name], ref[name] = w, w
			continue
		}
		w32, err := ops.Cast(w, dtype.F32)
		if err != nil {
			t.Fatal(err)
		}
		rows, cols := w.Dim(0), w.Dim(1)
		v := tensor.MustSlice[float32](w32)
		scale := make([]float32, rows)
		scaled := make([]float32, rows*cols)
		for r := range rows {
			peak := float32(0)
			for _, x := range v[r*cols : (r+1)*cols] {
				peak = max(peak, float32(math.Abs(float64(x))))
			}
			scale[r] = max(peak/448, 1e-12)
			for c := range cols {
				scaled[r*cols+c] = v[r*cols+c] / scale[r]
			}
		}
		st, err := tensor.New(scaled, []int{rows, cols}, device.CPU())
		if err != nil {
			t.Fatal(err)
		}
		codes, err := ops.Cast(st, dtype.F8E4M3)
		if err != nil {
			t.Fatal(err)
		}
		wide, err := ops.Cast(codes, dtype.F32)
		if err != nil {
			t.Fatal(err)
		}
		deq := tensor.MustSlice[float32](wide)
		for r := range rows {
			for c := range cols {
				deq[r*cols+c] *= scale[r]
			}
		}
		sc, err := tensor.New(scale, []int{rows, 1}, device.CPU())
		if err != nil {
			t.Fatal(err)
		}
		dq, err := tensor.New(deq, []int{rows, cols}, device.CPU())
		if err != nil {
			t.Fatal(err)
		}
		q[name], q[strings.TrimSuffix(name, ".weight")+".weight_scale"], ref[name] = codes, sc, dq
		quantized++
	}
	if quantized < 24*5 {
		t.Fatalf("only %d projections quantized", quantized)
	}
	raw, err := os.ReadFile(filepath.Join(src, "config.json"))
	if err != nil {
		t.Fatal(err)
	}
	var cfg map[string]any
	if err := json.Unmarshal(raw, &cfg); err != nil {
		t.Fatal(err)
	}
	for _, d := range []string{fp8Dir, refDir} {
		for _, f := range []string{"config.json", "weights.safetensors"} {
			b, err := os.ReadFile(filepath.Join(src, "loop", f))
			if err != nil {
				t.Fatal(err)
			}
			if err := os.MkdirAll(filepath.Join(d, "loop"), 0o755); err != nil {
				t.Fatal(err)
			}
			if err := os.WriteFile(filepath.Join(d, "loop", f), b, 0o644); err != nil {
				t.Fatal(err)
			}
		}
	}
	write := func(dir string, ts map[string]*tensor.Tensor, c map[string]any) {
		f, err := os.Create(filepath.Join(dir, "model.safetensors"))
		if err != nil {
			t.Fatal(err)
		}
		if err := safetensors.Write(f, ts, map[string]string{"format": "pt"}); err != nil {
			t.Fatal(err)
		}
		if err := f.Close(); err != nil {
			t.Fatal(err)
		}
		b, err := json.Marshal(c)
		if err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(filepath.Join(dir, "config.json"), b, 0o644); err != nil {
			t.Fatal(err)
		}
	}
	write(refDir, ref, cfg)
	var qc any
	if err := json.Unmarshal([]byte(aceFP8QuantConfig), &qc); err != nil {
		t.Fatal(err)
	}
	cfg["quantization_config"] = qc
	write(fp8Dir, q, cfg)
	return fp8Dir, refDir
}

// The release's lm-fp8 quantization_config.
const aceFP8QuantConfig = `{"config_groups": {"group_0": {"format": "float-quantized",
 "input_activations": {"num_bits": 8, "type": "float", "symmetric": true, "strategy": "token", "dynamic": true},
 "output_activations": null, "targets": ["Linear"],
 "weights": {"num_bits": 8, "type": "float", "symmetric": true, "strategy": "channel", "dynamic": false}}},
 "format": "float-quantized", "ignore": ["lm_head", "re:^mtp.*"], "kv_cache_scheme": null,
 "quant_method": "compressed-tensors", "quantization_status": "compressed", "version": "0.17.0"}`

// TestAceMusicLMFP8FolderMatchesDequantized loads the lm-fp8 layout: the
// projections stay F8E4M3 with their per-row scales, and the looped LM's
// prompt and cached steps match the same model with the dequantized weights
// in F32 on the CPU (the loader check). On CUDA (F32) the tiny random model
// is chaotic: the dequantized model itself lands 0.7 to 4 % off its CPU
// logits (summation order, amplified over 32 logical layers). There the FP8
// folder must stay within twice that gap of the CPU logits at every step,
// which a wrong scale or layout would not.
func TestAceMusicLMFP8FolderMatchesDequantized(t *testing.T) {
	fp8Dir, refDir := aceFP8Folders(t)
	steps := [][]int64{{3, 17, 5, 40, 2, 9, 11}, {7}, {21}, {4}}
	logits := func(dir string, dev device.Device, fp8 bool) [][]float32 {
		t.Helper()
		m, err := LoadAceMusicLM(dir, dev, dtype.F32, 0)
		if err != nil {
			t.Fatal(err)
		}
		if fp8 {
			b0, b3 := m.Blocks[0], m.Blocks[3]
			for name, l := range map[string]*struct {
				w   dtype.DType
				row bool
			}{
				"in_proj_qkv": {b0.InQKV.W.DType(), b0.InQKV.WBlockScale != nil && b0.InQKV.WBlock[0] == 1},
				"in_proj_a":   {b0.InA.W.DType(), b0.InA.WBlockScale != nil},
				"q_proj":      {b3.QProj.W.DType(), b3.QProj.WBlockScale != nil},
				"down_proj":   {b3.Down.W.DType(), b3.Down.WBlockScale != nil},
			} {
				if l.w != dtype.F8E4M3 || !l.row {
					t.Fatalf("%s: %v, per-row scale %v; want F8E4M3 with per-row scales", name, l.w, l.row)
				}
			}
		}
		c := NewKVCache(m.NumLayers())
		var out [][]float32
		for _, in := range steps {
			l, err := m.lastLogits(in, c)
			if err != nil {
				t.Fatal(err)
			}
			out = append(out, l)
		}
		return out
	}
	rel := func(got, want []float32) float64 {
		worst, peak := 0.0, 0.0
		for i := range got {
			worst = max(worst, math.Abs(float64(got[i]-want[i])))
			peak = max(peak, math.Abs(float64(want[i])))
		}
		return worst / peak
	}
	cpuRef := logits(refDir, device.CPU(), false)
	t.Run("cpu-f32", func(t *testing.T) {
		for s, got := range logits(fp8Dir, device.CPU(), true) {
			e := rel(got, cpuRef[s])
			t.Logf("step %d: max error %.3g of the peak", s, e)
			if !(e <= 1e-5) {
				t.Errorf("step %d: max error %.3g of the peak (limit 1e-05)", s, e)
			}
		}
	})
	t.Run("cuda-f32", func(t *testing.T) {
		if !device.CUDAAvailable() {
			t.Skip("no CUDA")
		}
		gpu, err := device.CUDA(0)
		if err != nil {
			t.Skip(err)
		}
		gpuRef := logits(refDir, gpu, false)
		for s, got := range logits(fp8Dir, gpu, true) {
			e, floor := rel(got, cpuRef[s]), rel(gpuRef[s], cpuRef[s])
			t.Logf("step %d: FP8 %.3g off the CPU, the dequantized model %.3g", s, e, floor)
			if !(e <= 2*floor+1e-5) {
				t.Errorf("step %d: FP8 %.3g off the CPU logits, over twice the dequantized model's %.3g", s, e, floor)
			}
		}
	})
}
