package models

import (
	"encoding/json"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/tensor"
)

// TestQwenImageScaledFP8MatchesDiffusers loads the tiny Qwen-Image
// transformer from one scaled-FP8 .safetensors file in each published
// layout (scripts/verify/make_qwenimage_fp8_tiny.py: lightx2v's per-row
// weight_scale with BF16 outer layers, ComfyUI's per-tensor scale_weight
// with the scaled_fp8 marker) and checks it against diffusers on the
// dequantized weights: kept at 8 bits (resident and streamed) and
// dequantized at load, on CPU and WebGPU.
func TestQwenImageScaledFP8MatchesDiffusers(t *testing.T) {
	var in struct {
		Shapes [][3]int  `json:"shapes"`
		ImageF []float32 `json:"image"`
		TextF  []float32 `json:"text"`
		L      int       `json:"text_len"`
		T      float32   `json:"timestep"`
	}
	b, err := os.ReadFile("testdata/qwenimage-tiny.json")
	if err != nil {
		t.Fatal(err)
	}
	if err := json.Unmarshal(b, &in); err != nil {
		t.Fatal(err)
	}
	var ref map[string][]float32
	if b, err = os.ReadFile("testdata/qwenimage-fp8-tiny/ref.json"); err != nil {
		t.Fatal(err)
	}
	if err := json.Unmarshal(b, &ref); err != nil {
		t.Fatal(err)
	}
	modes := []struct {
		name string
		o    FluxTransformerLoadOptions
	}{
		{"fp8", FluxTransformerLoadOptions{KeepFP8: true}},
		{"fp8-stream", FluxTransformerLoadOptions{KeepFP8: true, Stream: true}},
		{"dequantized", FluxTransformerLoadOptions{}},
	}
	for _, dev := range testDevices() {
		for _, layout := range []string{"lightx2v", "comfy"} {
			for _, mode := range modes {
				t.Run(fmt.Sprintf("%s/%s/%s", dev, layout, mode.name), func(t *testing.T) {
					file := filepath.Join("testdata/qwenimage-fp8-tiny", layout+".safetensors")
					q, err := LoadQwenImageTransformerFile("testdata/qwenimage-tiny", file, dev, mode.o)
					if err != nil {
						t.Fatal(err)
					}
					if mode.name == "fp8" {
						l := q.Flux.Double[0].Img.Q
						switch {
						case l.W.DType() != dtype.F8E4M3:
							t.Errorf("block weight %v, want F8E4M3 kept", l.W.DType())
						case layout == "lightx2v" && (l.WBlockScale == nil || l.WBlockScale.Dim(0) != l.W.Dim(0) || l.WBlock != [2]int{1, l.W.Dim(1)}):
							t.Errorf("block weight: want a per-row scale, got WBlockScale %v block %v", l.WBlockScale, l.WBlock)
						case layout == "comfy" && (l.WBlockScale != nil || l.WScale == 0):
							t.Errorf("block weight: want a per-tensor scale, got %g", l.WScale)
						}
						// lightx2v leaves the outer layers BF16: held at the storage dtype.
						want := dtype.F8E4M3
						if layout == "lightx2v" {
							want = dtype.F32
						}
						if got := q.Flux.XEmbed.W.DType(); got != want {
							t.Errorf("img_in weight %v, want %v", got, want)
						}
					}
					S := len(in.ImageF) / 16
					x, err := tensor.New(in.ImageF, []int{1, S, 16}, dev)
					if err != nil {
						t.Fatal(err)
					}
					txt, err := tensor.New(in.TextF, []int{1, in.L, 24}, dev)
					if err != nil {
						t.Fatal(err)
					}
					for _, zero := range []bool{false, true} {
						q.Cfg.ZeroCondT = zero
						v, err := q.Forward(QwenImageInputs{Image: x, Shapes: in.Shapes, Text: txt, Timestep: in.T})
						if err != nil {
							t.Fatal(err)
						}
						cpu, err := v.To(device.CPU())
						if err != nil {
							t.Fatal(err)
						}
						got := tensor.MustSlice[float32](cpu)
						key := layout
						if zero {
							key += "_zero_cond"
						}
						want := ref[key]
						if len(got) != len(want) {
							t.Fatalf("zero_cond_t %v: %d values, want %d", zero, len(got), len(want))
						}
						worst, scale := 0.0, 0.0
						for i := range got {
							worst = math.Max(worst, math.Abs(float64(got[i]-want[i])))
							scale = math.Max(scale, math.Abs(float64(want[i])))
						}
						t.Logf("zero_cond_t %v: max |diff| %.2g of values up to %.3g", zero, worst, scale)
						if worst > 1e-4*scale {
							t.Errorf("zero_cond_t %v: max |diff| %g, values up to %g", zero, worst, scale)
						}
					}
				})
			}
		}
	}
}

// TestQwenImageFP8HeaderNames maps the real headers of lightx2v's
// scaled-FP8 Qwen-Image-Edit files (testdata/qwenimage-fp8-headers.json,
// scripts/verify/qwenimage_fp8_headers.py: 2511, 2511 with Lightning
// merged, 2509 in ComfyUI's layout) to FluxTransformer's names: every key
// is read by the loader or deliberately dropped, every layer is complete,
// and every FP8 weight has a scale the loader takes (per row for 2511,
// per tensor for 2509).
func TestQwenImageFP8HeaderNames(t *testing.T) {
	var files []struct {
		File    string                        `json:"file"`
		Blocks  int                           `json:"blocks"`
		Count   int                           `json:"count"`
		Tensors map[string][2]json.RawMessage `json:"tensors"`
	}
	b, err := os.ReadFile("testdata/qwenimage-fp8-headers.json")
	if err != nil {
		t.Fatal(err)
	}
	if err := json.Unmarshal(b, &files); err != nil {
		t.Fatal(err)
	}
	type info struct {
		dt    string
		shape []int
	}
	for _, f := range files {
		t.Run(f.File, func(t *testing.T) {
			hdr := map[string]info{}
			for k, v := range f.Tensors {
				var in info
				if err := json.Unmarshal(v[0], &in.dt); err != nil {
					t.Fatal(err)
				}
				if err := json.Unmarshal(v[1], &in.shape); err != nil {
					t.Fatal(err)
				}
				if rest, ok := strings.CutPrefix(k, "transformer_blocks.0."); ok {
					for i := 0; i < f.Blocks; i++ {
						hdr[fmt.Sprintf("transformer_blocks.%d.%s", i, rest)] = in
					}
					continue
				}
				hdr[k] = in
			}
			if len(hdr) != f.Count {
				t.Fatalf("%d tensors expanded, the file has %d", len(hdr), f.Count)
			}
			mapped := map[string]info{}
			dropped := 0
			for k, in := range hdr {
				n := QwenImageFluxKey(k)
				if n == "" {
					dropped++
					continue
				}
				if _, dup := mapped[n]; dup {
					t.Fatalf("%s: two keys map to %s", k, n)
				}
				mapped[n] = in
			}
			// What the loader reads (fluxFromTensors, loadFluxDouble, qwenImageFromTensors).
			lins := []string{"x_embedder", "context_embedder", "time_text_embed.timestep_embedder.linear_1",
				"time_text_embed.timestep_embedder.linear_2", "norm_out.linear", "proj_out"}
			norms := []string{"txt_norm"}
			for i := 0; i < f.Blocks; i++ {
				p := fmt.Sprintf("transformer_blocks.%d.", i)
				for _, s := range []string{"norm1.linear", "norm1_context.linear", "attn.to_q", "attn.to_k", "attn.to_v",
					"attn.add_q_proj", "attn.add_k_proj", "attn.add_v_proj", "attn.to_out.0", "attn.to_add_out",
					"ff.net.0.proj", "ff.net.2", "ff_context.net.0.proj", "ff_context.net.2"} {
					lins = append(lins, p+s)
				}
				for _, s := range []string{"attn.norm_q", "attn.norm_k", "attn.norm_added_q", "attn.norm_added_k"} {
					norms = append(norms, p+s)
				}
			}
			used := map[string]bool{}
			fp8, perRow := 0, 0
			for _, l := range lins {
				w, ok := mapped[l+".weight"]
				if !ok || len(w.shape) != 2 {
					t.Fatalf("%s.weight: missing or not 2-D (%v)", l, w.shape)
				}
				if _, ok := mapped[l+".bias"]; !ok {
					t.Fatalf("%s.bias missing", l)
				}
				used[l+".weight"], used[l+".bias"] = true, true
				var scales []string
				for _, s := range []string{".weight_scale", ".scale_weight"} {
					if _, ok := mapped[l+s]; ok {
						scales = append(scales, l+s)
						used[l+s] = true
					}
				}
				switch {
				case w.dt == "F8_E4M3":
					if len(scales) != 1 {
						t.Fatalf("%s: FP8 weight with scales %v", l, scales)
					}
					s := mapped[scales[0]]
					row, err := fp8ScaleIsPerRow(s.shape, w.shape[0])
					if err != nil {
						t.Fatalf("%s: %v", scales[0], err)
					}
					if s.dt != "BF16" && s.dt != "F32" {
						t.Errorf("%s: scale dtype %s", scales[0], s.dt)
					}
					fp8++
					if row {
						perRow++
					}
				case w.dt == "BF16" || w.dt == "F32":
					if len(scales) != 0 {
						t.Errorf("%s: %s weight with scales %v", l, w.dt, scales)
					}
				default:
					t.Errorf("%s.weight: dtype %s", l, w.dt)
				}
			}
			for _, n := range norms {
				if _, ok := mapped[n+".weight"]; !ok {
					t.Fatalf("%s.weight missing", n)
				}
				used[n+".weight"] = true
			}
			for n := range mapped {
				if !used[n] {
					t.Errorf("%s: not read by the loader", n)
				}
			}
			blockLins := 14 * f.Blocks
			comfy := strings.Contains(f.File, "2509")
			switch {
			case comfy && (fp8 != len(lins) || perRow != 0 || dropped != 1):
				t.Errorf("ComfyUI layout: %d FP8 weights of %d, %d per row, %d keys dropped; want all per tensor and the marker dropped", fp8, len(lins), perRow, dropped)
			case !comfy && (fp8 != blockLins || perRow != blockLins || dropped != 0):
				t.Errorf("lightx2v layout: %d FP8 weights (%d per row), %d keys dropped; want the %d block weights per row", fp8, perRow, dropped, blockLins)
			}
			t.Logf("%d tensors: %d linears, %d FP8 (%d per-row scales), %d dropped", len(hdr), len(lins), fp8, perRow, dropped)
		})
	}
}
