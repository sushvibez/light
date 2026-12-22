package models

import (
	"math"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/internal/testtmp"
	"github.com/sushvibez/light/nn"
	"github.com/sushvibez/light/safetensors"
	"github.com/sushvibez/light/tensor"
)

// A tiny FP8 expert (diffusion/testdata/wan22-a14b-tiny-pipe/fp8/
// transformer, make_wan_fp8_real.py) rewritten as one file in the Wan
// repo's naming as ComfyUI ships its fp8_scaled checkpoints
// (model.diffusion_model. prefix, self_attn / cross_attn, norm3,
// head.head, <name>.scale_weight, scale_input and a scaled_fp8 marker, F16
// biases): loaded from the file with the folder's config, kept at 8 bits,
// resident and streamed, it computes what the folder does.
func TestWanTransformerOriginalSingleFile(t *testing.T) {
	src := "../diffusion/testdata/wan22-a14b-tiny-pipe/fp8/transformer"
	hf, err := loadCheckpointTensors(src)
	if err != nil {
		t.Fatal(err)
	}
	back := [][2]string{ // diffusers -> Wan repo names
		{"condition_embedder.time_embedder.linear_1", "time_embedding.0"},
		{"condition_embedder.time_embedder.linear_2", "time_embedding.2"},
		{"condition_embedder.text_embedder.linear_1", "text_embedding.0"},
		{"condition_embedder.text_embedder.linear_2", "text_embedding.2"},
		{"condition_embedder.time_proj", "time_projection.1"},
		{"attn2", "cross_attn"}, {"attn1", "self_attn"},
		{".to_out.0.", ".o."}, {".to_q.", ".q."}, {".to_k.", ".k."}, {".to_v.", ".v."},
		{"ffn.net.0.proj", "ffn.0"}, {"ffn.net.2", "ffn.2"}, {"norm2", "norm3"},
		{"proj_out", "head.head"}, {".weight_scale", ".scale_weight"},
	}
	out := map[string]*tensor.Tensor{}
	one, err := tensor.New([]float32{1}, []int{}, device.CPU())
	if err != nil {
		t.Fatal(err)
	}
	for k, v := range hf {
		n := k
		for _, r := range back {
			n = strings.ReplaceAll(n, r[0], r[1])
		}
		switch {
		case n == "scale_shift_table":
			n = "head.modulation"
		case strings.HasSuffix(n, ".scale_shift_table"):
			n = strings.TrimSuffix(n, "scale_shift_table") + "modulation"
		}
		if v.DType() == dtype.F32 && strings.HasSuffix(n, ".bias") {
			if v, err = castCPU(v, dtype.F16); err != nil {
				t.Fatal(err)
			}
		}
		if strings.HasSuffix(n, ".scale_weight") {
			out[strings.TrimSuffix(n, ".scale_weight")+".scale_input"] = one
		}
		out["model.diffusion_model."+n] = v
	}
	marker, err := tensor.Zeros(dtype.F8E4M3, []int{0}, device.CPU())
	if err != nil {
		t.Fatal(err)
	}
	out["scaled_fp8"] = marker
	file := filepath.Join(testtmp.Dir(t), "wan_tiny_high_noise_fp8_scaled.safetensors")
	f, err := os.Create(file)
	if err != nil {
		t.Fatal(err)
	}
	if err := safetensors.Write(f, out, nil); err != nil {
		t.Fatal(err)
	}
	f.Close()

	cfg, err := ReadWanConfig(src)
	if err != nil {
		t.Fatal(err)
	}
	x, err := tensor.Rand(dtype.F32, []int{1, cfg.InChannels, 3, 8, 12}, device.CPU())
	if err != nil {
		t.Fatal(err)
	}
	txt, err := tensor.Rand(dtype.F32, []int{1, 16, cfg.TextDim}, device.CPU())
	if err != nil {
		t.Fatal(err)
	}
	fwd := func(path string, o WanTransformerLoadOptions) []float32 {
		o.KeepFP8 = true
		m, err := LoadWanTransformerOpts(path, device.CPU(), o)
		if err != nil {
			t.Fatal(err)
		}
		if len(m.Blocks) > 0 && m.Blocks[0].Attn1.Q.W.DType() != dtype.F8E4M3 {
			t.Fatalf("weights %v, want F8E4M3", m.Blocks[0].Attn1.Q.W.DType())
		}
		y, err := m.Forward(x, []float32{900}, txt)
		if err != nil {
			t.Fatal(err)
		}
		if y, err = y.Contiguous(); err != nil {
			t.Fatal(err)
		}
		return tensor.MustSlice[float32](y)
	}
	want := fwd(src, WanTransformerLoadOptions{})
	for name, o := range map[string]WanTransformerLoadOptions{
		"resident": {ConfigDir: src},
		"streamed": {ConfigDir: src, Stream: true, Resident: 1, Slots: 1},
	} {
		got := fwd(file, o)
		var md float64
		for i := range want {
			md = math.Max(md, math.Abs(float64(got[i]-want[i])))
		}
		// The biases went through F16.
		if md > 1e-3 {
			t.Errorf("%s: max diff %.3g from the folder", name, md)
		}
		t.Logf("%s: max diff %.3g", name, md)
	}
	if _, err := LoadWanTransformerOpts(file, device.CPU(), WanTransformerLoadOptions{}); err == nil {
		t.Error("a single file without ConfigDir: no error")
	}
}

// HostCast narrows a streamed F32 checkpoint's block weights to BF16 once
// into host memory: the forward passes equal the per-load narrowing bit
// for bit (CPU, WebGPU), resident blocks are left alone, and the stream
// counters see the blocks built and the bytes cast.
func TestWanStreamHostCast(t *testing.T) {
	const dir = "../diffusion/testdata/wan22-a14b-tiny-pipe/transformer" // F32
	cfg, err := ReadWanConfig(dir)
	if err != nil {
		t.Fatal(err)
	}
	devs := []device.Device{device.CPU()}
	if g, err := device.WebGPU(0); err == nil {
		devs = append(devs, g)
	}
	for _, dev := range devs {
		x, err := tensor.Rand(dtype.F32, []int{1, cfg.InChannels, 3, 8, 12}, dev)
		if err != nil {
			t.Fatal(err)
		}
		txt, err := tensor.Rand(dtype.F32, []int{1, 16, cfg.TextDim}, dev)
		if err != nil {
			t.Fatal(err)
		}
		fwd := func(cast bool) ([]float32, WanStreamStats) {
			var m *WanTransformer
			if err := nn.WithWeightStorage16(dtype.BF16, func() (err error) {
				m, err = LoadWanTransformerOpts(dir, dev, WanTransformerLoadOptions{Stream: true, Resident: 1, Slots: 1, HostCast: cast})
				return
			}); err != nil {
				t.Fatal(err)
			}
			var y *tensor.Tensor
			for range 2 {
				if y, err = m.Forward(x, []float32{900}, txt); err != nil {
					t.Fatal(err)
				}
			}
			if y, err = y.To(device.CPU()); err != nil {
				t.Fatal(err)
			}
			return tensor.MustSlice[float32](y), m.StreamStats()
		}
		want, _ := fwd(false)
		got, st := fwd(true)
		for i := range want {
			if got[i] != want[i] {
				t.Fatalf("%v: element %d: host-cast %g, per-load cast %g", dev, i, got[i], want[i])
			}
		}
		// One streamed block of the two: its eight 2-D weights (D x D or D x FFN) at 2 bytes.
		D := int64(cfg.inner())
		wantBytes := 2 * (8*D*D + 2*D*int64(cfg.FFNDim))
		if st.CastBytes != wantBytes || st.Loads < 1 {
			t.Errorf("%v: cast %d bytes (want %d), %d blocks built", dev, st.CastBytes, wantBytes, st.Loads)
		}
		t.Logf("%v: host-cast = per-load cast over %d values; %d bytes cast, %d blocks built", dev, len(want), st.CastBytes, st.Loads)
	}
}
