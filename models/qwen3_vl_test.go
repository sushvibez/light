package models

import (
	"crypto/sha256"
	"encoding/binary"
	"encoding/hex"
	"encoding/json"
	"github.com/sushvibez/light/internal/testfix"
	"image/png"
	"math"
	"os"
	"slices"
	"testing"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/internal/testtmp"
	"github.com/sushvibez/light/tensor"
)

// A tiny random Qwen3-VL (deepstack after vision blocks 0 and 2,
// interleaved MRoPE [6, 5, 5]) against transformers F32
// (scripts/verify/make_qwen3vl_tiny.py): the Go preprocessor's patches, the
// merged and deepstack vision features (the tower runs on the Go patches,
// whose SHA-256 equals the processor's), the MRoPE positions, the prefill's
// last logits and 8 greedy decode steps' logits, on the CPU, WebGPU and CUDA.
func TestQwen3VLMatchesTransformers(t *testing.T) {
	testfix.Need(t)
	testQwen3VLTiny(t, testfix.Path("testdata/qwen3vl-tiny/"), true)
}

// The same on a tiny Qwen3-VL-MoE (qwen3_vl_moe: 8 experts top-2 on
// decoder layers 1 and 3, the experts in the hub's transposed layout), on
// the CPU and CUDA: the Llama MoE router's ops.TopK has no WebGPU path.
func TestQwen3VLMoEMatchesTransformers(t *testing.T) {
	testfix.Need(t)
	testQwen3VLTiny(t, testfix.Path("testdata/qwen3vl-moe-tiny/"), false)
}

func testQwen3VLTiny(t *testing.T, dir string, webgpu bool) {
	raw, err := os.ReadFile(dir + "ref.json")
	if err != nil {
		t.Fatal(err)
	}
	var ref struct {
		IDs    []int64     `json:"ids"`
		Grid   [][3]int    `json:"grid_thw"`
		PVS    []int       `json:"pixel_values_shape"`
		PVSHA  string      `json:"pixel_values_sha256"`
		Pos    [3][]int64  `json:"position_ids"`
		Delta  int64       `json:"delta"`
		Last   []float64   `json:"last_logits"`
		Greedy []int64     `json:"greedy"`
		Steps  [][]float64 `json:"step_logits"`
	}
	if err := json.Unmarshal(raw, &ref); err != nil {
		t.Fatal(err)
	}
	wantMerged, wantDeep := readF32File(t, dir+"merged.f32"), readF32File(t, dir+"deepstack.f32")

	f, err := os.Open(dir + "image.png")
	if err != nil {
		t.Fatal(err)
	}
	img, err := png.Decode(f)
	f.Close()
	if err != nil {
		t.Fatal(err)
	}
	pv, grid, err := Qwen35ImagePatches(img, Qwen35ImageConfig{PatchSize: 16, TemporalPatchSize: 2, MergeSize: 2, MinPixels: 65536, MaxPixels: 16777216})
	if err != nil {
		t.Fatal(err)
	}
	pb := make([]byte, 4*len(pv))
	for i, v := range pv {
		binary.LittleEndian.PutUint32(pb[4*i:], math.Float32bits(v))
	}
	if sum := sha256.Sum256(pb); grid != ref.Grid[0] || hex.EncodeToString(sum[:]) != ref.PVSHA {
		t.Fatalf("preprocessing: grid %v (want %v), patches sha256 %x (want %s)", grid, ref.Grid[0], sum, ref.PVSHA)
	}

	maxDiff := func(got []float32, want []float64) float64 {
		md := 0.0
		for i := range want {
			md = math.Max(md, math.Abs(float64(got[i])-want[i]))
		}
		return md
	}
	f64 := func(v []float32) []float64 {
		out := make([]float64, len(v))
		for i, x := range v {
			out[i] = float64(x)
		}
		return out
	}
	devs := []device.Device{device.CPU()}
	if g, err := device.WebGPU(0); err == nil && webgpu {
		devs = append(devs, g)
	}
	if g, err := device.CUDA(0); err == nil {
		devs = append(devs, g)
	}
	for _, dev := range devs {
		vis, err := LoadQwen35VisionFromHF(dir, dev)
		if err != nil {
			t.Fatal(err)
		}
		lm, err := LoadCausalLMFromHF(dir, dev, dtype.F32)
		if err != nil {
			t.Fatal(err)
		}
		if !lm.IsQwen3VL() {
			t.Fatalf("loaded LM is not Qwen3-VL: %+v", lm.Cfg.MRoPESection)
		}
		x, err := tensor.New(pv, ref.PVS, dev)
		if err != nil {
			t.Fatal(err)
		}
		merged, deep, err := vis.ForwardDeepstack(x, ref.Grid)
		if err != nil {
			t.Fatal(err)
		}
		toCPU := func(v *tensor.Tensor) []float32 {
			c, err := v.To(device.CPU())
			if err != nil {
				t.Fatal(err)
			}
			return tensor.MustSlice[float32](c)
		}
		gm := toCPU(merged)
		var gd []float32
		for _, d := range deep {
			gd = append(gd, toCPU(d)...)
		}
		if len(gm) != len(wantMerged) || len(gd) != len(wantDeep) {
			t.Fatalf("%v: merged %d / deepstack %d values, want %d / %d", dev, len(gm), len(gd), len(wantMerged), len(wantDeep))
		}
		mdM, mdD := maxDiff(gm, f64(wantMerged)), maxDiff(gd, f64(wantDeep))
		t.Logf("%v: vision merged within %.3g, deepstack (%d layers) within %.3g", dev, mdM, len(deep), mdD)
		if mdM > 1e-4 || mdD > 1e-4 {
			t.Errorf("%v: vision features differ", dev)
		}

		pos, delta, err := Qwen35RopeIndex(ref.IDs, lm.Cfg.ImageTokenID, ref.Grid, vis.Cfg.SpatialMergeSize)
		if err != nil {
			t.Fatal(err)
		}
		for s := range 3 {
			if !slices.Equal(pos[s], ref.Pos[s]) {
				t.Fatalf("MRoPE stream %d: got %v want %v", s, pos[s], ref.Pos[s])
			}
		}
		if delta != ref.Delta {
			t.Fatalf("delta %d, want %d", delta, ref.Delta)
		}
		ids, err := tensor.New(ref.IDs, []int{1, len(ref.IDs)}, dev)
		if err != nil {
			t.Fatal(err)
		}
		cache := NewKVCache(lm.NumLayers())
		logits, err := lm.ForwardQwen3VL(ids, merged, deep, pos, cache)
		if err != nil {
			t.Fatal(err)
		}
		last := lastLogitsRow(t, logits)
		md := maxDiff(last, ref.Last)
		got5, want5 := top5(last), top5(toF32(ref.Last))
		t.Logf("%v: prefill top-5 %v (ref %v), last logits within %.3g", dev, got5, want5, md)
		if !slices.Equal(got5, want5) || md > 1e-4 {
			t.Errorf("%v: prefill differs", dev)
		}
		next := int64(got5[0])
		var gen []int64
		stepMD := 0.0
		for i := range ref.Greedy {
			gen = append(gen, next)
			p := int64(cache.Len) + delta
			tok, err := tensor.New([]int64{next}, []int{1, 1}, dev)
			if err != nil {
				t.Fatal(err)
			}
			lg, err := lm.ForwardQwen3VL(tok, nil, nil, [3][]int64{{p}, {p}, {p}}, cache)
			if err != nil {
				t.Fatal(err)
			}
			row := lastLogitsRow(t, lg)
			stepMD = math.Max(stepMD, maxDiff(row, ref.Steps[i]))
			next = int64(top5(row)[0])
		}
		t.Logf("%v: greedy %v (ref %v), step logits within %.3g", dev, gen, ref.Greedy, stepMD)
		if !slices.Equal(gen, ref.Greedy) || stepMD > 1e-4 {
			t.Errorf("%v: decode differs", dev)
		}
	}
}

func toF32(v []float64) []float32 {
	out := make([]float32, len(v))
	for i, x := range v {
		out[i] = float32(x)
	}
	return out
}

// The hub's Qwen3-VL configs (transformers 4.57, e.g. Qwen3-VL-2B-Instruct)
// keep mrope_section under text_config.rope_scaling, not rope_parameters:
// the loader must still see a Qwen3-VL decoder.
func TestQwen3VLHubConfig(t *testing.T) {
	dir := testtmp.Dir(t)
	const cfg = `{"architectures": ["Qwen3VLForConditionalGeneration"], "image_token_id": 151655, "model_type": "qwen3_vl",
 "text_config": {"head_dim": 128, "hidden_size": 2048, "intermediate_size": 6144, "max_position_embeddings": 262144,
  "model_type": "qwen3_vl_text", "num_attention_heads": 16, "num_hidden_layers": 28, "num_key_value_heads": 8,
  "rms_norm_eps": 1e-06, "rope_scaling": {"mrope_interleaved": true, "mrope_section": [24, 20, 20], "rope_type": "default"},
  "rope_theta": 5000000, "tie_word_embeddings": true, "vocab_size": 151936},
 "tie_word_embeddings": true, "vision_config": {"deepstack_visual_indexes": [5, 11, 17], "depth": 24}}`
	if err := os.WriteFile(dir+"/config.json", []byte(cfg), 0o644); err != nil {
		t.Fatal(err)
	}
	c, err := fetchLlamaConfig(dir)
	if err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(c.MRoPESection, []int{24, 20, 20}) || c.ImageTokenID != 151655 || c.RopeBase != 5e6 || !c.QKNorm || !c.TieEmbed {
		t.Fatalf("config: mrope %v image %d base %g qknorm %v tie %v", c.MRoPESection, c.ImageTokenID, c.RopeBase, c.QKNorm, c.TieEmbed)
	}
}
