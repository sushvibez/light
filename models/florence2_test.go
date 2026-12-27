package models

import (
	"encoding/json"
	"fmt"
	"github.com/sushvibez/light/internal/testfix"
	"github.com/sushvibez/light/internal/testtmp"
	"math"
	"os"
	"reflect"
	"slices"
	"strings"
	"testing"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/safetensors"
	"github.com/sushvibez/light/tensor"
)

// The checkpoint names of microsoft/Florence-2-base (its remote code) and
// florence-community/Florence-2-base (transformers) map to one layout.
func TestFlorence2Key(t *testing.T) {
	for _, c := range [][2]string{
		{"vision_tower.convs.0.proj.weight", "vision_tower.convs.0.conv.weight"},
		{"model.vision_tower.convs.0.conv.weight", "vision_tower.convs.0.conv.weight"},
		{"vision_tower.convs.2.norm.bias", "vision_tower.convs.2.norm.bias"},
		{"vision_tower.blocks.2.7.spatial_block.conv1.fn.dw.weight", "vision_tower.blocks.2.7.spatial_block.conv1.weight"},
		{"vision_tower.blocks.0.0.spatial_block.window_attn.norm.weight", "vision_tower.blocks.0.0.spatial_block.norm1.weight"},
		{"vision_tower.blocks.0.0.spatial_block.window_attn.fn.qkv.bias", "vision_tower.blocks.0.0.spatial_block.window_attn.qkv.bias"},
		{"vision_tower.blocks.0.0.channel_block.channel_attn.norm.bias", "vision_tower.blocks.0.0.channel_block.norm1.bias"},
		{"vision_tower.blocks.0.0.channel_block.channel_attn.fn.proj.weight", "vision_tower.blocks.0.0.channel_block.channel_attn.proj.weight"},
		{"vision_tower.blocks.0.0.channel_block.ffn.norm.weight", "vision_tower.blocks.0.0.channel_block.norm2.weight"},
		{"vision_tower.blocks.0.0.channel_block.ffn.fn.net.fc2.weight", "vision_tower.blocks.0.0.channel_block.ffn.fc2.weight"},
		{"model.vision_tower.blocks.0.0.channel_block.ffn.fc2.weight", "vision_tower.blocks.0.0.channel_block.ffn.fc2.weight"},
		{"image_pos_embed.row_embeddings.weight", "multi_modal_projector.image_position_embed.row_embeddings.weight"},
		{"image_proj_norm.bias", "multi_modal_projector.image_proj_norm.bias"},
		{"visual_temporal_embed.pos_idx_to_embed", "multi_modal_projector.visual_temporal_embed.pos_idx_to_embed"},
		{"model.multi_modal_projector.image_projection.weight", "multi_modal_projector.image_projection.weight"},
		{"language_model.model.decoder.layers.3.encoder_attn.k_proj.weight", "language_model.decoder.layers.3.encoder_attn.k_proj.weight"},
		{"model.language_model.decoder.layers.3.encoder_attn.k_proj.weight", "language_model.decoder.layers.3.encoder_attn.k_proj.weight"},
		{"language_model.model.shared.weight", "language_model.shared.weight"},
		{"language_model.final_logits_bias", "final_logits_bias"},
	} {
		if got := florence2Key(c[0]); got != c[1] {
			t.Errorf("%s -> %s, want %s", c[0], got, c[1])
		}
	}
}

// florence-community/Florence-2-* hold forced_eos_token_id only in
// generation_config.json: without it the last of max_new_tokens was not
// forced to </s> (the real-weight run parted from transformers there).
func TestFlorence2ConfigReadsGenerationConfig(t *testing.T) {
	testfix.Need(t)
	raw, err := os.ReadFile(testfix.Path("testdata/florence2-tiny/config.json"))
	if err != nil {
		t.Fatal(err)
	}
	var j map[string]any
	if err := json.Unmarshal(raw, &j); err != nil {
		t.Fatal(err)
	}
	delete(j["text_config"].(map[string]any), "forced_eos_token_id")
	dir := testtmp.Dir(t)
	b, _ := json.Marshal(j)
	if err := os.WriteFile(dir+"/config.json", b, 0o644); err != nil {
		t.Fatal(err)
	}
	if cfg, err := LoadFlorence2Config(dir + "/config.json"); err != nil || cfg.ForcedEOS != -1 {
		t.Fatalf("without generation_config.json: forced EOS %d, %v", cfg.ForcedEOS, err)
	}
	gen := `{"forced_bos_token_id": 0, "forced_eos_token_id": 2, "no_repeat_ngram_size": 3, "num_beams": 3}`
	if err := os.WriteFile(dir+"/generation_config.json", []byte(gen), 0o644); err != nil {
		t.Fatal(err)
	}
	cfg, err := LoadFlorence2Config(dir + "/config.json")
	if err != nil || cfg.ForcedEOS != 2 || cfg.ForcedBOS != 0 || cfg.NoRepeatNgram != 3 || cfg.NumBeams != 3 {
		t.Fatalf("with generation_config.json: %+v, %v", cfg, err)
	}
}

// A tiny Florence-2 (scripts/verify/ref_florence2.py: transformers'
// Florence2ForConditionalGeneration with random weights, saved in
// microsoft/Florence-2's layout): preprocessing, image features, the BART
// encoder, teacher-forced decoder logits, the cached decoder and greedy
// generation with and without no_repeat_ngram_size, on CPU and WebGPU.
func TestFlorence2TinyMatchesTransformers(t *testing.T) {
	testfix.Need(t)
	var dir = testfix.Path("testdata/florence2-tiny")
	raw, err := os.ReadFile(dir + "/ref.json")
	if err != nil {
		t.Fatal(err)
	}
	var ref struct {
		Prompt          []int32 `json:"prompt"`
		ImageTokens     int     `json:"image_tokens"`
		DecoderIDs      []int32 `json:"decoder_ids"`
		MaxNew          int     `json:"max_new_tokens"`
		Greedy          []int32 `json:"greedy"`
		GreedyNoRepeat3 []int32 `json:"greedy_no_repeat3"`
	}
	if err := json.Unmarshal(raw, &ref); err != nil {
		t.Fatal(err)
	}
	want, _, err := safetensors.LoadFiles([]string{dir + "/ref.safetensors"}, device.CPU())
	if err != nil {
		t.Fatal(err)
	}
	cfg, err := LoadFlorence2Config(dir + "/config.json")
	if err != nil {
		t.Fatal(err)
	}
	if !reflect.DeepEqual(cfg.Dims, []int{16, 32, 48, 64}) || cfg.Window != 4 || cfg.DModel != 32 || cfg.DecLayers != 2 ||
		cfg.ForcedBOS != 0 || cfg.ForcedEOS != 2 || cfg.DecoderStart != 2 {
		t.Fatalf("config %+v", cfg)
	}

	// The processor: bicubic to 96 x 96, ImageNet mean / std.
	pc, err := Florence2ImageProcessor(dir)
	if err != nil {
		t.Fatal(err)
	}
	pc.Size = map[string]int{"height": 96, "width": 96}
	rgbF := tensor.MustSlice[float32](want["rgb"])
	rgb := make([]uint8, len(rgbF))
	for i, v := range rgbF {
		rgb[i] = uint8(v)
	}
	p, err := PreprocessRGB(rgb, 50, 40, pc)
	if err != nil {
		t.Fatal(err)
	}
	pv := tensor.MustSlice[float32](want["pixel_values"])
	md := 0.0
	for i := range pv {
		md = math.Max(md, math.Abs(float64(p.Pixels[i]-pv[i])))
	}
	t.Logf("pixel values: max diff %.3g", md)
	if p.H != 96 || p.W != 96 || md > 1e-4 {
		t.Errorf("pixel values %d x %d differ by %.3g", p.W, p.H, md)
	}

	cmp := func(t *testing.T, name string, got *tensor.Tensor, tol float64) {
		t.Helper()
		w := want[name]
		if !got.Shape().Equal(w.Shape()) {
			t.Fatalf("%s: shape %v, want %v", name, got.Shape(), w.Shape())
		}
		g, err := got.To(device.CPU())
		if err == nil {
			g, err = g.Contiguous()
		}
		if err != nil {
			t.Fatal(err)
		}
		gv, wv := tensor.MustSlice[float32](g), tensor.MustSlice[float32](w)
		md := 0.0
		for i := range gv {
			md = math.Max(md, math.Abs(float64(gv[i]-wv[i])))
		}
		t.Logf("%s: max diff %.3g", name, md)
		if md > tol {
			t.Errorf("%s differs by %.3g", name, md)
		}
	}
	devs := []device.Device{device.CPU()}
	if g, err := device.WebGPU(0); err == nil {
		devs = append(devs, g)
	}
	for _, dev := range devs {
		t.Run(fmt.Sprint(dev), func(t *testing.T) {
			m, err := LoadFlorence2(dir, dev)
			if err != nil {
				t.Fatal(err)
			}
			px, err := want["pixel_values"].To(dev)
			if err != nil {
				t.Fatal(err)
			}
			feats, err := m.ImageFeatures(px)
			if err != nil {
				t.Fatal(err)
			}
			cmp(t, "image_features", feats, 1e-4)
			if feats.Dim(1) != ref.ImageTokens {
				t.Fatalf("%d image tokens, want %d", feats.Dim(1), ref.ImageTokens)
			}
			enc, err := m.Encode(feats, ref.Prompt)
			if err != nil {
				t.Fatal(err)
			}
			cmp(t, "encoder", enc, 1e-4)
			logits, err := m.Decode(enc, &Florence2Cache{}, ref.DecoderIDs)
			if err != nil {
				t.Fatal(err)
			}
			cmp(t, "logits", logits, 2e-4)

			// One token at a time through the cache: the same last logits.
			c := &Florence2Cache{}
			var step *tensor.Tensor
			for _, id := range ref.DecoderIDs {
				if step, err = m.Decode(enc, c, []int32{id}); err != nil {
					t.Fatal(err)
				}
			}
			a, _ := logits.To(device.CPU())
			a, _ = a.Contiguous()
			b, _ := step.To(device.CPU())
			av, bv := tensor.MustSlice[float32](a), tensor.MustSlice[float32](b)
			V := len(bv)
			md := 0.0
			for i := range V {
				md = math.Max(md, math.Abs(float64(av[len(av)-V+i]-bv[i])))
			}
			t.Logf("cached decoding: max diff %.3g", md)
			if md > 1e-4 {
				t.Errorf("cached decoding differs by %.3g", md)
			}

			for _, g := range []struct {
				ngram int
				want  []int32
			}{{0, ref.Greedy}, {3, ref.GreedyNoRepeat3}} {
				seq, err := m.Generate(enc, Florence2GenOptions{MaxNewTokens: ref.MaxNew, NoRepeatNgram: g.ngram})
				if err != nil {
					t.Fatal(err)
				}
				if !slices.Equal(seq, g.want) {
					t.Errorf("greedy (no_repeat %d): %v, want %v", g.ngram, seq, g.want)
				}
			}
		})
	}
}

func TestFlorence2Tasks(t *testing.T) {
	for _, c := range []struct{ name, token string }{{"od", "<OD>"}, {"<od>", "<OD>"}, {"CAPTION", "<CAPTION>"}, {"ground", "<CAPTION_TO_PHRASE_GROUNDING>"}} {
		tok, _, err := Florence2TaskToken(c.name)
		if err != nil || tok != c.token {
			t.Errorf("%s: %s %v", c.name, tok, err)
		}
	}
	if _, _, err := Florence2TaskToken("nope"); err == nil {
		t.Error("unknown task accepted")
	}
	if p, _ := Florence2Prompt("<CAPTION_TO_PHRASE_GROUNDING>", " a red car "); p != "Locate the phrases in the caption: a red car" {
		t.Errorf("prompt %q", p)
	}
	if _, err := Florence2Prompt("<OD>", "x"); err == nil {
		t.Error("input accepted for <OD>")
	}
	if r := Florence2Region([4]float64{0, 50, 100, 200}, 100, 200); r != "<loc_0><loc_250><loc_999><loc_999>" {
		t.Errorf("region %s", r)
	}
	if n := len(Florence2ExtraTokens()); n != 1024 {
		t.Errorf("%d extra tokens, want 1024", n)
	}

	// Answers on a 1000 x 500 image: bin b is (b + 0.5) x 1 or x 0.5.
	r, _ := Florence2Parse("<CAPTION>", "</s><s>A green car parked in front of a building.</s>", 1000, 500)
	if r.Text != "A green car parked in front of a building." {
		t.Errorf("caption %q", r.Text)
	}
	r, _ = Florence2Parse("<OD>", "</s><s>car<loc_10><loc_20><loc_30><loc_40>wheel<loc_1><loc_2><loc_3><loc_4><loc_5><loc_6><loc_7><loc_8></s>", 1000, 500)
	wantBoxes := []Florence2Box{{"car", [4]float64{10.5, 10.25, 30.5, 20.25}}, {"wheel", [4]float64{1.5, 1.25, 3.5, 2.25}}, {"wheel", [4]float64{5.5, 3.25, 7.5, 4.25}}}
	if !reflect.DeepEqual(r.Boxes, wantBoxes) {
		t.Errorf("od %+v", r.Boxes)
	}
	r, _ = Florence2Parse("<REGION_PROPOSAL>", "<s><loc_0><loc_0><loc_999><loc_999></s>", 1000, 500)
	if len(r.Boxes) != 1 || r.Boxes[0].Label != "" || r.Boxes[0].Box != [4]float64{0.5, 0.25, 999.5, 499.75} {
		t.Errorf("proposals %+v", r.Boxes)
	}
	r, _ = Florence2Parse("<CAPTION_TO_PHRASE_GROUNDING>", "<s>A red car<loc_1><loc_2><loc_3><loc_4>it<loc_5><loc_6><loc_7><loc_8></s>", 1000, 500)
	if len(r.Boxes) != 1 || r.Boxes[0].Label != "A red car" {
		t.Errorf("grounding %+v", r.Boxes)
	}
	r, _ = Florence2Parse("<OCR_WITH_REGION>", "</s><s>HELLO<loc_1><loc_2><loc_3><loc_4><loc_5><loc_6><loc_7><loc_8>WORLD<loc_9><loc_9><loc_9><loc_9><loc_9><loc_9><loc_9><loc_9></s>", 1000, 500)
	if len(r.Quads) != 2 || r.Quads[0].Text != "HELLO" || r.Quads[0].Quad != [8]float64{1.5, 1.25, 3.5, 2.25, 5.5, 3.25, 7.5, 4.25} || r.Quads[1].Text != "WORLD" {
		t.Errorf("ocr %+v", r.Quads)
	}
	r, _ = Florence2Parse("<REFERRING_EXPRESSION_SEGMENTATION>", "<s><loc_10><loc_20><loc_30><loc_40><loc_50><loc_60><sep><loc_1><loc_2><loc_3><loc_4><loc_5></s>", 1000, 500)
	if len(r.Polygons) != 1 || len(r.Polygons[0].Polygons) != 2 || !slices.Equal(r.Polygons[0].Polygons[1], []float64{1.5, 1.25, 3.5, 2.25}) {
		t.Errorf("polygons %+v", r.Polygons)
	}
}

// TestFlorence2TinyBeamMatchesTransformers replays the beam searches of
// scripts/verify/ref_florence2.py (beam.json, in testdata/florence2-beam):
// transformers' generate with num_beams 3 to 5, no_repeat_ngram_size,
// early_stopping False / True / "never" and several length penalties on the
// tiny model, some with a bias on the </s> logit (through an lm_head bias)
// so that hypotheses finish before max_length. The returned sequence must
// be equal.
func TestFlorence2TinyBeamMatchesTransformers(t *testing.T) {
	testfix.Need(t)
	dir := testfix.Path("testdata/florence2-tiny")
	raw, err := os.ReadFile(dir + "/ref.json")
	if err != nil {
		t.Fatal(err)
	}
	var ref struct {
		Prompt []int32 `json:"prompt"`
	}
	if err := json.Unmarshal(raw, &ref); err != nil {
		t.Fatal(err)
	}
	if raw, err = os.ReadFile(testfix.Path("testdata/florence2-beam/ref.json")); err != nil {
		t.Fatal(err)
	}
	var cases []struct {
		NumBeams      int             `json:"num_beams"`
		NoRepeat      int             `json:"no_repeat_ngram_size"`
		EarlyStopping json.RawMessage `json:"early_stopping"`
		LengthPenalty float64         `json:"length_penalty"`
		MaxNew        int             `json:"max_new_tokens"`
		EOSBoost      float32         `json:"eos_boost"`
		Sequence      []int32         `json:"sequence"`
		Score         float64         `json:"score"`
	}
	if err := json.Unmarshal(raw, &cases); err != nil {
		t.Fatal(err)
	}
	want, _, err := safetensors.LoadFiles([]string{dir + "/ref.safetensors"}, device.CPU())
	if err != nil {
		t.Fatal(err)
	}
	dev := device.CPU()
	m, err := LoadFlorence2(dir, dev)
	if err != nil {
		t.Fatal(err)
	}
	feats, err := m.ImageFeatures(want["pixel_values"])
	if err != nil {
		t.Fatal(err)
	}
	enc, err := m.Encode(feats, ref.Prompt)
	if err != nil {
		t.Fatal(err)
	}
	bias0 := slices.Clone(tensor.MustSlice[float32](m.LMHead.B))
	early := 0
	for _, c := range cases {
		es := strings.Trim(string(c.EarlyStopping), `"`)
		name := fmt.Sprintf("beams %d, no_repeat %d, early %s, length penalty %g, max %d, eos boost %g",
			c.NumBeams, c.NoRepeat, es, c.LengthPenalty, c.MaxNew, c.EOSBoost)
		b := slices.Clone(bias0)
		b[m.Cfg.EOS] += c.EOSBoost
		if m.LMHead.B, err = tensor.New(b, []int{len(b)}, dev); err != nil {
			t.Fatal(err)
		}
		lp := c.LengthPenalty
		seq, err := m.Generate(enc, Florence2GenOptions{MaxNewTokens: c.MaxNew, NoRepeatNgram: c.NoRepeat, NumBeams: c.NumBeams,
			LengthPenalty: &lp, EarlyStopping: es})
		if err != nil {
			t.Fatal(err)
		}
		if len(c.Sequence) < c.MaxNew+1 {
			early++
		}
		if !slices.Equal(seq, c.Sequence) {
			t.Errorf("%s:\n got %v\nwant %v", name, seq, c.Sequence)
		} else {
			t.Logf("%s: %d tokens, equal", name, len(seq)-1)
		}
	}
	if early == 0 {
		t.Error("no case finished before max_length: the </s> paths are untested")
	}
}
