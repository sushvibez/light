package cli

import (
	"encoding/json"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"
	"time"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/engine"
	"github.com/sushvibez/light/models"
	"github.com/sushvibez/light/safetensors"
	"github.com/sushvibez/light/tensor"
)

// TestFlorence2RealMatchesTransformers replays scripts/verify/ref_florence2_real.py
// (transformers' Florence2ForConditionalGeneration on florence-community/
// Florence-2-base or -large, F32, greedy with no_repeat_ngram_size 3, or
// with BEAMS=3 beam search as the model cards run it) with
// `light vision`'s path, on CUDA when present (else the CPU;
// LIGHT_FLORENCE2_CPU=1 forces it), for the reference's repo and the
// microsoft/ original (LIGHT_FLORENCE2_REPOS, comma separated, overrides).
//
//	LIGHT_FLORENCE2_REF=<out>/florence2_base go test ./cli -run TestFlorence2RealMatchesTransformers -v -timeout 60m
//
// Bars: the added tokens' ids and every task's prompt ids exact; pixel
// values within two 8-bit steps (max: PIL resizes in two passes rounded to
// 8 bits; the first real run had 0.035, two steps, on a few hundred of the
// 1.8 M values, mean 4.6e-6) and 1e-4 mean; on the reference's pixel
// values, image features, the encoder output and the teacher-forced logits
// within 1e-3 relative RMS (F32 on both sides; the worst row is logged; the
// logits over the vocabulary both checkpoints have, microsoft's lm_head
// being 51289 rows and florence-community's 51328); from Light's own
// pixels, the greedy answer exact, except where it parts at a
// near tie (the reference's top-2 margin there under 0.05: logged), the
// beam search answer exact, with the beam settings Light reads from the
// checkpoint equal to transformers' generation config; boxes
// of the parsed answers within 1 px (transformers truncates the bin
// centres Light keeps).
func TestFlorence2RealMatchesTransformers(t *testing.T) {
	dir := os.Getenv("LIGHT_FLORENCE2_REF")
	if dir == "" {
		t.Skip("set LIGHT_FLORENCE2_REF to the folder of scripts/verify/ref_florence2_real.py")
	}
	var meta struct {
		Repo       string           `json:"repo"`
		LightRepos []string         `json:"light_repos"`
		MaxNew     int              `json:"max_new_tokens"`
		NoRepeat   int              `json:"no_repeat_ngram"`
		NumBeams   int              `json:"num_beams"`
		Early      json.RawMessage  `json:"early_stopping"`
		LengthPen  *float64         `json:"length_penalty"` // null: generate's default, 1
		TokenIDs   map[string]int32 `json:"token_ids"`
		Tasks      []struct {
			Token, Input, Answer string
			Parsed               map[string]any `json:"parsed"`
			GenerateS            float64        `json:"generate_s"`
		} `json:"tasks"`
	}
	raw, err := os.ReadFile(filepath.Join(dir, "ref.json"))
	if err != nil {
		t.Fatal(err)
	}
	if err := json.Unmarshal(raw, &meta); err != nil {
		t.Fatal(err)
	}
	ref, _, err := safetensors.LoadFiles([]string{filepath.Join(dir, "ref.safetensors")}, device.CPU())
	if err != nil {
		t.Fatal(err)
	}
	repos := meta.LightRepos
	if s := os.Getenv("LIGHT_FLORENCE2_REPOS"); s != "" {
		repos = strings.Split(s, ",")
	}
	devName := ""
	if os.Getenv("LIGHT_FLORENCE2_CPU") == "1" {
		devName = "cpu"
	}
	dev, err := engine.PickDevice(devName)
	if err != nil {
		t.Fatal(err)
	}
	img, err := engine.LoadImage(filepath.Join(dir, "image.png"))
	if err != nil {
		t.Fatal(err)
	}
	w, h := img.Bounds().Dx(), img.Bounds().Dy()
	report := map[string]any{"device": dev.String()}
	for _, repo := range repos {
		t.Run(strings.ReplaceAll(repo, "/", "_"), func(t *testing.T) {
			snap, err := visionSnapshot(repo)
			if err != nil {
				t.Fatal(err)
			}
			t0 := time.Now()
			m, err := models.LoadFlorence2(snap, dev)
			if err != nil {
				t.Fatal(err)
			}
			tok, err := florence2Tokenizer(snap)
			if err != nil {
				t.Fatal(err)
			}
			pc, err := models.Florence2ImageProcessor(snap)
			if err != nil {
				t.Fatal(err)
			}
			t.Logf("%s loaded in %.1f s on %v", repo, time.Since(t0).Seconds(), dev)
			opt := models.Florence2GenOptions{MaxNewTokens: meta.MaxNew, NoRepeatNgram: meta.NoRepeat}
			if meta.NumBeams > 1 {
				// As `light vision` runs it: the checkpoint's own settings.
				es := strings.Trim(string(meta.Early), `"`)
				lp := 1.0
				if meta.LengthPen != nil {
					lp = *meta.LengthPen
				}
				if m.Cfg.NoRepeatNgram != meta.NoRepeat || m.Cfg.LengthPenalty != lp || m.Cfg.EarlyStopping != es {
					t.Errorf("beam settings: no_repeat %d, length penalty %g, early stopping %s; transformers' generation config %d, %g, %s",
						m.Cfg.NoRepeatNgram, m.Cfg.LengthPenalty, m.Cfg.EarlyStopping, meta.NoRepeat, lp, es)
				}
				opt = models.Florence2GenOptions{MaxNewTokens: meta.MaxNew, NoRepeatNgram: m.Cfg.NoRepeatNgram, NumBeams: meta.NumBeams}
				t.Logf("beam search: %d beams, no_repeat %d, length penalty %g, early stopping %s (checkpoint num_beams %d)",
					meta.NumBeams, m.Cfg.NoRepeatNgram, m.Cfg.LengthPenalty, m.Cfg.EarlyStopping, m.Cfg.NumBeams)
			}
			for name, want := range meta.TokenIDs {
				if got := tok.TokenToID(name); got != want {
					t.Errorf("token %s: id %d, transformers %d", name, got, want)
				}
			}

			p, err := models.PreprocessImage(img, pc)
			if err != nil {
				t.Fatal(err)
			}
			pv := tensor.MustSlice[float32](ref["pixel_values"])
			if len(pv) != len(p.Pixels) {
				t.Fatalf("pixel values: %d x %d, reference %v", p.W, p.H, ref["pixel_values"].Shape())
			}
			md, sd := 0.0, 0.0
			for i := range pv {
				d := math.Abs(float64(p.Pixels[i] - pv[i]))
				md, sd = math.Max(md, d), sd+d
			}
			t.Logf("pixel values: max diff %.3g, mean %.3g", md, sd/float64(len(pv)))
			if md > 2.0/255/0.224+1e-4 || sd/float64(len(pv)) > 1e-4 {
				t.Errorf("pixel values differ: max %.3g, mean %.3g", md, sd/float64(len(pv)))
			}
			// The model's numbers are checked on the reference's pixel
			// values (a few pixels of Light's own resize are a step or two
			// off PIL's, which moves the image features ~1e-3 by itself);
			// the answers come from Light's own pixels, end to end.
			refPx, err := ref["pixel_values"].To(dev)
			if err != nil {
				t.Fatal(err)
			}
			feats, err := m.ImageFeatures(refPx)
			if err != nil {
				t.Fatal(err)
			}
			florenceRealCmp(t, "image features", feats, ref["image_features"], 0, 1e-3)
			px, err := tensor.New(p.Pixels, []int{1, 3, p.H, p.W}, dev)
			if err != nil {
				t.Fatal(err)
			}
			ownFeats, err := m.ImageFeatures(px)
			if err != nil {
				t.Fatal(err)
			}

			passed, gen := 0, 0.0
			for i, task := range meta.Tasks {
				prompt, err := models.Florence2Prompt(task.Token, task.Input)
				if err != nil {
					t.Fatal(err)
				}
				ids := append([]int32{int32(m.Cfg.BOS)}, tok.Encode(prompt)...)
				ids = append(ids, int32(m.Cfg.EOS))
				if want := florenceRealInts(ref[fmt.Sprintf("ids.%d", i)]); !slices.Equal(ids, want) {
					t.Errorf("%s: prompt ids\n got %v\nwant %v", task.Token, ids, want)
					continue
				}
				enc, err := m.Encode(feats, ids)
				if err != nil {
					t.Fatal(err)
				}
				florenceRealCmp(t, task.Token+" encoder", enc, ref[fmt.Sprintf("enc.%d", i)], 0, 1e-3)
				want := florenceRealInts(ref[fmt.Sprintf("gen.%d", i)])
				n := ref[fmt.Sprintf("logits.%d", i)].Dim(1)
				logits, err := m.Decode(enc, &models.Florence2Cache{}, want[:n])
				if err != nil {
					t.Fatal(err)
				}
				florenceRealCmp(t, task.Token+" logits", logits, ref[fmt.Sprintf("logits.%d", i)], 0, 1e-3)

				ownEnc, err := m.Encode(ownFeats, ids)
				if err != nil {
					t.Fatal(err)
				}
				t1 := time.Now()
				seq, err := m.Generate(ownEnc, opt)
				if err != nil {
					t.Fatal(err)
				}
				el := time.Since(t1).Seconds()
				gen += el
				answer := tok.Decode(seq)
				t.Logf("%s: %d tokens in %.2f s (transformers %.2f s): %.100q", task.Token, len(seq)-1, el, task.GenerateS, answer)
				if !slices.Equal(seq, want) {
					k := 0
					for k < min(len(seq), len(want)) && seq[k] == want[k] {
						k++
					}
					mg := float32(math.Inf(1)) // beam search: no margins
					if mt := ref[fmt.Sprintf("margin.%d", i)]; mt != nil && k >= 1 && k-1 < mt.Dim(0) {
						mg = tensor.MustSlice[float32](mt)[k-1] // margin of the step that produced token k
					}
					if mg < 0.05 {
						t.Logf("%s: parts from transformers at token %d of %d, a near tie (margin %.3g)", task.Token, k, len(want), mg)
					} else {
						t.Errorf("%s: parts from transformers at token %d of %d (margin %.3g)\n got %q\nwant %q", task.Token, k, len(want), mg, answer, task.Answer)
					}
					continue
				}
				if answer != task.Answer {
					t.Errorf("%s: decoded %q, transformers %q", task.Token, answer, task.Answer)
				}
				r, err := models.Florence2Parse(task.Token, answer, w, h)
				if err != nil {
					t.Errorf("%s: parse: %v", task.Token, err)
					continue
				}
				florenceRealParsed(t, task.Token, r, task.Parsed[task.Token])
				passed++
			}
			t.Logf("%s: %d of %d answers equal to transformers'; %.1f s generating", repo, passed, len(meta.Tasks), gen)
			report[repo] = map[string]any{"equal_answers": passed, "tasks": len(meta.Tasks), "generate_s": gen}
		})
	}
	b, _ := json.MarshalIndent(report, "", " ")
	_ = os.WriteFile(filepath.Join(dir, "light.json"), b, 0o644)
}

func florenceRealInts(x *tensor.Tensor) []int32 {
	v := tensor.MustSlice[int64](x)
	out := make([]int32, len(v))
	for i, c := range v {
		out[i] = int32(c)
	}
	return out
}

// florenceRealCmp reports the relative RMS of got against want (the first
// rows rows along dim 1 when rows > 0) and fails above tol.
func florenceRealCmp(t *testing.T, name string, got, want *tensor.Tensor, rows int, tol float64) {
	t.Helper()
	if want == nil {
		t.Logf("%s: not in the reference", name)
		return
	}
	g, err := got.To(device.CPU())
	if err == nil {
		g, err = g.Contiguous()
	}
	if err != nil {
		t.Fatal(err)
	}
	gv, wv := tensor.MustSlice[float32](g), tensor.MustSlice[float32](want)
	if rows > 0 {
		n := rows * want.Dim(2)
		gv, wv = gv[:n], wv[:n]
	}
	W := want.Dim(want.Rank() - 1)
	if gw := got.Dim(got.Rank() - 1); gw != W && got.Rank() == want.Rank() && len(gv)/gw == len(wv)/W {
		// florence-community's lm_head is padded to 51328 rows,
		// microsoft's has the 51289 of the vocabulary: compare those.
		cw := min(gw, W)
		var g2, w2 []float32
		for r := range len(wv) / W {
			g2, w2 = append(g2, gv[r*gw:r*gw+cw]...), append(w2, wv[r*W:r*W+cw]...)
		}
		t.Logf("%s: last dim %d, reference %d: the first %d compared", name, gw, W, cw)
		gv, wv, W = g2, w2, cw
	}
	if len(gv) != len(wv) {
		t.Errorf("%s: shape %v, reference %v", name, got.Shape(), want.Shape())
		return
	}
	var d2, w2, mx float64
	worst, worstRel := 0, 0.0 // the row (token) with the largest relative RMS
	for r := range len(wv) / W {
		var rd2, rw2 float64
		for i := r * W; i < (r+1)*W; i++ {
			d := float64(gv[i]) - float64(wv[i])
			rd2, rw2, mx = rd2+d*d, rw2+float64(wv[i])*float64(wv[i]), math.Max(mx, math.Abs(d))
		}
		d2, w2 = d2+rd2, w2+rw2
		if rr := math.Sqrt(rd2 / math.Max(rw2, 1e-30)); rr > worstRel {
			worst, worstRel = r, rr
		}
	}
	rel := math.Sqrt(d2 / math.Max(w2, 1e-30))
	t.Logf("%s %v: relative RMS %.3g, max |diff| %.3g; worst row %d at %.3g", name, want.Shape(), rel, mx, worst, worstRel)
	if !(rel <= tol) {
		t.Errorf("%s differs: relative RMS %.3g > %.3g", name, rel, tol)
	}
}

// florenceRealParsed compares the boxes of a parsed answer with
// transformers' post_process_generation ({"bboxes": [...], "labels": [...]}
// or {"quad_boxes": [...], "labels": [...]}): count, labels, corners within
// 1 px. Text answers were compared as decoded text already.
func florenceRealParsed(t *testing.T, task string, r models.Florence2Result, hf any) {
	t.Helper()
	m, ok := hf.(map[string]any)
	if !ok {
		return
	}
	nums := func(v any) []float64 {
		var out []float64
		for _, x := range v.([]any) {
			out = append(out, x.(float64))
		}
		return out
	}
	labels := func() []string {
		var out []string
		if ls, ok := m["labels"].([]any); ok {
			for _, l := range ls {
				out = append(out, strings.TrimSpace(fmt.Sprint(l)))
			}
		}
		return out
	}()
	var got [][]float64
	var gotLabels []string
	key := "bboxes"
	switch {
	case m["quad_boxes"] != nil:
		key = "quad_boxes"
		for _, q := range r.Quads {
			got, gotLabels = append(got, q.Quad[:]), append(gotLabels, strings.TrimSpace(q.Text))
		}
	case m["bboxes"] != nil:
		for _, b := range r.Boxes {
			got, gotLabels = append(got, b.Box[:]), append(gotLabels, strings.TrimSpace(b.Label))
		}
	default:
		return
	}
	boxes, _ := m[key].([]any)
	if len(boxes) != len(got) {
		t.Errorf("%s: %d boxes, transformers %d", task, len(got), len(boxes))
		return
	}
	md := 0.0
	for i, b := range boxes {
		for j, v := range nums(b) {
			md = math.Max(md, math.Abs(got[i][j]-v))
		}
		if i < len(labels) && labels[i] != "" && labels[i] != gotLabels[i] {
			t.Errorf("%s: box %d label %q, transformers %q", task, i, gotLabels[i], labels[i])
		}
	}
	t.Logf("%s: %d boxes, corners within %.2f px of transformers'", task, len(got), md)
	if md > 1 {
		t.Errorf("%s: box corners differ by %.2f px", task, md)
	}
}
