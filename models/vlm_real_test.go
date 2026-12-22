package models

import (
	"encoding/json"
	"github.com/sushvibez/light/tokenizer"
	"math"
	"os"
	"path/filepath"
	"slices"
	"testing"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/tensor"
)

// vlmRealRef is ref.json of scripts/verify/ref_vlm_real.py.
type vlmRealRef struct {
	Repo       string  `json:"repo"`
	Kind       string  `json:"kind"`
	Prompt     string  `json:"prompt"`
	IDs        []int64 `json:"ids"`
	ImageToken int64   `json:"image_token"`
	PVShape    []int   `json:"pixel_values_shape"`
	FShape     []int   `json:"features_shape"`
	Vocab      int     `json:"vocab"`
	Greedy     []int64 `json:"greedy"`
	Reply      string  `json:"reply"`
}

// relRMS is ||got − want|| / ||want||.
func relRMS(got, want []float32) float64 {
	var d, w float64
	for i := range want {
		e := float64(got[i]) - float64(want[i])
		d += e * e
		w += float64(want[i]) * float64(want[i])
	}
	if w == 0 {
		return math.Sqrt(d)
	}
	return math.Sqrt(d / w)
}

// TestVLMRealMatchesTransformers checks LLaVA 1.5 / 1.6 and PaliGemma 1 / 2
// with real weights against transformers in F32 on a photo
// (scripts/verify/ref_vlm_real.py <dir> <repo> <photo>; LIGHT_VLM_REF=<dir>):
// the processor's pixel_values, the projected features, the image token
// run, the merged embeddings, the prefill's last logits and the greedy
// reply through the KV cache, in F32 on CUDA (the CPU with
// LIGHT_VLM_REAL_CPU=1). Bars: 1e-3 relative RMS for features, embeddings
// and logits, the same top-5 and the same greedy tokens.
func TestVLMRealMatchesTransformers(t *testing.T) {
	dir := os.Getenv("LIGHT_VLM_REF")
	if dir == "" {
		t.Skip("LIGHT_VLM_REF not set (scripts/verify/ref_vlm_real.py output)")
	}
	raw, err := os.ReadFile(filepath.Join(dir, "ref.json"))
	if err != nil {
		t.Fatal(err)
	}
	var ref vlmRealRef
	if err := json.Unmarshal(raw, &ref); err != nil {
		t.Fatal(err)
	}
	_, img := readVLMTiny(t, dir+string(filepath.Separator))
	wantPV := readF32File(t, filepath.Join(dir, "pixel_values.f32"))
	wantF := readF32File(t, filepath.Join(dir, "features.f32"))
	wantM := readF32File(t, filepath.Join(dir, "merged.f32"))
	wantLast := readF32File(t, filepath.Join(dir, "last_logits.f32"))
	wantSteps := readF32File(t, filepath.Join(dir, "step_logits.f32"))
	var devs []device.Device
	if g, err := device.CUDA(0); err == nil {
		devs = append(devs, g)
	}
	if os.Getenv("LIGHT_VLM_REAL_CPU") == "1" || len(devs) == 0 {
		devs = append(devs, device.CPU())
	}
	const bar = 1e-3
	for _, dev := range devs {
		var (
			pix   []float32
			feats *tensor.Tensor
			lay   []int64
			h     *tensor.Tensor
			embed func(ids *tensor.Tensor) (*tensor.Tensor, error)
			fwd   func(h *tensor.Tensor, c *KVCache) (*tensor.Tensor, error)
			step  func(x *tensor.Tensor, c *KVCache) (*tensor.Tensor, error)
			nl    int
		)
		at := slices.Index(ref.IDs, ref.ImageToken)
		switch ref.Kind {
		case "paligemma":
			vis, err := LoadPaliGemmaVisionFromHF(ref.Repo, dev)
			if err != nil {
				t.Fatal(err)
			}
			p, err := vis.Preprocess(img)
			if err != nil {
				t.Fatal(err)
			}
			pix = p.Pixels
			if feats, err = vis.Features(p); err != nil {
				t.Fatal(err)
			}
			n := vis.NumTokens
			if n >= len(ref.IDs) || !slices.Equal(vis.PaliGemmaPrompt(1, ref.IDs[n], ref.IDs[n+1:]), ref.IDs) {
				t.Errorf("%v: prompt layout differs from the processor's (%d image tokens)", dev, n)
			}
			lm, err := LoadGemma3FromHF(ref.Repo, dev, dtype.F32)
			if err != nil {
				t.Fatal(err)
			}
			nl = lm.NumLayers()
			embed = lm.Embed
			fwd = func(h *tensor.Tensor, c *KVCache) (*tensor.Tensor, error) {
				return lm.ForwardEmbeds(h, c, len(ref.IDs))
			}
			step = lm.ForwardWithCache
		default:
			vis, err := LoadLlavaFromHF(ref.Repo, dev)
			if err != nil {
				t.Fatal(err)
			}
			im, err := vis.Preprocess(img)
			if err != nil {
				t.Fatal(err)
			}
			pix = im.Pixels
			if vis.Pixtral != nil {
				pix = im.Pixtral.Pixels
			}
			if feats, err = vis.Features(im); err != nil {
				t.Fatal(err)
			}
			brk, end := int64(-1), int64(-1)
			if vis.Pixtral != nil { // [IMG_BREAK] per row, [IMG_END] last
				brk, end = vlmRealTokenID(t, ref.Repo, "[IMG_BREAK]"), vlmRealTokenID(t, ref.Repo, "[IMG_END]")
			}
			lay = vis.ImageTokens(im, ref.ImageToken, brk, end)
			if at < 0 || at+len(lay) > len(ref.IDs) || !slices.Equal(ref.IDs[at:at+len(lay)], lay) {
				t.Errorf("%v: image token run (%d tokens) differs from the processor's", dev, len(lay))
			}
			lm, err := LoadCausalLMFromHF(ref.Repo, dev, dtype.F32)
			if err != nil {
				t.Fatal(err)
			}
			nl = lm.NumLayers()
			embed = lm.Embed
			fwd = lm.ForwardEmbeds
			step = lm.ForwardWithCache
		}
		if len(pix) != len(wantPV) {
			t.Fatalf("pixel_values: %d values, want %d %v", len(pix), len(wantPV), ref.PVShape)
		}
		md := 0.0
		for i, v := range wantPV {
			md = math.Max(md, math.Abs(float64(pix[i]-v)))
		}
		t.Logf("%v: pixel_values %v max diff %.3g", dev, ref.PVShape, md)
		if md > 1e-4 {
			t.Errorf("%v: pixel_values differ from the processor's by %.3g", dev, md)
		}
		if !slices.Equal(feats.Shape().Dims(), ref.FShape) {
			t.Fatalf("%v: features %v, want %v", dev, feats.Shape(), ref.FShape)
		}
		fr := relRMS(hostF32(t, feats), wantF)
		ids, err := tensor.New(ref.IDs, []int{1, len(ref.IDs)}, dev)
		if err != nil {
			t.Fatal(err)
		}
		if h, err = embed(ids); err != nil {
			t.Fatal(err)
		}
		if h, err = ScatterImage(h, ref.IDs, ref.ImageToken, feats); err != nil {
			t.Fatal(err)
		}
		mr := relRMS(hostF32(t, h), wantM)
		cache := NewKVCache(nl)
		logits, err := fwd(h, cache)
		if err != nil {
			t.Fatal(err)
		}
		last := lastLogitsRow(t, logits)
		lr := relRMS(last, wantLast)
		got5, want5 := top5(last), top5(wantLast)
		next := int64(got5[0])
		var gen []int64
		sr := 0.0
		for i := range ref.Greedy {
			gen = append(gen, next)
			x, err := tensor.New([]int64{next}, []int{1, 1}, dev)
			if err != nil {
				t.Fatal(err)
			}
			lg, err := step(x, cache)
			if err != nil {
				t.Fatal(err)
			}
			row := lastLogitsRow(t, lg)
			if gen[i] == ref.Greedy[i] && slices.Equal(gen, ref.Greedy[:i+1]) {
				sr = math.Max(sr, relRMS(row, wantSteps[i*ref.Vocab:(i+1)*ref.Vocab]))
			}
			next = int64(top5(row)[0])
		}
		same := 0
		for same < len(gen) && gen[same] == ref.Greedy[same] {
			same++
		}
		t.Logf("REAL %s %v: features %v rel RMS %.3g, merged %.3g, prefill logits %.3g (top-5 %v, ref %v), "+
			"step logits %.3g, greedy %d/%d tokens equal", ref.Repo, dev, ref.FShape, fr, mr, lr, got5, want5, sr, same, len(gen))
		t.Logf("greedy %v\n      ref %v (%q)", gen, ref.Greedy, ref.Reply)
		if fr > bar || mr > bar || lr > bar || sr > bar {
			t.Errorf("%v: above the %.0e bar", dev, bar)
		}
		if !slices.Equal(got5, want5) || same != len(gen) {
			t.Errorf("%v: top-5 or greedy tokens differ", dev)
		}
	}
}

// vlmRealTokenID is the id of the special token tok in repo's tokenizer.json.
func vlmRealTokenID(t *testing.T, repo, tok string) int64 {
	t.Helper()
	p, err := repoFile(repo, "tokenizer.json")
	if err != nil {
		t.Fatal(err)
	}
	f, err := os.Open(p)
	if err != nil {
		t.Fatal(err)
	}
	defer f.Close()
	tk, err := tokenizer.LoadBPE(f)
	if err != nil {
		t.Fatal(err)
	}
	id := tk.TokenToID(tok)
	if id < 0 {
		t.Fatalf("%s has no %s token", repo, tok)
	}
	return int64(id)
}
