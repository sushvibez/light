package cli

import (
	"encoding/json"
	"fmt"
	"image"
	"image/png"
	"os"
	"strings"
	"testing"
)

// segformer_b2_clothes's classes (ATR's, same ids).
var atrClasses = []string{"Background", "Hat", "Hair", "Sunglasses", "Upper-clothes", "Skirt", "Pants", "Dress", "Belt",
	"Left-shoe", "Right-shoe", "Face", "Left-leg", "Right-leg", "Left-arm", "Right-arm", "Bag", "Scarf"}

func loadGray(t *testing.T, path string) (*image.Gray, int, int) {
	t.Helper()
	f, err := os.Open(path)
	if err != nil {
		t.Fatal(err)
	}
	defer f.Close()
	img, err := png.Decode(f)
	if err != nil {
		t.Fatal(err)
	}
	g, ok := img.(*image.Gray)
	if !ok {
		t.Fatalf("%s: %T, want a grey PNG", path, img)
	}
	return g, g.Rect.Dx(), g.Rect.Dy()
}

// -mask-style catvton on the hand-drawn label map of
// cli/testdata/catvton-mask (scripts/verify/ref_catvton_mask.py: CatVTON's
// AutoMasker "upper" recipe with numpy stand-ins for its cv2 calls): at
// 384 x 512 and 768 x 1024 (the map scaled up 8 and 16 times) every step's
// pixel count, the kernel sizes, AutoMasker's mask and the demo-blurred
// mask equal the reference's; the face, hands, hair, pants and bag stay,
// the shirt, bare arms, belt and the V-neck's background go.
func TestCatVTONTopMask(t *testing.T) {
	dir := "testdata/catvton-mask/"
	small, sw, sh := loadGray(t, dir+"parse.png")
	raw, err := os.ReadFile(dir + "steps.json")
	if err != nil {
		t.Fatal(err)
	}
	var want map[string]map[string]int
	if err := json.Unmarshal(raw, &want); err != nil {
		t.Fatal(err)
	}
	for _, s := range []int{8, 16} {
		w, h := sw*s, sh*s
		lab := make([]uint8, w*h)
		for y := range h {
			for x := range w {
				lab[y*w+x] = small.Pix[(y/s)*small.Stride+x/s]
			}
		}
		var st autoMaskSteps
		m := catvtonUpperMask(lab, atrClasses, w, h, &st)
		final := catvtonDemoBlur(m, w, h)
		ws := want[fmt.Sprintf("%dx%d", w, h)]
		got := map[string]int{"dilate_kernel": st.DilateKernel, "blur_kernel": st.BlurKernel, "hands": st.Hands,
			"hands_protect": st.HandsProtect, "strong_protect": st.StrongProtect, "weak_protect": st.WeakProtect,
			"background": st.Background, "strong_mask": st.StrongMask, "dense": st.Dense, "pre_hull": st.PreHull,
			"hull": st.Hull, "blurred": st.Blurred, "mask": st.Mask, "final": countTrue(final)}
		if len(ws) != len(got) {
			t.Fatalf("%dx%d: steps.json has %d steps, want %d", w, h, len(ws), len(got))
		}
		for k, v := range got {
			if ws[k] != v {
				t.Errorf("%dx%d %s: %d, reference %d", w, h, k, v, ws[k])
			}
		}
		for _, c := range []struct {
			kind string
			at   func(i int) bool
		}{{"mask", func(i int) bool { return m[i] == 1 }}, {"final", func(i int) bool { return final[i] }}} {
			ref, rw, rh := loadGray(t, fmt.Sprintf("%s%s-%dx%d.png", dir, c.kind, w, h))
			if rw != w || rh != h {
				t.Fatalf("%s: %dx%d", c.kind, rw, rh)
			}
			diff := 0
			for y := range h {
				for x := range w {
					if (ref.Pix[y*ref.Stride+x] >= 128) != c.at(y*w+x) {
						diff++
					}
				}
			}
			if diff != 0 {
				t.Errorf("%dx%d %s: %d pixels differ from the reference", w, h, c.kind, diff)
			}
		}
		// The drawn map's landmarks (small-map coordinates), at the final mask.
		for _, p := range []struct {
			name string
			x, y int
			in   bool
		}{{"face", 23, 9, false}, {"hair", 20, 3, false}, {"shirt", 24, 25, true}, {"V-neck", 23, 15, true},
			{"upper arm", 10, 24, true}, {"right hand", 10, 40, false}, {"left hand", 37, 40, false}, {"thumb", 40, 39, false},
			{"belt", 24, 34, true}, {"pants", 18, 50, false}, {"bag", 43, 32, false}, {"background", 2, 2, false},
			{"stray shirt blob", 4, 51, true}} {
			if got := final[(p.y*s+s/2)*w+p.x*s+s/2]; got != p.in {
				t.Errorf("%dx%d %s: masked %v", w, h, p.name, got)
			}
		}
	}
	if k := oddKernel(1024 / 250); k != 5 {
		t.Errorf("the 1024 dilate kernel: %d", k)
	}
}

// catvtonTopMask crops the labels as CatVTON crops the person: a wider
// picture (the drawn map with 100 background columns each side) gives the
// map's own mask on the crop, and nothing outside it at the person's size;
// -length adds the bottoms' top rows.
func TestCatVTONTopMaskCrop(t *testing.T) {
	dir := "testdata/catvton-mask/"
	small, sw, _ := loadGray(t, dir+"parse.png")
	W, H := 384, 512
	s := W / sw
	pad := 100
	w, h := W+2*pad, H
	lab := make([]uint8, w*h)
	kept := make([]bool, w*h)
	for y := range H {
		for x := range W {
			l := small.Pix[(y/s)*small.Stride+x/s]
			lab[y*w+x+pad] = l
			kept[y*w+x+pad] = atrClasses[l] == "Pants"
		}
	}
	crop, person, added := catvtonTopMask(lab, atrClasses, kept, w, h, W, H, 0)
	ref, _, _ := loadGray(t, dir+"final-384x512.png")
	if added != 0 {
		t.Errorf("hip length added %d", added)
	}
	diff, outside := 0, 0
	for y := range H {
		for x := range W {
			if (ref.Pix[y*ref.Stride+x] >= 128) != crop[y*W+x] || crop[y*W+x] != person[y*w+x+pad] {
				diff++
			}
		}
		for x := range w {
			if (x < pad || x >= pad+W) && person[y*w+x] {
				outside++
			}
		}
	}
	if diff != 0 || outside != 0 {
		t.Errorf("crop: %d pixels differ, %d masked outside the crop", diff, outside)
	}
	// Knee length: the pants' rows 35-56 of the small map, to 35 + 0.55 x 21.
	long, _, added := catvtonTopMask(lab, atrClasses, kept, w, h, W, H, tryonLengths["knee"])
	if added == 0 || !long[(46*s)*W+18*s] || long[(54*s)*W+18*s] {
		t.Errorf("knee length: added %d; row 46 %v, row 54 %v", added, long[(46*s)*W+18*s], long[(54*s)*W+18*s])
	}
	if crop[(46*s)*W+18*s] {
		t.Error("the hip-length mask covers the pants")
	}
}

// -mask-style: catvton is for -model catvton -part top (its default there),
// not with -grow.
func TestTryOnMaskStyleFlags(t *testing.T) {
	p, g := "testdata/catvton-mask/parse.png", "testdata/catvton-mask/parse.png"
	for _, c := range []struct {
		args []string
		want string
	}{
		{[]string{"-mask-style", "catvton", "-part", "top", p, g}, "is for -model catvton -part top"},
		{[]string{"-model", "catvton", "-mask-style", "catvton", p, g}, "is for -model catvton -part top"},
		{[]string{"-model", "leffa", "-part", "top", "-mask-style", "catvton", p, g}, "is for -model catvton -part top"},
		{[]string{"-model", "catvton", "-part", "top", "-mask-style", "round", p, g}, "catvton or simple"},
		{[]string{"-model", "catvton", "-part", "top", "-grow", "3", p, g}, "-grow is for -mask-style simple"},
		{[]string{"-model", "omnitry", "-class", "dress", "-mask-style", "simple", p, g}, "-mask-style is for -model klein"},
		{[]string{"-model", "qwen-edit-tryon", "-mask-style", "simple", p, g}, "-mask-style is not for"},
		{[]string{"-model", "catv2ton", "-mask-style", "simple", p, g}, "-mask-style is not for -model catv2ton"},
	} {
		if err := cmdTryOn(c.args); err == nil || !strings.Contains(err.Error(), c.want) {
			t.Errorf("%v: %v, want %q", c.args, err, c.want)
		}
	}
}
