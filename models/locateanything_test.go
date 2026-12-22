package models

import (
	"encoding/json"
	"fmt"
	"github.com/sushvibez/light/internal/testfix"
	"math"
	"os"
	"reflect"
	"testing"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/safetensors"
	"github.com/sushvibez/light/tensor"
)

var laDir = testfix.Path("testdata/locateanything-tiny/")

func laDevices() []device.Device {
	devs := []device.Device{device.CPU()}
	if g, err := device.WebGPU(0); err == nil {
		devs = append(devs, g)
	}
	return devs
}

func laMaxDiff(t *testing.T, got *tensor.Tensor, want []float32) float64 {
	t.Helper()
	g, err := got.To(device.CPU())
	if err == nil {
		g, err = g.Contiguous()
	}
	if err != nil {
		t.Fatal(err)
	}
	gv := tensor.MustSlice[float32](g)
	if len(gv) != len(want) {
		t.Fatalf("%d values, want %d", len(gv), len(want))
	}
	md := 0.0
	for i := range gv {
		md = math.Max(md, math.Abs(float64(gv[i]-want[i])))
	}
	return md
}

// TestLocateAnythingMatchesReference runs LocateAnything with tiny random
// weights against the release's own classes (scripts/verify/
// ref_locateanything.py): the image processor, MoonViT and the projector
// on two grids, then generate in fast, slow and hybrid mode, every
// forward's input ids, positions and sampled logits rows and the tokens.
// CPU and WebGPU.
func TestLocateAnythingMatchesReference(t *testing.T) {
	testfix.Need(t)
	ref, _, err := safetensors.LoadFiles([]string{laDir + "vision.safetensors"}, device.CPU())
	if err != nil {
		t.Fatal(err)
	}
	f32 := func(name string) []float32 {
		v, err := ref[name].Contiguous()
		if err != nil {
			t.Fatal(err)
		}
		return tensor.MustSlice[float32](v)
	}
	limits := map[string]int{"a": 20, "b": 4096}
	pix := map[string][]float32{}
	grids := map[string][2]int{}
	for _, name := range []string{"a", "b"} {
		rgb := ref[name+".rgb"]
		h, w := rgb.Dim(0), rgb.Dim(1)
		px, gh, gw, err := LocateAnythingPixels(tensor.MustSlice[uint8](rgb), w, h, 4, limits[name])
		if err != nil {
			t.Fatal(err)
		}
		gv := tensor.MustSlice[int64](ref[name+".grid"])
		if gh != int(gv[0]) || gw != int(gv[1]) {
			t.Fatalf("%s: grid %d x %d, want %v", name, gh, gw, gv)
		}
		want := f32(name + ".pixel_values")
		md := 0.0
		for i := range want {
			md = math.Max(md, math.Abs(float64(px[i]-want[i])))
		}
		t.Logf("%s pixels: max diff %.3g", name, md)
		if len(px) != len(want) || md > 1e-6 {
			t.Fatalf("%s pixels differ by %.3g (%d values, want %d)", name, md, len(px), len(want))
		}
		pix[name], grids[name] = px, [2]int{gh, gw}
	}

	type genRef struct {
		Prompt []int
		Tokens []int
		Steps  []struct {
			InputIDs  []int   `json:"input_ids"`
			Positions []int64 `json:"positions"`
		}
	}
	modes := []string{"fast", "slow", "hybrid"}
	gens := map[string]genRef{}
	genT := map[string]map[string]*tensor.Tensor{}
	for _, mode := range modes {
		raw, err := os.ReadFile(laDir + "gen_" + mode + ".json")
		if err != nil {
			t.Fatal(err)
		}
		var g genRef
		if err := json.Unmarshal(raw, &g); err != nil {
			t.Fatal(err)
		}
		gens[mode] = g
		if genT[mode], _, err = safetensors.LoadFiles([]string{laDir + "gen_" + mode + ".safetensors"}, device.CPU()); err != nil {
			t.Fatal(err)
		}
	}

	for _, dev := range laDevices() {
		m, err := LoadLocateAnything(laDir, dev)
		if err != nil {
			t.Fatal(err)
		}
		t.Run(dev.String()+"/vision", func(t *testing.T) {
			for _, name := range []string{"a", "b"} {
				g := grids[name]
				merged, err := m.Vision(pix[name], g[0], g[1])
				if err != nil {
					t.Fatal(err)
				}
				md := laMaxDiff(t, merged, f32(name+".merged"))
				proj, err := m.Project(merged)
				if err != nil {
					t.Fatal(err)
				}
				mp := laMaxDiff(t, proj, f32(name+".proj"))
				t.Logf("%s: merged max diff %.3g, projected %.3g", name, md, mp)
				if md > 1e-4 || mp > 1e-4 {
					t.Errorf("%s: merged %.3g, projected %.3g", name, md, mp)
				}
			}
		})
		for _, mode := range modes {
			t.Run(dev.String()+"/"+mode, func(t *testing.T) {
				g := grids["a"]
				feats, err := m.ImageFeatures(pix["a"], g[0], g[1])
				if err != nil {
					t.Fatal(err)
				}
				want := gens[mode]
				var steps []LocateAnythingStep
				toks, err := m.Generate(want.Prompt, feats, LocateAnythingOptions{Mode: mode, MaxNewTokens: 48,
					RepetitionPenalty: 1.1, TopP: 0.9, OnStep: func(s LocateAnythingStep) { steps = append(steps, s) }})
				if err != nil {
					t.Fatal(err)
				}
				if len(steps) != len(want.Steps) {
					t.Errorf("%d forwards, want %d", len(steps), len(want.Steps))
				}
				worst := 0.0
				for i := range min(len(steps), len(want.Steps)) {
					s, w := steps[i], want.Steps[i]
					if !reflect.DeepEqual(s.InputIDs, w.InputIDs) || !reflect.DeepEqual(s.Positions, w.Positions) {
						t.Fatalf("step %d: inputs %v at %v, want %v at %v", i, s.InputIDs, s.Positions, w.InputIDs, w.Positions)
					}
					lg := genT[mode][fmt.Sprintf("step%d.logits", i)]
					R, V := lg.Dim(0), lg.Dim(1)
					lv := tensor.MustSlice[float32](lg)
					for r, row := range s.Logits {
						off := (R - len(s.Logits) + r) * V
						for j := range V {
							worst = math.Max(worst, math.Abs(float64(row[j]-lv[off+j])))
						}
					}
				}
				t.Logf("%d forwards, logits max diff %.3g", len(steps), worst)
				if worst > 1e-4 {
					t.Errorf("logits differ by %.3g", worst)
				}
				if !reflect.DeepEqual(toks, want.Tokens) {
					t.Errorf("tokens\n %v\nwant\n %v", toks, want.Tokens)
				}
			})
		}
	}
}

// TestLocateAnythingDecodeMatchesReference checks the window decoding
// (generate_utils.sample_tokens + handle_pattern) and next-token sampling
// on crafted logits against the release's functions.
func TestLocateAnythingDecodeMatchesReference(t *testing.T) {
	testfix.Need(t)
	raw, err := os.ReadFile(laDir + "decode.json")
	if err != nil {
		t.Fatal(err)
	}
	var ref struct {
		Generated []int
		Cases     []struct {
			Name, Mode, Type string
			Rep              float64
			TopP             float64 `json:"top_p"`
			Tokens           []int
		}
	}
	if err := json.Unmarshal(raw, &ref); err != nil {
		t.Fatal(err)
	}
	lg, _, err := safetensors.LoadFiles([]string{laDir + "decode.safetensors"}, device.CPU())
	if err != nil {
		t.Fatal(err)
	}
	cr, err := os.ReadFile(laDir + "config.json")
	if err != nil {
		t.Fatal(err)
	}
	cfg, err := ParseLocateAnythingConfig(cr)
	if err != nil {
		t.Fatal(err)
	}
	ids := (&LocateAnything{Cfg: cfg}).ids()
	for _, c := range ref.Cases {
		l := lg[c.Name]
		R, V := l.Dim(0), l.Dim(1)
		lv := tensor.MustSlice[float32](l)
		rows := make([][]float32, R)
		for r := range R {
			rows[r] = lv[r*V : (r+1)*V]
		}
		mode := c.Mode
		if mode == "ar" {
			mode = "hybrid"
		}
		s := laSampler{ids: ids, mode: mode, rep: c.Rep, topP: c.TopP}
		var typ string
		var toks []int
		if c.Mode == "ar" {
			typ, toks = "ar", []int{s.next(rows[0], ref.Generated)}
		} else {
			typ, toks = s.window(rows, ref.Generated)
		}
		if typ != c.Type || !reflect.DeepEqual(toks, c.Tokens) {
			t.Errorf("%s %s rep %g top-p %g: %s %v, want %s %v", c.Name, c.Mode, c.Rep, c.TopP, typ, toks, c.Type, c.Tokens)
		}
	}
}

func TestLocateAnythingText(t *testing.T) {
	q, err := LocateAnythingQuestion("detection", "person, car\nbus")
	if err != nil || q != "Locate all the instances that matches the following description: person</c>car</c>bus." {
		t.Fatalf("%q %v", q, err)
	}
	if _, err := LocateAnythingQuestion("point", ""); err == nil {
		t.Fatal("point without a query")
	}
	p := LocateAnythingPrompt("Point to: cup.", 2)
	if p != "<|im_start|>system\nYou are a helpful assistant.\n<|im_end|>\n<|im_start|>user\n<image 1><img><IMG_CONTEXT><IMG_CONTEXT></img>Point to: cup.<|im_end|>\n<|im_start|>assistant\n" {
		t.Fatalf("prompt %q", p)
	}
	got := ParseLocateAnything("<ref>person</ref><box><100><200><300><400></box><box><0><0><500><1000></box><ref>car</ref><box>none</box><ref>cup</ref><box><250><750></box><|im_end|>", 200, 100)
	want := []LocateAnythingLabel{
		{Label: "person", Shapes: []LocateAnythingShape{{Type: "box", Coords: []float64{20, 20, 60, 40}}, {Type: "box", Coords: []float64{0, 0, 100, 100}}}},
		{Label: "cup", Shapes: []LocateAnythingShape{{Type: "point", Coords: []float64{50, 75}}}},
	}
	if !reflect.DeepEqual(got, want) {
		t.Fatalf("parsed %+v", got)
	}
}
