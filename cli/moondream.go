package cli

import (
	"encoding/json"
	"fmt"
	"math/rand/v2"
	"os"
	"strings"
	"time"

	"github.com/sushvibez/light/engine"
	"github.com/sushvibez/light/hub"
	"github.com/sushvibez/light/models"
	"github.com/sushvibez/light/tokenizer"
)

// moondreamRequest is one Moondream 2 task: light vision -model moondream,
// or light run moondream (a query, with or without -image).
type moondreamRequest struct {
	repo, device, task, text, length, image, tokenizer string
	temp, topP                                         float64
	seed                                               uint64
	maxTokens, maxObjects                              int
}

// moondreamRepo maps the alias to the Hub repo.
func moondreamRepo(name string) string {
	if name == "moondream" || name == "moondream2" {
		return "vikhyatk/moondream2"
	}
	return name
}

// moondreamTokenizer is the tokenizer MoondreamModel loads
// (moondream/starmie-v1; the repo's own tokenizer.json is an older one).
func moondreamTokenizer(path string) (tokenizer.Tokenizer, error) {
	if path == "" {
		p, err := hub.Download("moondream/starmie-v1", "main", "tokenizer.json")
		if err != nil {
			return nil, fmt.Errorf("moondream tokenizer: %w", err)
		}
		path = p
	}
	return tokenizer.Load(path)
}

func moondreamVision(r moondreamRequest) error {
	switch r.task {
	case "caption", "query", "detect", "point":
	default:
		return fmt.Errorf("moondream: task %q (caption, query, detect, point)", r.task)
	}
	if r.task != "caption" && r.text == "" {
		return fmt.Errorf("moondream: -task %s needs -text", r.task)
	}
	return runMoondream(r)
}

func runMoondream(r moondreamRequest) error {
	d, err := engine.PickDevice(r.device)
	if err != nil {
		return err
	}
	dir, err := visionSnapshot(moondreamRepo(r.repo))
	if err != nil {
		return err
	}
	tok, err := moondreamTokenizer(r.tokenizer)
	if err != nil {
		return err
	}
	t0 := time.Now()
	m, err := models.LoadMoondream(dir, d)
	if err != nil {
		return err
	}
	fmt.Fprintf(os.Stderr, "loaded Moondream 2 in %.1f s on %v\n", time.Since(t0).Seconds(), d)

	t1 := time.Now()
	st := &models.MoondreamState{}
	w, h := 0, 0
	if r.image != "" {
		img, err := engine.LoadImage(r.image)
		if err != nil {
			return err
		}
		w, h = img.Bounds().Dx(), img.Bounds().Dy()
		if st, err = m.EncodeImage(img); err != nil {
			return err
		}
		fmt.Fprintf(os.Stderr, "encoded the image in %.1f s\n", time.Since(t1).Seconds())
	} else if r.task != "query" {
		return fmt.Errorf("moondream: -task %s needs an image", r.task)
	}

	t2 := time.Now()
	switch r.task {
	case "caption", "query":
		var prompt []int32
		if r.task == "caption" {
			if prompt, err = m.CaptionPrompt(r.length); err != nil {
				return err
			}
		} else {
			prompt = m.QueryPrompt(tok.Encode(r.text))
			if r.image == "" {
				prompt = append([]int32{m.Cfg.Tokenizer.BOS}, prompt...)
			}
		}
		opt := models.MoondreamSampling{MaxTokens: r.maxTokens, Temperature: r.temp, TopP: r.topP}
		if r.seed != 0 {
			opt.Rand = rand.New(rand.NewPCG(r.seed, r.seed))
		}
		ids, err := m.Answer(st, prompt, opt)
		if err != nil {
			return err
		}
		fmt.Fprintf(os.Stderr, "%s: %d tokens in %.1f s\n", r.task, len(ids), time.Since(t2).Seconds())
		fmt.Println(strings.TrimSpace(tok.Decode(ids)))
		return nil
	}
	// detect / point: " " + the object, as MoondreamModel encodes it.
	prompt := m.PointPrompt(tok.Encode(" " + r.text))
	if r.task == "detect" {
		prompt = m.DetectPrompt(tok.Encode(" " + r.text))
	}
	objs, err := m.Points(st, prompt, r.task == "detect", r.maxObjects)
	if err != nil {
		return err
	}
	fmt.Fprintf(os.Stderr, "%s: %d objects in %.1f s\n", r.task, len(objs), time.Since(t2).Seconds())
	type point struct {
		X  float64 `json:"x"`
		Y  float64 `json:"y"`
		PX float64 `json:"x_px"`
		PY float64 `json:"y_px"`
	}
	type box struct {
		XMin float64    `json:"x_min"`
		YMin float64    `json:"y_min"`
		XMax float64    `json:"x_max"`
		YMax float64    `json:"y_max"`
		Box  [4]float64 `json:"box"` // pixels x0, y0, x1, y1
	}
	var out any
	if r.task == "detect" {
		bs := []box{}
		for _, o := range objs {
			bs = append(bs, box{o.XMin, o.YMin, o.XMax, o.YMax,
				[4]float64{o.XMin * float64(w), o.YMin * float64(h), o.XMax * float64(w), o.YMax * float64(h)}})
		}
		out = map[string]any{"objects": bs}
	} else {
		ps := []point{}
		for _, o := range objs {
			ps = append(ps, point{o.X, o.Y, o.X * float64(w), o.Y * float64(h)})
		}
		out = map[string]any{"points": ps}
	}
	b, err := json.MarshalIndent(out, "", "  ")
	if err != nil {
		return err
	}
	fmt.Println(string(b))
	return nil
}
