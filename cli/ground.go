package cli

import (
	"context"
	"encoding/json"
	"flag"
	"fmt"
	"image"
	"image/png"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"time"

	"github.com/sushvibez/light/engine"
	"github.com/sushvibez/light/hub"
	"github.com/sushvibez/light/models"
)

// cmdGround is WeVisOne-VL grounding: detection, referring, pointing,
// counting and OCR as boxes / points parsed from the reply, and for
// segmentation / matting one alpha matte per <OBJ> from the pixel decoder.
func cmdGround(args []string) error {
	fs := flag.NewFlagSet("ground", flag.ContinueOnError)
	var mf modelFlags
	mf.register(fs)
	task := fs.String("task", "detection", "task: "+strings.Join(models.WeVisOneTasks, ", ")+" (LocateAnything: "+strings.Join(models.LocateAnythingTasks, ", ")+")")
	query := fs.String("query", "", "what to find: labels for detection / point (comma or newline separated), a phrase for referring / segmentation / matting, the text for ocr_grounding, the object for counting")
	prompt := fs.String("prompt", "", "a raw prompt instead of the task template")
	refBoxes := fs.String("ref-boxes", "", "visual_prompt reference boxes in pixels: x1,y1,x2,y2[;x1,y1,x2,y2 ...]")
	maxTok := fs.Int("max-tokens", 2048, "longest reply")
	temp := fs.Float64("temp", 0, "sampling temperature (0: greedy, as the release's default)")
	decoder := fs.String("decoder", "", "the pixel decoder sidecar (default: mask_decoder.pt of the model's repo or folder)")
	noMasks := fs.Bool("no-masks", false, "skip the pixel decoder even when the reply has <OBJ> tokens")
	maskPNG := fs.String("mask-png", "", "write the mattes as grayscale PNGs: this file holds their union (per pixel maximum), <name>-<i>.png each one")
	out := fs.String("o", "", "write the JSON here instead of stdout")
	var lo locateOpts // LocateAnything only
	fs.StringVar(&lo.mode, "mode", "hybrid", "LocateAnything decoding: hybrid (parallel box decoding with next-token fallback), fast (parallel only) or slow (next-token only)")
	fs.Float64Var(&lo.topP, "top-p", 0.9, "LocateAnything: nucleus cut before the box thresholds (the release's 0.9)")
	fs.Float64Var(&lo.rep, "repetition-penalty", 1.1, "LocateAnything: repetition penalty (the release's 1.1)")
	fs.Uint64Var(&lo.seed, "seed", 0, "LocateAnything: sampling seed (with -temp)")
	fs.IntVar(&lo.limit, "token-limit", models.LocateAnythingTokenLimit, "LocateAnything: largest image in 14 px patches before downscaling (the release's in_token_limit)")
	fs.Usage = func() {
		fmt.Fprintln(os.Stderr, "usage: light ground [flags] <model> <image>\n\nWeVisOne-VL (tencent/WeVisOne-VL-2B / -4B, a Qwen3-VL with coordinate tokens and a pixel decoder):\nopen-vocabulary detection, referring, pointing, counting and OCR as boxes / points, and for\n-task segmentation or matting one alpha matte per instance. Prints JSON: the reply, the\nparsed boxes / points in pixels and each matte's box and area.\n\nLocateAnything (nvidia/LocateAnything-3B, NVIDIA License: non-commercial research and evaluation\nonly): detection, referring, pointing, scene text and GUI elements with Parallel Box Decoding\n(-mode, -top-p, -repetition-penalty, -seed, -token-limit).\n\nflags:")
		fs.PrintDefaults()
	}
	if err := parseFlags(fs, args); err != nil {
		return err
	}
	if fs.NArg() != 2 {
		fs.Usage()
		return fmt.Errorf("want a model and an image")
	}
	if isLocateAnything(fs.Arg(0)) {
		var bad []string
		fs.Visit(func(f *flag.Flag) {
			switch f.Name {
			case "dtype", "ref-boxes", "decoder", "no-masks", "mask-png":
				bad = append(bad, "-"+f.Name)
			}
		})
		if len(bad) > 0 {
			return fmt.Errorf("%s: not for LocateAnything", strings.Join(bad, ", "))
		}
		lo.device, lo.task, lo.query, lo.prompt, lo.maxTok, lo.temp, lo.out = mf.device, *task, *query, *prompt, *maxTok, *temp, *out
		return groundLocate(fs.Arg(0), fs.Arg(1), lo)
	}
	img, err := engine.LoadImage(fs.Arg(1))
	if err != nil {
		return err
	}
	W, H := img.Bounds().Dx(), img.Bounds().Dy()
	q := *query
	if t := strings.ToLower(*task); t == "detection" || t == "point" {
		q = strings.ReplaceAll(q, ",", "\n")
	}
	var refs [][4]float64
	if *refBoxes != "" {
		for _, b := range strings.Split(*refBoxes, ";") {
			parts := strings.Split(b, ",")
			if len(parts) != 4 {
				return fmt.Errorf("-ref-boxes: %q is not x1,y1,x2,y2", b)
			}
			var r [4]float64
			for i, p := range parts {
				if r[i], err = strconv.ParseFloat(strings.TrimSpace(p), 64); err != nil {
					return fmt.Errorf("-ref-boxes: %w", err)
				}
			}
			refs = append(refs, r)
		}
	}
	text := *prompt
	if text == "" {
		if text, err = models.WeVisOnePrompt(*task, q, refs, W, H); err != nil {
			return err
		}
	}

	entries, err := catalog()
	if err != nil {
		return err
	}
	e, err := resolveChat(entries, fs.Arg(0))
	if err != nil {
		return err
	}
	t0 := time.Now()
	m, err := engine.Load(mf.spec(e))
	if err != nil {
		return err
	}
	cfg := engine.WeVisOneImageConfig()
	m.QwenImage = &cfg
	fmt.Fprintf(os.Stderr, "loaded %s in %.1f s on %v\n", e.Spec.ID, time.Since(t0).Seconds(), m.Dev)

	msgs := []engine.Message{
		{Role: "system", Content: "You are a helpful assistant."},
		{Role: "user", Content: text, Images: []image.Image{img}},
	}
	reply, st, err := m.Generate(context.Background(), msgs, engine.GenOpts{MaxTokens: *maxTok, Temperature: float32(*temp)}, nil)
	if err != nil {
		return err
	}
	reply = strings.TrimSpace(reply)
	fmt.Fprintf(os.Stderr, "%d tokens in %.1f s\n", st.Tokens, (st.PrefillMS+st.DecodeMS)/1000)

	type maskOut struct {
		Index int        `json:"index"`
		Box   [4]float64 `json:"box"`  // the decoder's box, pixels
		Area  int        `json:"area"` // pixels with alpha >= 0.5
		File  string     `json:"file,omitempty"`
	}
	res := struct {
		Model       string                 `json:"model"`
		Task        string                 `json:"task"`
		Prompt      string                 `json:"prompt"`
		Reply       string                 `json:"reply"`
		Width       int                    `json:"width"`
		Height      int                    `json:"height"`
		Predictions []models.WeVisOneLabel `json:"predictions"`
		Masks       []maskOut              `json:"masks,omitempty"`
		MaskFile    string                 `json:"mask_file,omitempty"`
	}{Model: e.Spec.ID, Task: *task, Prompt: text, Reply: reply, Width: W, Height: H,
		Predictions: models.ParseWeVisOnePredictions(reply, W, H)}
	if res.Predictions == nil {
		res.Predictions = []models.WeVisOneLabel{}
	}

	boxes := models.ParseWeVisOneSegBoxes(reply)
	if len(boxes) > 0 && !*noMasks {
		probs, used, err := groundMasks(m, e.Spec.Repo, *decoder, msgs, st.IDs, img, boxes)
		if err != nil {
			return err
		}
		var union []float32
		if *maskPNG != "" {
			union = make([]float32, W*H)
		}
		for i, p := range probs {
			mo := maskOut{Index: i, Box: [4]float64{used[i][0] * float64(W), used[i][1] * float64(H), used[i][2] * float64(W), used[i][3] * float64(H)}}
			for k, v := range p {
				if v >= 0.5 {
					mo.Area++
				}
				if union != nil {
					union[k] = max(union[k], v)
				}
			}
			if *maskPNG != "" && len(probs) > 1 {
				ext := filepath.Ext(*maskPNG)
				mo.File = fmt.Sprintf("%s-%d%s", strings.TrimSuffix(*maskPNG, ext), i, ext)
				if err := writeAlphaPNG(mo.File, p, W, H); err != nil {
					return err
				}
			}
			res.Masks = append(res.Masks, mo)
		}
		if union != nil {
			if err := writeAlphaPNG(*maskPNG, union, W, H); err != nil {
				return err
			}
			res.MaskFile = *maskPNG
		}
	}
	b, err := json.MarshalIndent(res, "", "  ")
	if err != nil {
		return err
	}
	b = append(b, '\n')
	if *out != "" {
		return os.WriteFile(*out, b, 0o644)
	}
	_, err = os.Stdout.Write(b)
	return err
}

// groundMasks runs WeVisOne-VL's pixel decoder on a reply: the reply
// teacher-forced for the <OBJ> states and pre-merge features, then the
// decoder in batches of 16 queries (the release's decoder_batch_size: the
// queries of a batch attend to each other). It returns one photo-size
// alpha matte per decoded box and those boxes.
func groundMasks(m *engine.Model, repo, decPath string, msgs []engine.Message, reply []int32, img image.Image, boxes [][4]float64) ([][]float32, [][4]float64, error) {
	if decPath == "" {
		if st, err := os.Stat(repo); err == nil && st.IsDir() {
			decPath = filepath.Join(repo, "mask_decoder.pt")
		} else {
			p, err := hub.Download(repo, "main", "mask_decoder.pt")
			if err != nil {
				return nil, nil, fmt.Errorf("pixel decoder: %w", err)
			}
			decPath = p
		}
	}
	dec, err := models.LoadWeVisOneDecoder(decPath, nil, m.Dev)
	if err != nil {
		return nil, nil, err
	}
	seg := dec.SegTokenID
	if id := m.Tok.TokenToID("<OBJ>"); id >= 0 {
		if seg != 0 && int64(id) != seg {
			return nil, nil, fmt.Errorf("<OBJ> token mismatch: tokenizer %d, decoder %d", id, seg)
		}
		seg = int64(id)
	}
	if seg == 0 {
		return nil, nil, fmt.Errorf("the tokenizer has no <OBJ> token and the decoder records none")
	}
	t0 := time.Now()
	f, err := m.WeVisOneFeatures(msgs, reply, dec.Cfg.VisionFeatureLayers, seg)
	if err != nil {
		return nil, nil, err
	}
	if f.TSeg == nil {
		return nil, nil, fmt.Errorf("the teacher-forced reply has no <OBJ> token")
	}
	n := min(len(boxes), f.TSeg.Dim(0))
	rgb, w, h := models.ImageRGB(img)
	canvas, err := models.WeVisOneCanvas(rgb, w, h, dec.Cfg.CNNImageSize, m.Dev)
	if err != nil {
		return nil, nil, err
	}
	var probs [][]float32
	const batch = 16
	for s := 0; s < n; s += batch {
		e := min(n, s+batch)
		var b32 [][4]float32
		for _, b := range boxes[s:e] {
			b32 = append(b32, [4]float32{float32(b[0]), float32(b[1]), float32(b[2]), float32(b[3])})
		}
		ts, err := f.TSeg.Narrow(0, s, e-s)
		if err == nil {
			ts, err = ts.Contiguous()
		}
		if err != nil {
			return nil, nil, err
		}
		out, err := dec.Forward(canvas, f.Maps, ts, b32)
		if err != nil {
			return nil, nil, err
		}
		p, err := models.WeVisOneMaskProbs(out.Logits, w, h)
		if err != nil {
			return nil, nil, err
		}
		probs = append(probs, p...)
	}
	fmt.Fprintf(os.Stderr, "decoded %d mattes in %.1f s\n", n, time.Since(t0).Seconds())
	return probs, boxes[:n], nil
}

func writeAlphaPNG(path string, alpha []float32, w, h int) error {
	g := image.NewGray(image.Rect(0, 0, w, h))
	for i, v := range alpha {
		g.Pix[i] = uint8(min(max(v, 0), 1)*255 + 0.5)
	}
	f, err := os.Create(path)
	if err != nil {
		return err
	}
	if err := png.Encode(f, g); err != nil {
		f.Close()
		return err
	}
	return f.Close()
}
