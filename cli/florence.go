package cli

import (
	"encoding/json"
	"flag"
	"fmt"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"time"

	"github.com/sushvibez/light/engine"
	"github.com/sushvibez/light/models"
	"github.com/sushvibez/light/tensor"
	"github.com/sushvibez/light/tokenizer"
)

// cmdVision runs a Florence-2 task on one image: a caption, object
// detection, OCR, phrase grounding, region tasks, segmentation polygons.
func cmdVision(args []string) error {
	fs := flag.NewFlagSet("vision", flag.ContinueOnError)
	dev := fs.String("device", "", "cpu, webgpu or gpu (default: CUDA when present, else cpu)")
	repo := fs.String("model", "microsoft/Florence-2-base", "Florence-2 repo or folder: microsoft/Florence-2-base (0.23B) or -large (0.77B), or florence-community/Florence-2-* (MIT); mirage (Cactus-Compute/mirage, 54M, Apache 2.0) or a Mirage folder; or moondream (vikhyatk/moondream2, 1.9B, Apache 2.0) or a folder holding it")
	task := fs.String("task", "caption", "caption, detailed, more-detailed, od, dense, proposal, ocr, ocr-region, ground, refseg, region-seg, ovd, region-category, region-describe, region-ocr, or a task token such as <OD>; Moondream: caption, query, detect, point")
	text := fs.String("text", "", "the task's input: the caption for ground, the expression for refseg / ovd; Moondream: the question for query, the object for detect / point")
	length := fs.String("length", "normal", "Moondream caption length: short, normal, long")
	temp := fs.Float64("temp", 0.5, "Moondream caption / query sampling temperature (0: greedy)")
	topP := fs.Float64("top-p", 0.3, "Moondream caption / query nucleus mass")
	seed := fs.Uint64("seed", 0, "Moondream sampling seed (0: random)")
	tokPath := fs.String("tokenizer", "", "Moondream tokenizer.json (default: moondream/starmie-v1 from the Hub)")
	region := fs.String("region", "", "x0,y0,x1,y1 in pixels: the region for region-seg and the region-* tasks")
	maxNew := fs.Int("max-tokens", 1024, "most tokens to generate")
	ngram := fs.Int("no-repeat-ngram", -1, "ban repeating n-grams of this size (-1: the model's, 3; 0: off)")
	beams := fs.Int("beams", 0, "Florence-2 beam search width (0: the model's generation config, 3 as on the model cards; 1: greedy)")
	asJSON := fs.Bool("json", false, "print the result as JSON (detection, OCR regions and polygons always are)")
	raw := fs.Bool("raw", false, "also print the decoded answer with its location tokens")
	mf := mirageFlags(fs)
	fs.Usage = func() {
		fmt.Fprintln(os.Stderr, "usage: light vision [flags] <image>\n\nRuns a Florence-2 task on an image (beam search with the checkpoint's 3 beams; -beams 1 is greedy):\na caption, objects with boxes (JSON, pixels x0, y0, x1, y1), text, phrases of a caption\nlocated, a region described, segmentation polygons.\n\nWith -model moondream (vikhyatk/moondream2): -task caption (-length), query (-text the\nquestion), detect / point (-text the object; JSON in [0, 1] and pixels).\n\nWith -model mirage (Cactus-Compute/mirage): scene, objects with boxes and masks, regions,\ntext lines read by its OCR head, relations and events as JSON, or a filled -form.\n\nflags:")
		fs.PrintDefaults()
	}
	if err := parseFlags(fs, args); err != nil {
		return err
	}
	if fs.NArg() != 1 {
		fs.Usage()
		return fmt.Errorf("want one image")
	}
	if isMirage(*repo) {
		return runMirage(fs, mf, *repo, *dev, *maxNew, *raw)
	}
	if models.IsMoondreamRepo(*repo) {
		return moondreamVision(moondreamRequest{repo: *repo, device: *dev, task: *task, text: *text, length: *length,
			image: fs.Arg(0), temp: *temp, topP: *topP, seed: *seed, maxTokens: *maxNew, maxObjects: *mf.maxObjects, tokenizer: *tokPath})
	}
	token, needsInput, err := models.Florence2TaskToken(*task)
	if err != nil {
		return err
	}
	img, err := engine.LoadImage(fs.Arg(0))
	if err != nil {
		return err
	}
	w, h := img.Bounds().Dx(), img.Bounds().Dy()
	input := *text
	if *region != "" {
		var box [4]float64
		parts := strings.Split(*region, ",")
		if len(parts) != 4 {
			return fmt.Errorf("-region %q: want x0,y0,x1,y1", *region)
		}
		for i, p := range parts {
			if box[i], err = strconv.ParseFloat(strings.TrimSpace(p), 64); err != nil {
				return fmt.Errorf("-region %q: %w", *region, err)
			}
		}
		input = models.Florence2Region(box, w, h)
	}
	if needsInput && input == "" {
		return fmt.Errorf("task %s needs -text (or -region for the region tasks)", token)
	}
	prompt, err := models.Florence2Prompt(token, input)
	if err != nil {
		return err
	}

	d, err := engine.PickDevice(*dev)
	if err != nil {
		return err
	}
	dir, err := visionSnapshot(*repo)
	if err != nil {
		return err
	}
	t0 := time.Now()
	m, err := models.LoadFlorence2(dir, d)
	if err != nil {
		return err
	}
	tok, err := florence2Tokenizer(dir)
	if err != nil {
		return err
	}
	pc, err := models.Florence2ImageProcessor(dir)
	if err != nil {
		return err
	}
	fmt.Fprintf(os.Stderr, "loaded Florence-2 in %.1f s on %v\n", time.Since(t0).Seconds(), d)

	t1 := time.Now()
	p, err := models.PreprocessImage(img, pc)
	if err != nil {
		return err
	}
	px, err := tensor.New(p.Pixels, []int{1, 3, p.H, p.W}, d)
	if err != nil {
		return err
	}
	feats, err := m.ImageFeatures(px)
	if err != nil {
		return err
	}
	ids := append([]int32{int32(m.Cfg.BOS)}, tok.Encode(prompt)...)
	ids = append(ids, int32(m.Cfg.EOS))
	enc, err := m.Encode(feats, ids)
	if err != nil {
		return err
	}
	opt := models.Florence2GenOptions{MaxNewTokens: *maxNew, NoRepeatNgram: *ngram, NumBeams: *beams}
	if *ngram < 0 {
		opt.NoRepeatNgram = m.Cfg.NoRepeatNgram
	}
	if *beams <= 0 {
		opt.NumBeams = m.Cfg.NumBeams
	}
	seq, err := m.Generate(enc, opt)
	if err != nil {
		return err
	}
	answer := tok.Decode(seq)
	fmt.Fprintf(os.Stderr, "%s: %d tokens in %.1f s\n", token, len(seq)-1, time.Since(t1).Seconds())
	if *raw {
		fmt.Fprintln(os.Stderr, answer)
	}
	r, err := models.Florence2Parse(token, answer, w, h)
	if err != nil {
		return err
	}
	if !*asJSON && r.Boxes == nil && r.Quads == nil && r.Polygons == nil {
		fmt.Println(r.Text)
		return nil
	}
	b, err := json.MarshalIndent(r, "", "  ")
	if err != nil {
		return err
	}
	fmt.Println(string(b))
	return nil
}

// florence2Tokenizer loads dir/tokenizer.json with the task and location
// tokens Florence2Processor adds (microsoft/Florence-2-*'s file lacks
// them; florence-community's has them).
func florence2Tokenizer(dir string) (tokenizer.Tokenizer, error) {
	tok, err := tokenizer.Load(filepath.Join(dir, "tokenizer.json"))
	if err != nil {
		return nil, err
	}
	extra := models.Florence2ExtraTokens()
	if tok.TokenToID(extra[0]) >= 0 {
		return tok, nil
	}
	reg, ok := tok.(tokenizer.SpecialRegistrar)
	next := tok.VocabSize()
	if !ok || tok.IDToToken(int32(next-1)) == "" || tok.IDToToken(int32(next)) != "" {
		return nil, fmt.Errorf("florence2: cannot add the location tokens to %s (vocabulary of %d not dense)", dir, next)
	}
	for i, t := range extra {
		reg.RegisterSpecial(t, int32(next+i))
	}
	return tok, nil
}
