package cli

import (
	"bytes"
	"encoding/json"
	"flag"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"time"

	"github.com/sushvibez/light/engine"
	"github.com/sushvibez/light/hub"
	"github.com/sushvibez/light/models"
)

// Mirage's flags on light vision (ignored by Florence-2).
type mirageFlagSet struct {
	sections, fields, maskFormat, language, form *string
	conf, textConf, maskThreshold                *float64
	maxObjects, maxTextLines                     *int
}

func mirageFlags(fs *flag.FlagSet) *mirageFlagSet {
	return &mirageFlagSet{
		sections:      fs.String("sections", "", "mirage: comma list of scene, objects, regions, text, relations, events, reasoning (default all)"),
		fields:        fs.String("fields", "", "mirage: comma list of bbox, score, mask, position, description per object (default all)"),
		maskFormat:    fs.String("mask-format", "largest", "mirage: largest, merged or polygons (0-1000 x, y rings), or bitmap (column-major RLE in pixels)"),
		language:      fs.String("language", "en", "mirage: en, es, fr, pt, de, it, nl, pl, ru, ar or zh"),
		form:          fs.String("form", "", "mirage: fill a form instead of describing: JSON (or @file) of fields {\"enum\": [...]}, {\"type\": \"integer\", \"minimum\", \"maximum\"} or {\"type\": \"string\", \"maxLength\"}"),
		conf:          fs.Float64("conf", 0.3, "mirage: object detection threshold"),
		textConf:      fs.Float64("text-conf", 0.3, "mirage: text-line detection threshold"),
		maskThreshold: fs.Float64("mask-threshold", 0.5, "mirage: mask probability threshold"),
		maxObjects:    fs.Int("max-objects", 64, "most objects: mirage, and Moondream detect / point"),
		maxTextLines:  fs.Int("max-text-lines", 32, "mirage: most text lines"),
	}
}

// isMirage tells a Mirage model name or folder from a Florence-2 one.
func isMirage(repo string) bool {
	if strings.EqualFold(repo, "mirage") || strings.EqualFold(repo, "Cactus-Compute/mirage") {
		return true
	}
	_, err := os.Stat(filepath.Join(repo, "mirage.safetensors"))
	return err == nil
}

// mirageSnapshot is the model folder: repo itself, or the Hub snapshot of
// Cactus-Compute/mirage (config.json, mirage.safetensors 216 MB and
// mirage.cact 22 MB, which holds the tokenizer and the OCR charset).
func mirageSnapshot(repo string) (string, error) {
	if st, err := os.Stat(repo); err == nil && st.IsDir() {
		return repo, nil
	}
	dir := ""
	for _, f := range []string{"config.json", "mirage.cact", "mirage.safetensors"} {
		p, err := hub.Download("Cactus-Compute/mirage", "main", f)
		if err != nil {
			return "", fmt.Errorf("%s: %w", f, err)
		}
		dir = filepath.Dir(p)
	}
	return dir, nil
}

func splitList(s string) []string {
	if s == "" {
		return nil
	}
	var out []string
	for p := range strings.SplitSeq(s, ",") {
		if p = strings.TrimSpace(p); p != "" {
			out = append(out, p)
		}
	}
	return out
}

func runMirage(fs *flag.FlagSet, mf *mirageFlagSet, repo, devName string, maxTokens int, raw bool) error {
	set := map[string]bool{}
	fs.Visit(func(f *flag.Flag) { set[f.Name] = true })
	if !set["max-tokens"] {
		maxTokens = 512
	}
	img, err := engine.LoadImage(fs.Arg(0))
	if err != nil {
		return err
	}
	b := img.Bounds()
	w, h := b.Dx(), b.Dy()
	rgb := make([]byte, 0, w*h*3)
	for y := b.Min.Y; y < b.Max.Y; y++ {
		for x := b.Min.X; x < b.Max.X; x++ {
			r, g, bl, _ := img.At(x, y).RGBA()
			rgb = append(rgb, byte(r>>8), byte(g>>8), byte(bl>>8))
		}
	}
	d, err := engine.PickDevice(devName)
	if err != nil {
		return err
	}
	dir, err := mirageSnapshot(repo)
	if err != nil {
		return err
	}
	t0 := time.Now()
	m, err := models.LoadMirage(dir, d)
	if err != nil {
		return err
	}
	fmt.Fprintf(os.Stderr, "loaded Mirage in %.1f s on %v\n", time.Since(t0).Seconds(), d)
	opts := models.MirageOptions{
		Sections: splitList(*mf.sections), Fields: splitList(*mf.fields),
		Conf: float32(*mf.conf), TextConf: float32(*mf.textConf), MaskThreshold: float32(*mf.maskThreshold),
		MaxObjects: *mf.maxObjects, MaxTextLines: *mf.maxTextLines, MaxTokens: maxTokens,
		MaskFormat: *mf.maskFormat, Language: *mf.language,
	}
	t1 := time.Now()
	if *mf.form != "" {
		spec := []byte(*mf.form)
		if path, ok := strings.CutPrefix(*mf.form, "@"); ok {
			if spec, err = os.ReadFile(path); err != nil {
				return err
			}
		}
		ans, err := m.Extract(rgb, h, w, spec, opts)
		if err != nil {
			return err
		}
		fmt.Fprintf(os.Stderr, "form in %.1f s\n", time.Since(t1).Seconds())
		out, err := models.MirageFormJSON(ans)
		if err != nil {
			return err
		}
		return printIndented(out)
	}
	res, err := m.Describe(rgb, h, w, opts)
	if err != nil {
		return err
	}
	fmt.Fprintf(os.Stderr, "described in %.1f s\n", time.Since(t1).Seconds())
	if raw {
		fmt.Fprintln(os.Stderr, res.Raw)
	}
	out, err := json.Marshal(res)
	if err != nil {
		return err
	}
	return printIndented(out)
}

// printIndented prints JSON indented, keys in their order.
func printIndented(js []byte) error {
	var buf bytes.Buffer
	if err := json.Indent(&buf, js, "", "  "); err != nil {
		return err
	}
	fmt.Println(buf.String())
	return nil
}
