package cli

import (
	"bytes"
	"encoding/csv"
	"errors"
	"fmt"
	"image"
	"os"
	"os/signal"
	"path/filepath"
	"slices"
	"strconv"
	"strings"

	"github.com/sushvibez/light/diffusion"
	"github.com/sushvibez/light/engine"
)

// batchRow is one row of light image -batch: a prompt and the settings
// the row gives (nil: the flags' value).
type batchRow struct {
	prompt, out          string
	seed                 *uint64
	width, height, steps *int
	guidance, strength   *float64
	// images are the row's -image files (nil: the flags'), mask its -mask
	// file ("": the flag's).
	images []string
	mask   string
}

// batchSettings are light image -batch's columns that set something; every
// other column is part of the prompt.
var batchSettings = []string{"o", "seed", "width", "height", "steps", "guidance", "image", "mask", "strength"}

// batchAliases are other names of light image -batch's setting columns.
var batchAliases = map[string]string{"images": "image", "mask-image": "mask", "mask_image": "mask"}

// splitPaths splits a batch cell holding several files (light image's
// image, light video's ref) at its semicolons.
func splitPaths(cell string) []string {
	var out []string
	for _, p := range strings.Split(cell, ";") {
		if p = strings.TrimSpace(p); p != "" {
			out = append(out, p)
		}
	}
	return out
}

// csvRow is one row of a -batch file: the prompt and the row's settings by
// column name (only the non-empty cells).
type csvRow struct {
	prompt string
	set    map[string]string
}

// readCSVRows reads a -batch file. A first row naming at least one of
// "prompt" and the setting columns is a header: the setting columns (and
// their aliases; "output", "file" and "out" are always "o") go to the row's
// settings, and all the others, whatever they are called, are joined with
// sep in column order to make the prompt (empty cells left out). Without a
// header every column is part of the prompt. Rows without a prompt and
// rows starting with # are skipped. It also returns the names of the
// prompt's columns (nil without a header).
func readCSVRows(path, sep string, settings []string, alias map[string]string) ([]csvRow, []string, error) {
	b, err := os.ReadFile(path)
	if err != nil {
		return nil, nil, err
	}
	r := csv.NewReader(bytes.NewReader(bytes.TrimPrefix(b, []byte("\xef\xbb\xbf"))))
	r.FieldsPerRecord, r.LazyQuotes, r.TrimLeadingSpace = -1, true, true
	recs, err := r.ReadAll()
	if err != nil {
		return nil, nil, err
	}
	setting := func(c string) string {
		c = strings.ToLower(strings.TrimSpace(c))
		switch c {
		case "output", "file", "out":
			c = "o"
		}
		if a, ok := alias[c]; ok {
			c = a
		}
		for _, k := range settings {
			if c == k {
				return k
			}
		}
		return ""
	}
	recs = slices.DeleteFunc(recs, func(rec []string) bool { // comments, also above the header
		return len(rec) > 0 && strings.HasPrefix(strings.TrimSpace(rec[0]), "#")
	})
	var cols, parts []string // cols: a setting's name, or "" for a part of the prompt
	if len(recs) > 0 {
		head := false
		for _, c := range recs[0] {
			head = head || setting(c) != "" || strings.EqualFold(strings.TrimSpace(c), "prompt")
		}
		if head {
			for _, c := range recs[0] {
				cols = append(cols, setting(c))
				if setting(c) == "" {
					parts = append(parts, strings.TrimSpace(c))
				}
			}
			if len(parts) == 0 {
				return nil, nil, fmt.Errorf("%s: no column for the prompt", path)
			}
			recs = recs[1:]
		}
	}
	var rows []csvRow
	for _, rec := range recs {
		row := csvRow{set: map[string]string{}}
		for i, v := range rec {
			v = strings.TrimSpace(v)
			if v == "" || (cols != nil && i >= len(cols)) {
				continue
			}
			if cols != nil && cols[i] != "" {
				row.set[cols[i]] = v
				continue
			}
			if row.prompt != "" {
				row.prompt += sep
			}
			row.prompt += v
		}
		if row.prompt != "" {
			rows = append(rows, row)
		}
	}
	if len(rows) == 0 {
		return nil, nil, fmt.Errorf("%s: no prompts", path)
	}
	return rows, parts, nil
}

// num parses a row's setting as a number of type T; nil when the row does
// not give it.
func csvNum[T int | uint64 | float64](path string, row csvRow, name string) (*T, error) {
	v, ok := row.set[name]
	if !ok {
		return nil, nil
	}
	var out T
	var err error
	switch p := any(&out).(type) {
	case *int:
		if *p, err = strconv.Atoi(v); err == nil && *p < 0 {
			err = errors.New("negative")
		}
	case *uint64:
		*p, err = strconv.ParseUint(v, 10, 64)
	case *float64:
		*p, err = strconv.ParseFloat(v, 64)
	}
	if err != nil {
		return nil, fmt.Errorf("%s: %s %q of prompt %q: not a valid number", path, name, v, row.prompt)
	}
	return &out, nil
}

// readBatchCSV reads light image -batch's rows (see readCSVRows). The
// image cell holds one or more files separated by semicolons; files are
// relative to the working directory, as the flags' are (and light video
// -batch's), and must exist.
func readBatchCSV(path, sep string) ([]batchRow, []string, error) {
	raw, parts, err := readCSVRows(path, sep, batchSettings, batchAliases)
	if err != nil {
		return nil, nil, err
	}
	rows := make([]batchRow, len(raw))
	for i, c := range raw {
		row := batchRow{prompt: c.prompt, out: c.set["o"], images: splitPaths(c.set["image"]), mask: c.set["mask"]}
		var e [6]error
		row.seed, e[0] = csvNum[uint64](path, c, "seed")
		row.width, e[1] = csvNum[int](path, c, "width")
		row.height, e[2] = csvNum[int](path, c, "height")
		row.steps, e[3] = csvNum[int](path, c, "steps")
		row.guidance, e[4] = csvNum[float64](path, c, "guidance")
		row.strength, e[5] = csvNum[float64](path, c, "strength")
		if err := errors.Join(e[:]...); err != nil {
			return nil, nil, err
		}
		if s := row.strength; s != nil && (*s <= 0 || *s > 1) {
			return nil, nil, fmt.Errorf("%s: strength %g of prompt %q: want 0 < strength <= 1", path, *s, row.prompt)
		}
		for _, p := range append(slices.Clone(row.images), row.mask) {
			if p != "" && !isFile(p) {
				return nil, nil, fmt.Errorf("%s: prompt %q: no image file %s", path, row.prompt, p)
			}
		}
		rows[i] = row
	}
	return rows, parts, nil
}

// batchImageUse is what a pipeline class does with an image: its reference
// images (refs, at most maxImages, at least minImages), an init image at a
// strength (init), a -mask (mask).
type batchImageUse struct {
	refs, init, mask     bool
	minImages, maxImages int // 0: no limit
}

// batchImageUses are the classes that take an -image; the others take none.
var batchImageUses = map[string]batchImageUse{
	"Flux2KleinPipeline":          {refs: true, init: true},
	"Flux2Pipeline":               {refs: true, init: true},
	"QwenImage21Pipeline":         {refs: true, init: true},
	"Flux3ModularPipeline":        {refs: true},
	diffusion.MiniMaxH3ImageClass: {refs: true},
	diffusion.GLMImageClass:       {refs: true},
	"QwenImageEditPlusPipeline":   {refs: true, minImages: 1, maxImages: 3},
	"ZImagePipeline":              {init: true, maxImages: 1},
	"StableDiffusion3Pipeline":    {init: true, maxImages: 1},
	"FluxPipeline":                {init: true, mask: true, maxImages: 1},
	"FluxFillPipeline":            {init: true, mask: true, maxImages: 1},
}

// checkBatchImages checks every row's image, mask and strength cells
// against what the pipeline class takes, before it loads: flagImages is
// the number of -image files, strengthSet whether -strength was given.
func checkBatchImages(class string, rows []batchRow, flagImages int, strengthSet bool) error {
	use, ok := batchImageUses[class]
	if strings.HasPrefix(class, "StableDiffusion") && class != "StableDiffusion3Pipeline" {
		use, ok = batchImageUse{init: true, mask: true, maxImages: 1}, true
	}
	for i, r := range rows {
		bad := func(format string, a ...any) error {
			return fmt.Errorf("row %d (%q): %s", i+1, r.prompt, fmt.Sprintf(format, a...))
		}
		n := flagImages
		if r.images != nil {
			n = len(r.images)
		}
		switch {
		case !ok && (r.images != nil || r.mask != "" || r.strength != nil):
			return bad("%s takes no image, mask or strength", class)
		case !ok:
			continue
		case r.mask != "" && !use.mask:
			return bad("%s takes no mask (SD 1.5 / SDXL and FLUX.1 inpaint)", class)
		case r.strength != nil && !use.init:
			return bad("%s takes no strength (its images are references)", class)
		case (r.strength != nil || r.mask != "") && n == 0:
			return bad("a strength or mask needs an image")
		case use.refs && use.init && (r.strength != nil || strengthSet) && n > 1:
			return bad("image-to-image (a strength) takes one image (the init image), not %d", n)
		case use.maxImages > 0 && n > use.maxImages:
			return bad("%s takes at most %d image(s), not %d", class, use.maxImages, n)
		case n < use.minImages:
			return bad("%s needs %d to %d images (the image column or -image)", class, use.minImages, use.maxImages)
		}
	}
	return nil
}

// numbered is the next free <stem>_NNN<ext> after *n, for outputs a batch
// row does not name.
func numbered(base, defExt string, n *int) string {
	ext := filepath.Ext(base)
	stem := strings.TrimSuffix(base, ext)
	if ext == "" {
		ext = defExt
	}
	for {
		*n++
		p := fmt.Sprintf("%s_%03d%s", stem, *n, ext)
		if _, err := os.Stat(p); err != nil { // missing, or unusable: saving says why
			return p
		}
	}
}

// batch makes one image per row with the loaded pipeline. A row that fails
// is reported and the others still run; the error counts the failures.
func (s *imageSession) batch(rows []batchRow) error {
	sig := make(chan os.Signal, 1)
	signal.Notify(sig, os.Interrupt)
	defer signal.Stop(sig)
	go func() {
		for range sig {
			fmt.Fprintln(s.msg, "\ninterrupted")
			os.Exit(130)
		}
	}()
	req, base, random, src := s.req, s.base, s.randomSeed, s.imageSrc
	failed := 0
	for i, row := range rows {
		fmt.Fprintf(s.msg, "[%d/%d] %s\n", i+1, len(rows), row.prompt)
		s.req, s.base, s.randomSeed, s.exact, s.imageSrc = req, base, random, false, src
		if err := s.rowImages(row); err != nil {
			fmt.Fprintln(s.msg, "error:", err)
			failed++
			continue
		}
		if row.out != "" {
			s.base, s.exact = row.out, true
		}
		if row.seed != nil {
			s.req.seed, s.randomSeed = *row.seed, false
		}
		if row.width != nil {
			s.req.width = *row.width
		}
		if row.height != nil {
			s.req.height = *row.height
		}
		if row.steps != nil {
			s.req.steps = *row.steps
		}
		if row.guidance != nil {
			s.req.guidance = *row.guidance
		}
		before := s.last
		s.last = ""
		s.generate(row.prompt)
		if s.last == "" {
			failed++
			s.last = before
		}
	}
	s.req, s.base, s.randomSeed, s.imageSrc = req, base, random, src
	if failed > 0 {
		return fmt.Errorf("%d of %d images failed", failed, len(rows))
	}
	return nil
}

// rowImages sets the next image's images, mask and strength from a batch
// row, as the -image, -mask and -strength flags would: a strength makes
// FLUX.2's and Qwen-Image 2.1's image the init image, and a mask without a
// strength (in the row or the flags) takes the inpainting pipeline's
// default strength. The files are read for every row, so each row's images
// are encoded for that row.
func (s *imageSession) rowImages(row batchRow) error {
	if row.images != nil {
		s.req.images = make([]image.Image, len(row.images))
		for k, p := range row.images {
			im, err := engine.LoadImageUpright(p)
			if err != nil {
				return err
			}
			s.req.images[k] = im
		}
		s.imageSrc = row.images
	}
	if row.mask != "" {
		im, err := engine.LoadImageUpright(row.mask)
		if err != nil {
			return err
		}
		s.req.mask = im
		if row.strength == nil && !s.strengthSet && s.caps.maskStrength != 0 {
			s.req.strength = s.caps.maskStrength
		}
	}
	if row.strength != nil {
		s.req.strength, s.req.initMode = *row.strength, s.caps.refs
	}
	return nil
}
