package cli

import (
	"bytes"
	"encoding/csv"
	"errors"
	"fmt"
	"os"
	"os/signal"
	"strconv"
	"strings"
)

// batchRow is one row of light image -batch: a prompt and the settings
// the row gives (nil: the flags' value).
type batchRow struct {
	prompt, out          string
	seed                 *uint64
	width, height, steps *int
	guidance             *float64
}

// batchSettings are the columns that set something; every other column is
// part of the prompt.
var batchSettings = []string{"o", "seed", "width", "height", "steps", "guidance"}

// readBatchCSV reads the rows of a -batch file. A first row naming at least
// one of "prompt" and the setting columns is a header: the setting columns
// set the image's file, seed, size, steps and guidance, and all the others,
// whatever they are called, are joined with sep in column order to make the
// prompt (empty cells left out). Without a header every column is part of
// the prompt. Rows without a prompt and rows starting with # are skipped.
// It also returns the names of the prompt's columns (nil without a header).
func readBatchCSV(path, sep string) ([]batchRow, []string, error) {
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
		for _, k := range batchSettings {
			if c == k {
				return k
			}
		}
		return ""
	}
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
	var rows []batchRow
	for _, rec := range recs {
		row := batchRow{}
		if len(rec) > 0 && strings.HasPrefix(strings.TrimSpace(rec[0]), "#") {
			continue
		}
		for i, v := range rec {
			v = strings.TrimSpace(v)
			if v == "" || (cols != nil && i >= len(cols)) {
				continue
			}
			if cols == nil || cols[i] == "" {
				if row.prompt != "" {
					row.prompt += sep
				}
				row.prompt += v
				continue
			}
			var err error
			switch cols[i] {
			case "o":
				row.out = v
			case "seed":
				var n uint64
				n, err = strconv.ParseUint(v, 10, 64)
				row.seed = &n
			case "guidance":
				var f float64
				f, err = strconv.ParseFloat(v, 64)
				row.guidance = &f
			default:
				var n int
				if n, err = strconv.Atoi(v); err == nil && n < 0 {
					err = errors.New("negative")
				}
				switch cols[i] {
				case "width":
					row.width = &n
				case "height":
					row.height = &n
				default:
					row.steps = &n
				}
			}
			if err != nil {
				return nil, nil, fmt.Errorf("%s: %s %q of prompt %q: not a valid number", path, cols[i], v, row.prompt)
			}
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
	req, base, random := s.req, s.base, s.randomSeed
	failed := 0
	for i, row := range rows {
		fmt.Fprintf(s.msg, "[%d/%d] %s\n", i+1, len(rows), row.prompt)
		s.req, s.base, s.randomSeed, s.exact = req, base, random, false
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
	s.req, s.base, s.randomSeed = req, base, random
	if failed > 0 {
		return fmt.Errorf("%d of %d images failed", failed, len(rows))
	}
	return nil
}
