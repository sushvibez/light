package cli

import (
	"bytes"
	"encoding/csv"
	"encoding/json"
	"flag"
	"fmt"
	"io"
	"math"
	"os"
	"sort"
	"strconv"
	"strings"
	"time"

	"github.com/sushvibez/light/engine"
	"github.com/sushvibez/light/models"
)

const forecastUsage = `usage: light forecast [flags] [file]

Forecast time series with TimesFM (google/timesfm-2.5-200m-pytorch by default;
also its transformers conversion and google/timesfm-2.0-500m-pytorch). The
series come from the file, or stdin when there is none, oldest value first.

Input, CSV or JSON (JSON when it starts with [ or {):
  CSV   one series per column. A first row that is not numeric names the
        columns; a column with other text (such as dates) is skipped.
        Columns may end at different rows. An empty cell, NA, NaN or null
        is a missing value (leading ones are dropped, the rest
        interpolated). -rows reads one series per row instead.
  JSON  [1, 2, 3]                    one series
        [[1, 2, 3], [4, 5]]          several
        {"sales": [1, 2], "x": [3]}  several, named (null is missing)

Output: CSV with a row per step: step, then per series its point forecast
(the median for 2.5, the mean for 2.0) and, with -quantiles, the 0.1 ... 0.9
quantiles. -json writes [{"name", "point", "quantiles": {"0.1": [...]}}].

Examples:
  light forecast -horizon 24 < sales.csv
  echo [3,4,5,4,3,4,5,4,3,4,5] | light forecast -horizon 8 -quantiles -json

flags:`

func cmdForecast(args []string) error {
	fs := flag.NewFlagSet("forecast", flag.ContinueOnError)
	model := fs.String("model", "google/timesfm-2.5-200m-pytorch", "a TimesFM 2.5 / 2.0 repo, folder or model.safetensors")
	horizon := fs.Int("horizon", 0, "steps to forecast (required)")
	ctx := fs.Int("context", 0, "most recent values to use (0: 2.5 the whole series, at most 16384 - horizon; 2.0 its 2048)")
	quant := fs.Bool("quantiles", false, "also write the 0.1 ... 0.9 quantiles")
	asJSON := fs.Bool("json", false, "write JSON instead of CSV")
	rows := fs.Bool("rows", false, "CSV input: one series per row (first cell a name when it is not numeric)")
	freq := fs.Int("freq", 0, "TimesFM 2.0 frequency: 0 high (daily or finer), 1 medium (weekly, monthly), 2 low (quarterly, yearly)")
	noNorm := fs.Bool("no-normalize", false, "2.5: do not normalise the context before decoding")
	noFlip := fs.Bool("no-flip", false, "2.5: skip flip invariance (one decode instead of two)")
	noPos := fs.Bool("no-positive", false, "do not clamp at zero when the context has no negative values")
	noCQ := fs.Bool("no-continuous-quantiles", false, "2.5: take quantiles from the point head instead of the continuous quantile head")
	noFix := fs.Bool("no-fix-crossing", false, "2.5: leave crossing quantiles as they are")
	dev := fs.String("device", "", "cpu, webgpu or gpu (default: CUDA when present, else cpu)")
	fs.Usage = func() {
		fmt.Fprintln(os.Stderr, forecastUsage)
		fs.PrintDefaults()
	}
	if err := parseFlags(fs, args); err != nil {
		return err
	}
	if *horizon <= 0 || fs.NArg() > 1 {
		fs.Usage()
		return fmt.Errorf("want -horizon N and at most one input file")
	}
	var raw []byte
	var err error
	if fs.NArg() == 1 {
		raw, err = os.ReadFile(fs.Arg(0))
	} else {
		raw, err = io.ReadAll(os.Stdin)
	}
	if err != nil {
		return err
	}
	names, series, err := ParseSeries(raw, *rows)
	if err != nil {
		return err
	}
	d, err := engine.PickDevice(*dev)
	if err != nil {
		return err
	}
	path := *model
	if st, err := os.Stat(path); err != nil || st.IsDir() {
		if path, err = visionSnapshot(*model); err != nil {
			return err
		}
	}
	t0 := time.Now()
	m, err := models.LoadTimesFM(path, d)
	if err != nil {
		return err
	}
	t1 := time.Now()
	o := models.DefaultTimesFMOptions(*horizon)
	o.Context, o.Freq = *ctx, *freq
	o.NormalizeInputs, o.FlipInvariance, o.InferPositive = !*noNorm, !*noFlip, !*noPos
	o.ContinuousQuantiles, o.FixQuantileCrossing = !*noCQ, !*noFix
	fc, err := m.Forecast(series, o)
	if err != nil {
		return err
	}
	fmt.Fprintf(os.Stderr, "TimesFM %d.%d: %d series, loaded in %.1f s, forecast in %.2f s on %v\n",
		m.Version/10, m.Version%10, len(series), t1.Sub(t0).Seconds(), time.Since(t1).Seconds(), d)
	return writeForecast(os.Stdout, names, fc, m.Quantiles, *quant, *asJSON)
}

func writeForecast(w io.Writer, names []string, fc []models.TimesFMForecast, levels []float64, quant, asJSON bool) error {
	qname := func(q float64) string { return strconv.FormatFloat(q, 'g', -1, 64) }
	if asJSON {
		type entry struct {
			Name      string               `json:"name"`
			Point     []float32            `json:"point"`
			Quantiles map[string][]float32 `json:"quantiles,omitempty"`
		}
		out := make([]entry, len(fc))
		for i, f := range fc {
			out[i] = entry{Name: names[i], Point: f.Point}
			if quant {
				out[i].Quantiles = map[string][]float32{}
				for j, q := range levels {
					for _, r := range f.Quantiles {
						out[i].Quantiles[qname(q)] = append(out[i].Quantiles[qname(q)], r[j])
					}
				}
			}
		}
		enc := json.NewEncoder(w)
		enc.SetIndent("", " ")
		return enc.Encode(out)
	}
	cw := csv.NewWriter(w)
	head := []string{"step"}
	for i := range fc {
		head = append(head, names[i])
		if quant {
			for _, q := range levels {
				head = append(head, names[i]+"_q"+qname(q))
			}
		}
	}
	if err := cw.Write(head); err != nil {
		return err
	}
	f32 := func(v float32) string { return strconv.FormatFloat(float64(v), 'g', 7, 32) }
	for t := range len(fc[0].Point) {
		row := []string{strconv.Itoa(t + 1)}
		for _, f := range fc {
			row = append(row, f32(f.Point[t]))
			if quant {
				for _, v := range f.Quantiles[t] {
					row = append(row, f32(v))
				}
			}
		}
		if err := cw.Write(row); err != nil {
			return err
		}
	}
	cw.Flush()
	return cw.Error()
}

// ParseSeries reads series from CSV (a series per column, or per row with
// rows) or JSON (an array of numbers, an array of arrays, or an object of
// named arrays), as `light forecast -h` describes. Missing values are NaN.
func ParseSeries(raw []byte, rows bool) (names []string, series [][]float64, err error) {
	raw = bytes.TrimPrefix(raw, []byte("\xef\xbb\xbf"))
	trim := bytes.TrimSpace(raw)
	if len(trim) == 0 {
		return nil, nil, fmt.Errorf("forecast: no input")
	}
	if trim[0] == '[' || trim[0] == '{' {
		names, series, err = parseSeriesJSON(trim)
	} else {
		names, series, err = parseSeriesCSV(raw, rows)
	}
	if err != nil {
		return nil, nil, err
	}
	if len(series) == 0 {
		return nil, nil, fmt.Errorf("forecast: no series in the input")
	}
	return names, series, nil
}

func parseSeriesJSON(raw []byte) ([]string, [][]float64, error) {
	vec := func(v []*float64) []float64 {
		out := make([]float64, len(v))
		for i, x := range v {
			if x == nil {
				out[i] = math.NaN()
			} else {
				out[i] = *x
			}
		}
		return out
	}
	var one []*float64
	if json.Unmarshal(raw, &one) == nil {
		return []string{"series"}, [][]float64{vec(one)}, nil
	}
	var many [][]*float64
	if json.Unmarshal(raw, &many) == nil {
		var names []string
		var out [][]float64
		for i, s := range many {
			names = append(names, fmt.Sprintf("series%d", i+1))
			out = append(out, vec(s))
		}
		return names, out, nil
	}
	var named map[string][]*float64
	if err := json.Unmarshal(raw, &named); err != nil {
		return nil, nil, fmt.Errorf("forecast: JSON input is not [numbers], [[numbers]] or {name: [numbers]}: %w", err)
	}
	// Keep the object's key order.
	dec := json.NewDecoder(bytes.NewReader(raw))
	var names []string
	depth := 0
	for {
		tok, err := dec.Token()
		if err != nil {
			break
		}
		switch t := tok.(type) {
		case json.Delim:
			if t == '{' || t == '[' {
				depth++
			} else {
				depth--
			}
		case string:
			if depth == 1 {
				names = append(names, t)
			}
		}
	}
	if len(names) != len(named) {
		names = names[:0]
		for k := range named {
			names = append(names, k)
		}
		sort.Strings(names)
	}
	var out [][]float64
	for _, n := range names {
		out = append(out, vec(named[n]))
	}
	return names, out, nil
}

func parseCell(s string) (float64, bool, bool) {
	s = strings.TrimSpace(s)
	switch strings.ToLower(s) {
	case "", "na", "nan", "null", "n/a":
		return math.NaN(), true, true
	}
	v, err := strconv.ParseFloat(s, 64)
	return v, err == nil, false
}

func parseSeriesCSV(raw []byte, rows bool) ([]string, [][]float64, error) {
	r := csv.NewReader(bytes.NewReader(raw))
	r.FieldsPerRecord = -1
	r.TrimLeadingSpace = true
	recs, err := r.ReadAll()
	if err != nil {
		return nil, nil, fmt.Errorf("forecast: CSV: %w", err)
	}
	var kept [][]string
	for _, rec := range recs {
		if len(rec) == 1 && strings.TrimSpace(rec[0]) == "" {
			continue
		}
		kept = append(kept, rec)
	}
	if len(kept) == 0 {
		return nil, nil, fmt.Errorf("forecast: empty CSV")
	}
	if rows {
		var names []string
		var out [][]float64
		for i, rec := range kept {
			name := fmt.Sprintf("series%d", i+1)
			if _, ok, missing := parseCell(rec[0]); !ok && !missing {
				name, rec = strings.TrimSpace(rec[0]), rec[1:]
			}
			s := make([]float64, 0, len(rec))
			for _, c := range rec {
				v, ok, _ := parseCell(c)
				if !ok {
					return nil, nil, fmt.Errorf("forecast: row %d: %q is not a number", i+1, c)
				}
				s = append(s, v)
			}
			for len(s) > 0 && math.IsNaN(s[len(s)-1]) {
				s = s[:len(s)-1]
			}
			names, out = append(names, name), append(out, s)
		}
		return names, out, nil
	}
	cols := 0
	for _, rec := range kept {
		cols = max(cols, len(rec))
	}
	header := false
	for _, c := range kept[0] {
		if _, ok, missing := parseCell(c); !ok && !missing {
			header = true
		}
	}
	body := kept
	if header {
		body = kept[1:]
	}
	var names []string
	var out [][]float64
	for j := range cols {
		name := fmt.Sprintf("series%d", j+1)
		if header && j < len(kept[0]) && strings.TrimSpace(kept[0][j]) != "" {
			name = strings.TrimSpace(kept[0][j])
		}
		s := make([]float64, 0, len(body))
		text := false
		for _, rec := range body {
			c := ""
			if j < len(rec) {
				c = rec[j]
			}
			v, ok, _ := parseCell(c)
			if !ok {
				text = true
				break
			}
			s = append(s, v)
		}
		if text {
			continue // a label column, such as dates
		}
		for len(s) > 0 && math.IsNaN(s[len(s)-1]) {
			s = s[:len(s)-1]
		}
		names, out = append(names, name), append(out, s)
	}
	return names, out, nil
}
