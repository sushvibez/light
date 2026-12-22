package cli

import (
	"bytes"
	"math"
	"strings"
	"testing"

	"github.com/sushvibez/light/models"
)

func TestParseSeries(t *testing.T) {
	nan := math.NaN()
	for _, c := range []struct {
		name, in string
		rows     bool
		names    []string
		want     [][]float64
	}{
		{"json one", "[1, 2, null, 4]", false, []string{"series"}, [][]float64{{1, 2, nan, 4}}},
		{"json many", "[[1, 2], [3]]", false, []string{"series1", "series2"}, [][]float64{{1, 2}, {3}}},
		{"json named", `{"b": [1, 2], "a": [3]}`, false, []string{"b", "a"}, [][]float64{{1, 2}, {3}}},
		{"csv header dates", "date,sales,visits\n2026-01-01,1,10\n2026-01-02,,11\n2026-01-03,3,\n", false,
			[]string{"sales", "visits"}, [][]float64{{1, nan, 3}, {10, 11}}},
		{"csv bare column", "1\n2\n3\n", false, []string{"series1"}, [][]float64{{1, 2, 3}}},
		{"csv rows", "a,1,2,3\nb,4,NA,6\n", true, []string{"a", "b"}, [][]float64{{1, 2, 3}, {4, nan, 6}}},
	} {
		t.Run(c.name, func(t *testing.T) {
			names, series, err := ParseSeries([]byte(c.in), c.rows)
			if err != nil {
				t.Fatal(err)
			}
			if strings.Join(names, ",") != strings.Join(c.names, ",") || len(series) != len(c.want) {
				t.Fatalf("names %v, %d series; want %v, %d", names, len(series), c.names, len(c.want))
			}
			for i := range series {
				if len(series[i]) != len(c.want[i]) {
					t.Fatalf("series %d: %v, want %v", i, series[i], c.want[i])
				}
				for j, v := range series[i] {
					w := c.want[i][j]
					if v != w && !(math.IsNaN(v) && math.IsNaN(w)) {
						t.Fatalf("series %d: %v, want %v", i, series[i], c.want[i])
					}
				}
			}
		})
	}
}

func TestWriteForecast(t *testing.T) {
	fc := []models.TimesFMForecast{{Point: []float32{1.5, 2}, Quantiles: [][]float32{{1, 2}, {1.5, 2.5}}}}
	var b bytes.Buffer
	if err := writeForecast(&b, []string{"s"}, fc, []float64{0.1, 0.9}, true, false); err != nil {
		t.Fatal(err)
	}
	if want := "step,s,s_q0.1,s_q0.9\n1,1.5,1,2\n2,2,1.5,2.5\n"; b.String() != want {
		t.Fatalf("csv:\n%s\nwant\n%s", b.String(), want)
	}
	b.Reset()
	if err := writeForecast(&b, []string{"s"}, fc, []float64{0.1, 0.9}, true, true); err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(b.String(), `"0.9": [`) || !strings.Contains(b.String(), `"name": "s"`) {
		t.Fatalf("json: %s", b.String())
	}
}
