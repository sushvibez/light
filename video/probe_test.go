package video

import "testing"

func TestParseRate(t *testing.T) {
	for in, want := range map[string]float64{"8/1": 8, "30000/1001": 30000.0 / 1001, "25": 25, "0/0": 0, "": 0, "N/A": 0} {
		if got := parseRate(in); got != want {
			t.Errorf("parseRate(%q) = %g, want %g", in, got, want)
		}
	}
}
