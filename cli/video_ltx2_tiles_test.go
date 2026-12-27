package cli

import (
	"testing"

	"github.com/sushvibez/light/models"
)

func TestParseLTX2DecoderTiles(t *testing.T) {
	for _, c := range []struct {
		in   string
		want *models.LTX2DecodeTiling
		bad  bool
	}{
		{"", nil, false},
		{"off", nil, false},
		{"on", &models.LTX2DecodeTiling{}, false},
		{"512x640x48/448x576x32", &models.LTX2DecodeTiling{Height: 512, Width: 640, Frames: 48, StrideHeight: 448,
			StrideWidth: 576, StrideFrames: 32}, false},
		{"512x640", nil, true},
		{"512x640x48/0x1x1", nil, true},
	} {
		got, err := parseLTX2DecoderTiles(c.in)
		if (err != nil) != c.bad {
			t.Errorf("%q: error %v", c.in, err)
			continue
		}
		if (got == nil) != (c.want == nil) || got != nil && *got != *c.want {
			t.Errorf("%q: %+v, want %+v", c.in, got, c.want)
		}
	}
}
