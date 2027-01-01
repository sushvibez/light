package models

import (
	"bytes"
	"fmt"
	"testing"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/internal/testfix"
)

// Streamed blocks read with the range reader (buffered and direct, one or
// more blocks ahead, with and without host AdaLN, with an FP8 copy) give
// bit-identical velocities to blocks built over the mapped checkpoint
// (LIGHT_STREAM_READ=off), over two passes so the read-ahead wraps.
func TestMiniMaxH3StreamReadMatchesMapped(t *testing.T) {
	testfix.Need(t)
	ref := h3Ref(t)
	fp8 := h3FP8Copy(t)
	dev := device.CPU()
	l := h3TinyLayout(t, ref)
	l2 := *l
	l2.Timesteps = []float32{0.25, 0.5, 1}
	run := func(dir, mode string, o MiniMaxH3TransformerLoadOptions) [][]byte {
		t.Helper()
		t.Setenv("LIGHT_STREAM_READ", mode)
		m, err := LoadMiniMaxH3TransformerOpts(dir, dev, o)
		if err != nil {
			t.Fatal(err)
		}
		if got := m.StreamRead(); (mode == "off") != (got == "") || (mode != "off" && got != mode) {
			t.Fatalf("LIGHT_STREAM_READ=%s: StreamRead %q", mode, got)
		}
		if o.HostAdaLN {
			if err := m.PrecomputeAdaLN([][]float32{l.Timesteps, l2.Timesteps}); err != nil {
				t.Fatal(err)
			}
		}
		var out [][]byte
		for _, lay := range []*MiniMaxH3Layout{l, &l2, l} {
			v, a, err := m.Forward(ref["dit_video"], ref["dit_audio"], ref["dit_text"], lay)
			if err != nil {
				t.Fatal(err)
			}
			for _, x := range []any{h3F32(t, v), h3F32(t, a)} {
				out = append(out, fmt.Append(nil, x))
			}
		}
		return out
	}
	for _, dir := range []string{h3TinyDir + "/transformer", fp8} {
		for _, o := range []MiniMaxH3TransformerLoadOptions{
			{Stream: true, KeepFP8: true},
			{Stream: true, Resident: 1, Slots: 1, KeepFP8: true},
			{Stream: true, Resident: 1, HostAdaLN: true, KeepFP8: true},
		} {
			want := run(dir, "off", o)
			for _, mode := range []string{"buffered", "direct"} {
				for _, ahead := range []string{"0", "1", "3"} {
					t.Setenv("LIGHT_STREAM_READ_AHEAD", ahead)
					got := run(dir, mode, o)
					for i := range want {
						if !bytes.Equal(got[i], want[i]) {
							t.Fatalf("%s %s ahead %s %+v: output %d differs from the mapped blocks'", dir, mode, ahead, o, i)
						}
					}
				}
			}
		}
	}
}
