package diffusion

import (
	"image/png"
	"os"
	"strings"
	"testing"
)

// An action script parses, plays in the toy world (one frame to start,
// one per action frame) and moves the view; bad lines are refused.
func TestToyWorldActions(t *testing.T) {
	acts, err := ParseWorldActions(strings.NewReader("# walk in\nw 3\nw+right 2 # turn\n\nidle 1\n"))
	if err != nil {
		t.Fatal(err)
	}
	if len(acts) != 3 || acts[1].Frames != 2 || strings.Join(acts[1].Keys, "+") != "w+right" {
		t.Fatalf("parsed %+v", acts)
	}
	frames, keys := RenderActions(acts, 96, 54, 24, 0)
	if len(frames) != 7 || len(keys) != 7 || keys[4][1] != "right" {
		t.Fatalf("%d frames, keys %v", len(frames), keys)
	}
	if p := os.Getenv("LIGHT_WORLD_PNG"); p != "" {
		big, _ := RenderActions(acts, 864, 480, 24, 0)
		f, err := os.Create(p)
		if err != nil {
			t.Fatal(err)
		}
		png.Encode(f, big[len(big)-1])
		f.Close()
	}
	diff := 0
	for y := range 54 {
		for x := range 96 {
			r0, g0, b0, _ := frames[0].At(x, y).RGBA()
			r1, g1, b1, _ := frames[6].At(x, y).RGBA()
			if r0 != r1 || g0 != g1 || b0 != b1 {
				diff++
			}
		}
	}
	if diff < 96*54/10 {
		t.Errorf("only %d pixels changed after walking and turning", diff)
	}
	for _, bad := range []string{"w\n", "jump 3\n", "w 0\n", "w x\n"} {
		if _, err := ParseWorldActions(strings.NewReader(bad)); err == nil {
			t.Errorf("%q parsed", bad)
		}
	}
}
