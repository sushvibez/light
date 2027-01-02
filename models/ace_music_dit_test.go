package models

import (
	"encoding/json"
	"github.com/sushvibez/light/internal/testfix"
	"os"
	"slices"
	"testing"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/npy"
	"github.com/sushvibez/light/tensor"
)

func aceNpy(t *testing.T, name string) *tensor.Tensor {
	t.Helper()
	x, err := npy.ReadFile(testfix.Path("testdata/ace-music-tiny/dit-case/")+name+".npy", device.CPU())
	if err != nil {
		t.Fatal(err)
	}
	return x
}

func aceInts(t *testing.T, name string) []int64 {
	t.Helper()
	x := aceNpy(t, name)
	v := tensor.MustSlice[int32](x)
	out := make([]int64, len(v))
	for i, a := range v {
		out[i] = int64(a)
	}
	return out
}

// TestAceMusicDiTTinyMatchesReference checks the DiT on a tiny random
// checkpoint in the release's layout against ACE Music's own classes
// (scripts/verify/ref_ace_music_dit.py): both text towers, one network
// forward, and a 3-step midpoint window that continues a 10-row reference
// with a 4-row redo blend.
func TestAceMusicDiTTinyMatchesReference(t *testing.T) {
	testfix.Need(t)
	d, err := LoadAceMusicDiT(testfix.Path("testdata/ace-music-tiny/dit"), device.CPU(), dtype.F32)
	if err != nil {
		t.Fatal(err)
	}
	var c struct {
		Frames, Redo, Steps int
		Sampler             string
		ForwardT            float64 `json:"forward_t"`
	}
	raw, err := os.ReadFile(testfix.Path("testdata/ace-music-tiny/dit-case/case.json"))
	if err != nil {
		t.Fatal(err)
	}
	if err := json.Unmarshal(raw, &c); err != nil {
		t.Fatal(err)
	}
	check := func(name string, got []float32, want *tensor.Tensor, tol float64) {
		t.Helper()
		r := aceRelMax(t, got, tensor.MustSlice[float32](want))
		if r > tol {
			t.Errorf("%s: max error %.3g of the largest value (limit %.0g)", name, r, tol)
		} else {
			t.Logf("%s: max error %.3g of the largest value", name, r)
		}
	}
	prompt, err := d.EncodePrompt(aceInts(t, "prompt_ids"))
	if err != nil {
		t.Fatal(err)
	}
	lyric, err := d.EncodeLyrics(aceInts(t, "lyric_ids"))
	if err != nil {
		t.Fatal(err)
	}
	check("prompt tower", tensor.MustSlice[float32](prompt), aceNpy(t, "prompt_h"), 1e-4)
	check("lyrics tower", tensor.MustSlice[float32](lyric), aceNpy(t, "lyric_h"), 1e-4)

	music := aceInts(t, "music")
	mask := make([]int64, c.Frames)
	for i := range mask {
		mask[i] = 1
	}
	w, err := d.PrepareWindow(d.SilenceSource(c.Frames), mask, music, prompt, lyric)
	if err != nil {
		t.Fatal(err)
	}
	v, err := d.Velocity(w, tensor.MustSlice[float32](aceNpy(t, "forward_in")), c.ForwardT)
	if err != nil {
		t.Fatal(err)
	}
	check("forward", v, aceNpy(t, "forward_out"), 1e-4)

	got, err := d.Sample(w, AceMusicSampleOptions{
		Steps: c.Steps, Sampler: c.Sampler, Redo: c.Redo,
		Noise:     tensor.MustSlice[float32](aceNpy(t, "noise")),
		Reference: tensor.MustSlice[float32](aceNpy(t, "reference")),
	})
	if err != nil {
		t.Fatal(err)
	}
	check("window", got, aceNpy(t, "result"), 1e-4)
}

// The refiner layers take the mixer's own query instead of projecting it
// again: the velocity is the same bit for bit (F32 on the CPU; F32 and
// BF16 on CUDA when present).
func TestAceMusicDiTRefinerQueryReuseExact(t *testing.T) {
	testfix.Need(t)
	type run struct {
		dev device.Device
		act dtype.DType
	}
	runs := []run{{device.CPU(), dtype.F32}}
	if device.CUDAAvailable() {
		if gpu, err := device.CUDA(0); err == nil {
			runs = append(runs, run{gpu, dtype.F32}, run{gpu, dtype.BF16})
		}
	}
	for _, r := range runs {
		t.Run(r.dev.String()+"-"+r.act.String(), func(t *testing.T) {
			d, err := LoadAceMusicDiT(testfix.Path("testdata/ace-music-tiny/dit"), r.dev, r.act)
			if err != nil {
				t.Fatal(err)
			}
			prompt, err := d.EncodePrompt(aceInts(t, "prompt_ids"))
			if err != nil {
				t.Fatal(err)
			}
			lyric, err := d.EncodeLyrics(aceInts(t, "lyric_ids"))
			if err != nil {
				t.Fatal(err)
			}
			music := aceInts(t, "music")
			mask := make([]int64, len(music))
			for i := range mask {
				mask[i] = 1
			}
			w, err := d.PrepareWindow(d.SilenceSource(len(music)), mask, music, prompt, lyric)
			if err != nil {
				t.Fatal(err)
			}
			in := tensor.MustSlice[float32](aceNpy(t, "forward_in"))
			velocity := func(reproject bool) []float32 {
				aceReprojectQuery = reproject
				defer func() { aceReprojectQuery = false }()
				v, err := d.Velocity(w, in, 0.6)
				if err != nil {
					t.Fatal(err)
				}
				return v
			}
			want, got := velocity(true), velocity(false)
			if !slices.Equal(got, want) {
				t.Fatalf("the velocity with the mixer's queries differs (max error %.3g of the largest value)", aceRelMax(t, got, want))
			}
		})
	}
}
