package diffusion

import (
	"os"
	"testing"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/internal/testfix"
	"github.com/sushvibez/light/models"
	"github.com/sushvibez/light/safetensors"
	"github.com/sushvibez/light/tensor"
)

// ltx25HashNoise is ref_ltx25_decoder_tiled.py's stand-in for the
// decoder's k-th randn_tensor draw: an integer hash of the flat index,
// exact in both languages, spread over [-1.7, 1.7).
func ltx25HashNoise(k int, shape []int, dev device.Device) (*tensor.Tensor, error) {
	n := 1
	for _, d := range shape {
		n *= d
	}
	v := make([]float32, n)
	for j := range v {
		u := (uint64(j+1)*2654435761 + uint64(k+1)*97531) & 0xffffffff
		v[j] = float32(float64(u)/4294967296*3.4 - 1.7)
	}
	return tensor.New(v, shape, dev)
}

// The tiny diffusion decoder's tiled decode (scripts/verify/
// ref_ltx25_decoder_tiled.py) against diffusers' tiled_decode: 3 x 2
// tiles in space (the last column a merged remnant) and 2 in time
// (the origin tile dropping the duplicate leading frame, the trailing one
// carrying the ghost frames), blended over the overlaps; one x0 step with
// a noise draw per tile and three reverse-Euler steps from one canvas; on
// the CPU and WebGPU. Decode with Tiling set but latents within one tile
// stays the untiled decode.
func TestLTX25DiffusionDecoderTiledMatchesDiffusers(t *testing.T) {
	testfix.Need(t)
	const fix = "testdata/ltx25-decoder-tiled.safetensors"
	if _, err := os.Stat(fix); err != nil {
		t.Skip(fix + ": run scripts/verify/ref_ltx25_decoder_tiled.py")
	}
	ref, _, err := safetensors.LoadFiles([]string{fix}, device.CPU())
	if err != nil {
		t.Fatal(err)
	}
	tiling := models.LTX2DecodeTiling{Height: 24, Width: 28, Frames: 6, StrideHeight: 16, StrideWidth: 20, StrideFrames: 4}
	for _, dev := range ltx2Devices(t) {
		t.Run(dev.String(), func(t *testing.T) {
			d, err := models.LoadLTX2DiffusionDecoder(testfix.Path("testdata/ltx25-tiny-pipe/diffusion_decoder"), dev)
			if err != nil {
				t.Fatal(err)
			}
			z := ref["z"]
			tiles := 0
			one, err := d.DecodeTiled(z, tiling, 1, 0, nil, func(i int, shape []int) (*tensor.Tensor, error) {
				tiles++
				return ltx25HashNoise(i, shape, dev)
			})
			if err != nil {
				t.Fatal(err)
			}
			if tiles != 12 {
				t.Errorf("%d tiles, want 12", tiles)
			}
			ps := ref["tiled1"].Shape()
			canvas, err := ltx25HashNoise(0, []int{1, ps.Dim(1), ps.Dim(2), ps.Dim(3), ps.Dim(4)}, dev)
			if err != nil {
				t.Fatal(err)
			}
			d.Tiling = &tiling
			three, err := d.Decode(z, canvas, 3, 0)
			if err != nil {
				t.Fatal(err)
			}
			for _, c := range []struct {
				name string
				got  *tensor.Tensor
			}{{"tiled1", one}, {"tiled3", three}} {
				if !c.got.Shape().Equal(ref[c.name].Shape()) {
					t.Fatalf("%s: %v, want %v", c.name, c.got.Shape(), ref[c.name].Shape())
				}
				if md := ltx2MaxDiff(t, c.got, refF32(t, ref[c.name])); md > 1e-4 {
					t.Errorf("%s differs by %.3g", c.name, md)
				} else {
					t.Logf("%s: max diff %.3g", c.name, md)
				}
			}
			// Within one tile (the default 768 px): the untiled decode, bit for bit.
			d.Tiling = &models.LTX2DecodeTiling{}
			a, err := d.Decode(z, canvas, 1, 0)
			if err != nil {
				t.Fatal(err)
			}
			d.Tiling = nil
			b, err := d.Decode(z, canvas, 1, 0)
			if err != nil {
				t.Fatal(err)
			}
			if b, err = b.To(device.CPU()); err != nil {
				t.Fatal(err)
			}
			if md := ltx2MaxDiff(t, a, refF32(t, b)); md != 0 {
				t.Errorf("Decode with Tiling within one tile differs from the untiled decode by %.3g", md)
			}
		})
	}
}

// DecodeTiled with one tile covering everything is the untiled decode
// (the same noise), for one and three steps.
func TestLTX25DiffusionDecoderOneTileIsUntiled(t *testing.T) {
	testfix.Need(t)
	ref := loadLTX25DecoderRef(t)
	d, err := models.LoadLTX2DiffusionDecoder(testfix.Path("testdata/ltx25-tiny-pipe/diffusion_decoder"), device.CPU())
	if err != nil {
		t.Fatal(err)
	}
	for _, steps := range []int{1, 3} {
		want, err := d.Decode(ref["z"], ref["noise"], steps, 0)
		if err != nil {
			t.Fatal(err)
		}
		got, err := d.DecodeTiled(ref["z"], models.LTX2DecodeTiling{}, steps, 0, ref["noise"], nil)
		if err != nil {
			t.Fatal(err)
		}
		if !got.Shape().Equal(want.Shape()) {
			t.Fatalf("%d steps: %v, want %v", steps, got.Shape(), want.Shape())
		}
		if md := ltx2MaxDiff(t, got, refF32(t, want)); md != 0 {
			t.Errorf("%d steps: one tile differs from the untiled decode by %.3g", steps, md)
		}
	}
}
