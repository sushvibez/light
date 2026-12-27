package diffusion

import (
	"encoding/json"
	"math"
	"os"
	"path/filepath"
	"strconv"
	"testing"
	"time"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/internal/cudart"
	"github.com/sushvibez/light/models"
	"github.com/sushvibez/light/safetensors"
	"github.com/sushvibez/light/storage"
	"github.com/sushvibez/light/tensor"
)

// TestLTX25TiledDecodeRealMatchesDiffusers replays
// scripts/verify/ref_ltx25_tiled_real.py: LTX-2.5's diffusion decoder
// (Lightricks/LTX-2.5-Diffusers) with diffusers' default tiling, in F32 on
// both sides, on the video VAE's latents of a drawn clip (97 frames at
// 1280 x 768 by default: two temporal tiles by two columns), each tile
// from the noise diffusers drew for it. Reports the time and the device
// memory against diffusers' (and Light's untiled decode of the same
// latents when LIGHT_LTX25_UNTILED=1).
//
//	LIGHT_LTX25_TILED_REF=<out> LIGHT_LTX25_PIPE=<snapshot> \
//	  go test ./diffusion -run TestLTX25TiledDecodeRealMatchesDiffusers -v -timeout 60m
func TestLTX25TiledDecodeRealMatchesDiffusers(t *testing.T) {
	dir, pipe := os.Getenv("LIGHT_LTX25_TILED_REF"), os.Getenv("LIGHT_LTX25_PIPE")
	if dir == "" || pipe == "" {
		t.Skip("set LIGHT_LTX25_TILED_REF and LIGHT_LTX25_PIPE (scripts/verify/ref_ltx25_tiled_real.py)")
	}
	var meta struct {
		Tiles       int     `json:"tiles"`
		Seconds     float64 `json:"decode_s"`
		PeakGiB     float64 `json:"peak_gib"`
		UntiledS    float64 `json:"untiled_s"`
		UntiledPeak float64 `json:"untiled_peak_gib"`
		SeamDiff    float64 `json:"tiled_vs_untiled_max"`
	}
	raw, err := os.ReadFile(filepath.Join(dir, "meta.json"))
	if err != nil {
		t.Fatal(err)
	}
	if err := json.Unmarshal(raw, &meta); err != nil {
		t.Fatal(err)
	}
	ref, _, err := safetensors.LoadFiles([]string{filepath.Join(dir, "ref.safetensors")}, device.CPU())
	if err != nil {
		t.Fatal(err)
	}
	dev, err := device.CUDA(0)
	if err != nil {
		t.Fatal(err)
	}
	d, err := models.LoadLTX2DiffusionDecoder(filepath.Join(pipe, "diffusion_decoder"), dev)
	if err != nil {
		t.Fatal(err)
	}
	var peak uintptr
	stop := make(chan struct{})
	done := make(chan struct{})
	go func() {
		defer close(done)
		tick := time.NewTicker(50 * time.Millisecond)
		defer tick.Stop()
		for {
			if free, total, err := cudart.MemInfo(); err == nil {
				used := total - free
				peak = max(peak, used-min(used, uintptr(storage.CUDAPoolCachedBytes())))
			}
			select {
			case <-stop:
				return
			case <-tick.C:
			}
		}
	}()
	measure := func(f func() (*tensor.Tensor, error)) (*tensor.Tensor, float64, float64) {
		t.Helper()
		peak = 0
		t0 := time.Now()
		out, err := f()
		if err != nil {
			t.Fatal(err)
		}
		if out, err = out.To(device.CPU()); err != nil {
			t.Fatal(err)
		}
		return out, time.Since(t0).Seconds(), gib(peak)
	}
	z := ref["z"]
	tiles := 0
	got, secs, pk := measure(func() (*tensor.Tensor, error) {
		return d.DecodeTiled(z, models.LTX2DecodeTiling{}, 1, 0, nil, func(i int, shape []int) (*tensor.Tensor, error) {
			tiles++
			n := ref["noise"+strconv.Itoa(i)]
			if n == nil {
				t.Fatalf("no noise for tile %d", i)
			}
			return n.Reshape(shape...)
		})
	})
	if tiles != meta.Tiles {
		t.Errorf("%d tiles, diffusers %d", tiles, meta.Tiles)
	}
	want := refF32(t, ref["video"])
	if !got.Shape().Equal(ref["video"].Shape()) {
		t.Fatalf("video %v, want %v", got.Shape(), ref["video"].Shape())
	}
	g := tensor.MustSlice[float32](got)
	var se, sr, md float64
	for i, w := range want {
		e := float64(g[i] - w)
		se, sr, md = se+e*e, sr+float64(w)*float64(w), max(md, math.Abs(e))
	}
	rel := math.Sqrt(se / sr)
	t.Logf("tiled decode, %d tiles, video %v: relative RMS %.3g %%, max abs diff %.3g (diffusers' tiled vs untiled: max %.3g)",
		tiles, got.Shape(), 100*rel, md, meta.SeamDiff)
	t.Logf("speed: Light %.1f s, peak %.1f GB live on the device; diffusers %.1f s, %.1f GB allocated", secs, pk,
		meta.Seconds, meta.PeakGiB)
	if rel > 0.01 {
		t.Errorf("tiled decode %.3g %% from diffusers' (bar 1 %%)", 100*rel)
	}
	if os.Getenv("LIGHT_LTX25_UNTILED") == "1" {
		_, us, upk := measure(func() (*tensor.Tensor, error) { return d.Decode(z, nil, 1, 1) })
		t.Logf("untiled: Light %.1f s, peak %.1f GB; diffusers %.1f s, %.1f GB", us, upk, meta.UntiledS, meta.UntiledPeak)
	}
	close(stop)
	<-done
}
