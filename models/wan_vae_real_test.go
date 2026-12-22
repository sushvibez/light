package models

import (
	"fmt"
	"math"
	"math/rand/v2"
	"os"
	"path/filepath"
	"runtime"
	"strings"
	"testing"
	"time"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/internal/cudart"
	"github.com/sushvibez/light/safetensors"
	"github.com/sushvibez/light/storage"
	"github.com/sushvibez/light/tensor"
)

// The real Wan2.1 (1.3B) and Wan2.2 (TI2V-5B) VAEs against diffusers on a
// 17-frame 256 x 256 clip (scripts/colab/wan_vae_check.py writes the
// folders and references): encoder moments and the decode of their mean,
// on CUDA when present (LIGHT_WAN_VAE_CPU=1: the CPU). Runs when
// LIGHT_WAN_VAE_REF names that folder; each VAE whose reference is missing
// is skipped.
func TestWanVAERealMatchesDiffusers(t *testing.T) {
	dir := os.Getenv("LIGHT_WAN_VAE_REF")
	if dir == "" {
		t.Skip("LIGHT_WAN_VAE_REF not set")
	}
	for _, name := range []string{"wan21", "wan22"} {
		t.Run(name, func(t *testing.T) {
			refPath := filepath.Join(dir, name+".ref.safetensors")
			if _, err := os.Stat(refPath); err != nil {
				t.Skip(err)
			}
			ref, _, err := safetensors.LoadFiles([]string{refPath}, device.CPU())
			if err != nil {
				t.Fatal(err)
			}
			dev := device.CPU()
			if g, err := device.CUDA(0); err == nil && os.Getenv("LIGHT_WAN_VAE_CPU") != "1" {
				dev = g
			}
			v, err := LoadWanVAE(filepath.Join(dir, name), dev)
			if err != nil {
				t.Fatal(err)
			}
			clip, err := ref["clip"].To(dev)
			if err != nil {
				t.Fatal(err)
			}
			t0 := time.Now()
			m, err := v.Encode(clip)
			if err != nil {
				t.Fatal(err)
			}
			t1 := time.Now()
			md := wanMaxDiff(t, m, ref["moments"])
			t.Logf("%v: encode %v -> %v in %v: max diff %.3g", dev, ref["clip"].Shape(), m.Shape(), t1.Sub(t0), md)
			if md > 5e-3 {
				t.Errorf("moments differ by %.3g", md)
			}
			mean, err := narrowContig(ref["moments"], 1, 0, v.Cfg.ZDim)
			if err != nil {
				t.Fatal(err)
			}
			if mean, err = mean.To(dev); err != nil {
				t.Fatal(err)
			}
			video, err := v.Decode(mean)
			if err != nil {
				t.Fatal(err)
			}
			if video, err = video.To(device.CPU()); err != nil {
				t.Fatal(err)
			}
			md = wanMaxDiff(t, video, ref["video"])
			mse := 0.0
			g, c := tensor.MustSlice[float32](video), tensor.MustSlice[float32](ref["clip"])
			for i := range c {
				mse += float64((g[i] - c[i]) * (g[i] - c[i]))
			}
			mse /= float64(len(c))
			t.Logf("decode -> %v in %v: max diff %.3g, reconstruction PSNR %.2f dB", video.Shape(),
				time.Since(t1), md, 10*math.Log10(4/mse))
			if md > 5e-3 {
				t.Errorf("video differs by %.3g", md)
			}

			// The same decode with BF16 convolutions (WanVAE.SetConv16).
			v.SetConv16(dtype.BF16)
			defer v.SetConv16(dtype.F32)
			t2 := time.Now()
			v16, err := v.Decode(mean)
			if err != nil {
				t.Fatal(err)
			}
			if v16, err = v16.To(device.CPU()); err != nil {
				t.Fatal(err)
			}
			var mean16 float64
			g16, want := tensor.MustSlice[float32](v16), tensor.MustSlice[float32](ref["video"])
			for i := range want {
				mean16 += math.Abs(float64(g16[i] - want[i]))
			}
			mean16 /= float64(len(want))
			md16 := wanMaxDiff(t, v16, ref["video"])
			t.Logf("decode with BF16 convolutions in %v: mean |diff| %.3g, max %.3g", time.Since(t2), mean16, md16)
			if mean16 > 0.01 {
				t.Errorf("BF16-convolution video differs: mean %.3g", mean16)
			}
		})
	}
}

// TestWanVAEDecodeBench times a decode of seeded random latents through the
// real Wan VAEs on CUDA (LIGHT_WAN_VAE_BENCH names a folder holding wan21/
// and / or wan22/ VAE folders: config.json + weights) at
// LIGHT_WAN_VAE_BENCH_SIZE frames x height x width (default 17x480x832),
// with F32 and BF16 convolutions, twice each, and logs the caching
// allocator's slow paths (storage.CUDAPoolStats), driver mallocs / frees
// and Go collections per decode and per chunk.
func TestWanVAEDecodeBench(t *testing.T) {
	dir := os.Getenv("LIGHT_WAN_VAE_BENCH")
	if dir == "" {
		t.Skip("LIGHT_WAN_VAE_BENCH not set")
	}
	dev, err := device.CUDA(0)
	if err != nil {
		t.Skip("no CUDA device")
	}
	F, H, W := 17, 480, 832
	if s := os.Getenv("LIGHT_WAN_VAE_BENCH_SIZE"); s != "" {
		if _, err := fmt.Sscanf(s, "%dx%dx%d", &F, &H, &W); err != nil {
			t.Fatal(err)
		}
	}
	// Allocator knobs for experiments: the cache cap in GB, the fresh
	// cudaMalloc budget between forced collections in MB (0: none).
	if s := os.Getenv("LIGHT_WAN_VAE_BENCH_CAP_GB"); s != "" {
		var gb float64
		fmt.Sscan(s, &gb)
		old := storage.PoolCapBytes
		storage.PoolCapBytes = int(gb * (1 << 30))
		defer func() { storage.PoolCapBytes = old }()
	}
	if s := os.Getenv("LIGHT_WAN_VAE_BENCH_FRESH_MB"); s != "" {
		var mb int64
		fmt.Sscan(s, &mb)
		old := storage.FreshBytesPerGC
		storage.FreshBytesPerGC = mb << 20
		defer func() { storage.FreshBytesPerGC = old }()
	}
	gcs := func() uint32 {
		var ms runtime.MemStats
		runtime.ReadMemStats(&ms)
		return ms.NumGC
	}
	prof := os.Getenv("LIGHT_PROFILE_GPU") != ""
	for _, name := range []string{"wan21", "wan22"} {
		t.Run(name, func(t *testing.T) {
			v, err := LoadWanVAE(filepath.Join(dir, name), dev)
			if err != nil {
				t.Skip(err)
			}
			s := v.SpatialScale()
			T := (F-1)/v.TemporalScale() + 1
			rng := rand.New(rand.NewPCG(1, 2))
			n := v.Cfg.ZDim * T * (H / s) * (W / s)
			vals := make([]float32, n)
			for i := range vals {
				vals[i] = float32(rng.NormFloat64())
			}
			z, err := tensor.New(vals, []int{1, v.Cfg.ZDim, T, H / s, W / s}, dev)
			if err != nil {
				t.Fatal(err)
			}
			if z, err = v.DenormalizeLatents(z); err != nil {
				t.Fatal(err)
			}
			defer v.SetConv16(dtype.F32)
			for _, dt := range []dtype.DType{dtype.F32, dtype.BF16} {
				v.SetConv16(dt)
				for rep := range 2 {
					_ = cudart.DeviceSynchronize()
					p0, c0, g0 := storage.CUDAPoolStats(), cudart.ReadCounters(), gcs()
					t0 := time.Now()
					var chunks []string
					var traceAt time.Time
					pc, cc, gc, tc := p0, c0, g0, t0
					if err := v.DecodeStream(z, 1, func(o *tensor.Tensor) error {
						if err := cudart.DeviceSynchronize(); err != nil {
							return err
						}
						p, c, g, now := storage.CUDAPoolStats(), cudart.ReadCounters(), gcs(), time.Now()
						chunks = append(chunks, fmt.Sprintf("%.0f ms (malloc %d free %d evict %d gc %d/%d)",
							now.Sub(tc).Seconds()*1e3, c.Mallocs-cc.Mallocs, c.Frees-cc.Frees, p.Evictions-pc.Evictions,
							p.ForcedGCs-pc.ForcedGCs, g-gc))
						pc, cc, gc, tc = p, c, g, now
						// LIGHT_PROFILE_GPU: the kernels of the third chunk of the second run.
						if prof && rep == 1 && len(chunks) == 3 {
							tr, err := cudart.StopGPUTrace()
							if err != nil {
								return err
							}
							var sum float64
							for _, k := range tr {
								sum += k.Micros
							}
							t.Logf("gpu trace, chunk 3: %.0f ms of kernels in %.0f ms:\n%s", sum/1e3, now.Sub(traceAt).Seconds()*1e3, cudart.GPUTraceTop(tr, 25))
						}
						if prof && rep == 1 && len(chunks) == 2 {
							_ = cudart.DeviceSynchronize()
							traceAt, tc = time.Now(), time.Now()
							cudart.StartGPUTrace()
						}
						return nil
					}); err != nil {
						t.Fatal(err)
					}
					el := time.Since(t0)
					p, c := storage.CUDAPoolStats(), cudart.ReadCounters()
					free, total, _ := cudart.MemInfo()
					t.Logf("%s %v convolutions, run %d: %dx%dx%d decode %.2f s | mallocs %d (%.0f ms) frees %d | evictions %d (%.0f ms) bestfit %d | forced GCs %d (%.0f ms), GCs %d | device free %.1f / %.1f GB",
						name, dt, rep, F, H, W, el.Seconds(), p.Mallocs-p0.Mallocs, (p.MallocTime-p0.MallocTime).Seconds()*1e3,
						c.Frees-c0.Frees, p.Evictions-p0.Evictions, (p.EvictTime-p0.EvictTime).Seconds()*1e3, p.BestFits-p0.BestFits,
						p.ForcedGCs-p0.ForcedGCs, (p.GCTime-p0.GCTime).Seconds()*1e3, gcs()-g0, float64(free)/1e9, float64(total)/1e9)
					t.Logf("  chunks: %s", strings.Join(chunks, ", "))
				}
			}
		})
	}
}
