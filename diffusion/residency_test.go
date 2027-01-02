package diffusion

import (
	"bytes"
	"github.com/sushvibez/light/internal/testfix"
	"testing"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/hub"
	"github.com/sushvibez/light/safetensors"
	"github.com/sushvibez/light/tensor"
)

// residencyCase drives one two-model pipeline for TestResidencyModesMatch.
type residencyCase struct {
	name string
	load func(seq, hostCache bool) (residencyPipeline, error)
}

type residencyPipeline interface {
	SetResidency(Residency) error
	Residency() Residency
	HostCache() (int64, bool)
	gen(seed uint64) (*tensor.Tensor, error)
}

type flux1Res struct{ *Flux }

func (p flux1Res) gen(seed uint64) (*tensor.Tensor, error) {
	r, err := p.Generate(FluxOptions{Prompt: "a red cube on a blue table", Width: 32, Height: 32, Steps: 2, MaxSeqLen: 16, Seed: seed})
	if err != nil {
		return nil, err
	}
	return r.Image, nil
}

type flux2Res struct{ *Flux2 }

func (p flux2Res) gen(seed uint64) (*tensor.Tensor, error) {
	r, err := p.Generate(Flux2Options{Prompt: "a red cube on a blue table", Width: 64, Height: 64, Steps: 2, Guidance: 3,
		MaxSeqLen: 40, Layers: []int{1, 2, 3}, Seed: seed})
	if err != nil {
		return nil, err
	}
	return r.Image, nil
}

type zimageRes struct{ *ZImage }

func (p zimageRes) gen(seed uint64) (*tensor.Tensor, error) {
	r, err := p.Generate(ZImageOptions{Prompt: "a red cube on a blue table", Width: 64, Height: 64, Steps: 2, Guidance: 2, MaxSeqLen: 64, Seed: seed})
	if err != nil {
		return nil, err
	}
	return r.Image, nil
}

func imageBytes(t *testing.T, x *tensor.Tensor) []byte {
	t.Helper()
	x, err := x.To(device.CPU())
	if err != nil {
		t.Fatal(err)
	}
	if x, err = x.Contiguous(); err != nil {
		t.Fatal(err)
	}
	return append([]byte(nil), x.Storage().CPUBytes()[:x.DType().ByteSize(x.NumElements())]...)
}

// The host-cached swap mode (a HostCache load, or SetResidency on a loaded
// pipeline) and every switch between the modes make bit-identical images
// to the resident pipeline on the tiny FLUX.1, FLUX.2 and Z-Image
// pipelines (CPU: the host cache is ordinary memory, read through the
// same safetensors host-copy path the pinned CUDA cache uses).
func TestResidencyModesMatch(t *testing.T) {
	testfix.Need(t)
	cpu := device.CPU()
	tj, tjErr := hub.Download("black-forest-labs/FLUX.2-klein-4B", "main", "tokenizer/tokenizer.json")
	cases := []residencyCase{
		{"flux1", func(seq, hc bool) (residencyPipeline, error) {
			p, err := LoadFluxOpts(testfix.Path("testdata/flux-tiny-pipe"), cpu, FluxLoadOptions{Sequential: seq, HostCache: hc})
			return flux1Res{p}, err
		}},
		{"flux2", func(seq, hc bool) (residencyPipeline, error) {
			p, err := LoadFlux2(testfix.Path("testdata/flux2-tiny-pipe"), cpu, Flux2LoadOptions{TokenizerJSON: tj, Sequential: seq, HostCache: hc})
			return flux2Res{p}, err
		}},
		{"zimage", func(seq, hc bool) (residencyPipeline, error) {
			p, err := LoadZImage(testfix.Path("testdata/zimage-tiny-pipe"), cpu, ZImageLoadOptions{TokenizerJSON: tj, Sequential: seq, HostCache: hc})
			return zimageRes{p}, err
		}},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			if c.name != "flux1" && tjErr != nil {
				t.Skip(tjErr)
			}
			gen := func(p residencyPipeline, seed uint64) []byte {
				t.Helper()
				x, err := p.gen(seed)
				if err != nil {
					t.Fatal(err)
				}
				return imageBytes(t, x)
			}
			res, err := c.load(false, false)
			if err != nil {
				t.Fatal(err)
			}
			want := gen(res, 3)
			want2 := gen(res, 4)

			hits := safetensors.HostCopyLoads()
			hc, err := c.load(false, true)
			if err != nil {
				t.Fatal(err)
			}
			if hc.Residency() != HostCached {
				t.Fatalf("HostCache load: residency %v", hc.Residency())
			}
			if b, _ := hc.HostCache(); b == 0 {
				t.Fatal("HostCache load: no host cache")
			}
			for i, seed := range []uint64{3, 4, 3} {
				w := want
				if seed == 4 {
					w = want2
				}
				if got := gen(hc, seed); !bytes.Equal(got, w) {
					t.Errorf("host-cached image %d (seed %d) differs from the resident one", i, seed)
				}
			}
			// 3 images x 2 models; FLUX.2 and Z-Image load their encoder once (the
			// unchanged prompt's conditioning is reused).
			wantLoads := int64(6)
			if c.name == "flux2" || c.name == "zimage" {
				wantLoads = 4
			}
			if n := safetensors.HostCopyLoads() - hits; n < wantLoads {
				t.Errorf("host-cached loads read %d files from the host copies, want >= %d", n, wantLoads)
			}
			if err := hc.SetResidency(SequentialLoad); err != nil {
				t.Fatal(err)
			}
			if b, _ := hc.HostCache(); b != 0 {
				t.Error("SequentialLoad kept the host cache")
			}

			// Switching a resident pipeline (the session's fallback).
			for _, r := range []Residency{HostCached, SequentialLoad, Resident, HostCached} {
				if err := res.SetResidency(r); err != nil {
					t.Fatal(err)
				}
				if res.Residency() != r {
					t.Fatalf("residency %v after SetResidency(%v)", res.Residency(), r)
				}
				if got := gen(res, 3); !bytes.Equal(got, want) {
					t.Errorf("%v image differs from the resident one", r)
				}
			}
			if err := res.SetResidency(Resident); err != nil {
				t.Fatal(err)
			}
		})
	}
}

// tiledDecode with a decoder that maps each latent to its own pixels
// reassembles the whole decode exactly (the tiles' overlaps blend equal
// values), whatever the size; the tiled path is what LIGHT_VAE_TILED=1
// selects.
func TestTiledDecodeAssembly(t *testing.T) {
	const scale = 8
	decode := func(z *tensor.Tensor) (*tensor.Tensor, error) {
		zc, err := z.Contiguous()
		if err != nil {
			return nil, err
		}
		v, err := tensor.ToSlice[float32](zc)
		if err != nil {
			return nil, err
		}
		C, H, W := z.Dim(1), z.Dim(2), z.Dim(3)
		out := make([]float32, 3*H*scale*W*scale)
		for c := range 3 {
			for y := range H * scale {
				for x := range W * scale {
					out[(c*H*scale+y)*W*scale+x] = v[((c%C)*H+y/scale)*W+x/scale] + float32(c)
				}
			}
		}
		return tensor.New(out, []int{1, 3, H * scale, W * scale}, device.CPU())
	}
	for _, hw := range [][2]int{{128, 128}, {100, 150}, {64, 64}, {65, 49}} {
		H, W := hw[0], hw[1]
		lat := make([]float32, 4*H*W)
		for i := range lat {
			lat[i] = float32(i%977) * 0.01
		}
		z, err := tensor.New(lat, []int{1, 4, H, W}, device.CPU())
		if err != nil {
			t.Fatal(err)
		}
		whole, err := decode(z)
		if err != nil {
			t.Fatal(err)
		}
		t.Setenv("LIGHT_VAE_TILED", "1")
		tiled, err := decodeVAE(decode, z, scale, nil)
		if err != nil {
			t.Fatal(err)
		}
		if !tiled.Shape().Equal(whole.Shape()) {
			t.Fatalf("%dx%d: tiled %v, whole %v", H, W, tiled.Shape(), whole.Shape())
		}
		a, b := tensor.MustSlice[float32](whole), tensor.MustSlice[float32](tiled)
		for i := range a {
			if d := a[i] - b[i]; d > 1e-5 || d < -1e-5 {
				t.Fatalf("%dx%d: element %d: tiled %v, whole %v", H, W, i, b[i], a[i])
			}
		}
	}
}

// freeForDecode frees the resident models before a decode only when the
// untiled CUDA decode would not fit the free memory and freeing them makes
// room; never off CUDA or with LIGHT_VAE_TILED set.
func TestFreeForDecode(t *testing.T) {
	lat := make([]float32, 4*16*16)
	cpuZ, err := tensor.New(lat, []int{1, 4, 16, 16}, device.CPU())
	if err != nil {
		t.Fatal(err)
	}
	calls := 0
	offload := func() bool { calls++; return true }
	if freeForDecode(cpuZ, 8, offload) || calls != 0 {
		t.Fatalf("CPU latents: freed (%d calls)", calls)
	}
	if !device.CUDAAvailable() {
		t.Skip("the rest needs CUDA")
	}
	g, err := device.CUDA(0)
	if err != nil {
		t.Skip(err)
	}
	z, err := cpuZ.To(g)
	if err != nil {
		t.Fatal(err)
	}
	defer func(f func() int64) { deviceFree = f }(deviceFree)
	free := int64(0)
	deviceFree = func() int64 { return free }
	need := vaeDecodeNeed(16*8, 16*8)
	for _, c := range []struct {
		name    string
		free    int64 // before the offload
		after   int64 // after it
		freed   bool  // what offload returns
		tiled   string
		want    bool
		offload int // calls
	}{
		{"fits", need, need, true, "", false, 0},
		{"short, freeing helps", need - 1, need, true, "", true, 1},
		{"short, nothing to free", need - 1, need - 1, false, "", false, 1},
		{"LIGHT_VAE_TILED=1", 0, need, true, "1", false, 0},
		{"LIGHT_VAE_TILED=0", 0, need, true, "0", false, 0},
	} {
		t.Setenv("LIGHT_VAE_TILED", c.tiled)
		free, calls = c.free, 0
		off := func() bool { calls++; free = c.after; return c.freed }
		if got := freeForDecode(z, 8, off); got != c.want || calls != c.offload {
			t.Errorf("%s: freed %v with %d offload calls, want %v and %d", c.name, got, calls, c.want, c.offload)
		}
		if got := freeForDecode(z, 0, off); got {
			t.Errorf("%s: scale 0 (no tiles): freed", c.name)
		}
	}
}
