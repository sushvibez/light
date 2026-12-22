package diffusion

import (
	"image"
	"os"
	"path/filepath"
	"sort"
	"testing"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/models"
	"github.com/sushvibez/light/tensor"
)

// TestCatV2TONRealMatchesReference replays scripts/verify/ref_catv2ton_real.py
// (CatV2TON's own V2TONPipeline on EasyAnimateV4-XL-2-InP with
// zhengchong/CatV2TON 512-64K, F32 on CUDA, TF32 off) with Light on CUDA
// (F32, its only precision for this DiT) on the same frames, masks,
// DensePose frames and garment (PNGs the reference wrote at the run's
// size), with the reference's starting latents of every clip and its DDPM
// variance noise: the unpainted video, frame by frame and whole, the clip
// count, time per step and peak memory. Per-step latents are not exposed
// by Light's CatV2TON; a drift shows in the video.
//
// Bars (relative RMS, F32 against F32 over 10 DDPM steps and two clips
// joined by AdaCN): video 2e-2 (portTolF32Image), the first frame
// reported; LIGHT_PORT_TOL_SCALE scales the bar. LIGHT_CATV2TON_BASE /
// LIGHT_CATV2TON_PIPE override the base and fine-tuned repos.
//
//	LIGHT_CATV2TON_REF=<out>/catv2ton go test ./diffusion -run TestCatV2TONRealMatchesReference -v -timeout 90m
func TestCatV2TONRealMatchesReference(t *testing.T) {
	r := newImageReal(t, "catv2ton", "LIGHT_CATV2TON_REF", "LIGHT_CATV2TON_PIPE")
	pose := r.raw["pose"] == true
	m, err := models.LoadCatV2TON(models.CatV2TONLoadOptions{Base: os.Getenv("LIGHT_CATV2TON_BASE"), Finetuned: r.repo,
		Version: "512-64K", NoPose: !pose}, r.dev)
	if err != nil {
		t.Fatal(err)
	}
	r.Loaded()
	frames := catv2tonRealFrames(t, filepath.Join(r.dir, "frames"))
	var masks [][]bool
	for _, f := range catv2tonRealFiles(t, filepath.Join(r.dir, "masks")) {
		masks = append(masks, ootdRealMask(t, filepath.Dir(f), filepath.Base(f)))
	}
	var poses []image.Image
	if pose {
		poses = catv2tonRealFrames(t, filepath.Join(r.dir, "pose"))
	}
	inits := catv2tonRealSplit(t, r, "inits", "init_shapes")
	noises := catv2tonRealSplit(t, r, "noises", "noise_shapes")
	step := 0
	res, err := m.Generate(models.CatV2TONOptions{Frames: frames, Masks: masks, Pose: poses,
		Garment: ootdRealImage(t, r.dir, "garment.png"), Steps: r.meta.Steps, Guidance: float32(r.meta.Guidance),
		SliceFrames: r.RawInt("slice_frames", 24), PreFrames: r.RawInt("pre_frames", 8), Inits: inits, Noises: noises,
		OnStep: func(clip, i, n int) { r.Step(step, nil); step++ }})
	if err != nil {
		t.Fatal(err)
	}
	r.Generated()
	if want := r.RawInt("clips", 0); res.Clips != want {
		t.Errorf("%d clips, reference %d", res.Clips, want)
	}
	// (T, H, W, 3) -> (1, 3, T, H, W)
	v, err := hostF32(res.Unpainted)
	if err != nil {
		t.Fatal(err)
	}
	T, H, W := res.Unpainted.Dim(0), res.Unpainted.Dim(1), res.Unpainted.Dim(2)
	out := make([]float32, len(v))
	for f := range T {
		for i := range H * W {
			for ch := range 3 {
				out[(ch*T+f)*H*W+i] = v[(f*H*W+i)*3+ch]
			}
		}
	}
	r.CompareF32("video", out, []int{1, 3, T, H, W}, "video", portTol(portTolF32Image))
	first := make([]float32, 3*H*W)
	for ch := range 3 {
		copy(first[ch*H*W:(ch+1)*H*W], out[ch*T*H*W:ch*T*H*W+H*W])
	}
	r.CompareF32("first frame", first, []int{1, 3, H, W}, "image", 0)
	img, err := tensor.New(first, []int{1, 3, H, W}, device.CPU())
	if err != nil {
		t.Fatal(err)
	}
	r.Finish(img)
}

func catv2tonRealFiles(t *testing.T, dir string) []string {
	t.Helper()
	m, err := filepath.Glob(filepath.Join(dir, "*.png"))
	if err != nil || len(m) == 0 {
		t.Fatalf("no frames in %s", dir)
	}
	sort.Strings(m)
	return m
}

func catv2tonRealFrames(t *testing.T, dir string) []image.Image {
	t.Helper()
	var out []image.Image
	for _, f := range catv2tonRealFiles(t, dir) {
		out = append(out, ootdRealImage(t, filepath.Dir(f), filepath.Base(f)))
	}
	return out
}

// catv2tonRealSplit splits the flat recorded noise key into the pieces
// whose shapes ref.json lists under shapes.
func catv2tonRealSplit(t *testing.T, r *imageReal, key, shapes string) [][]float32 {
	t.Helper()
	all := trellis2RealF32(t, r, key)
	list, _ := r.raw[shapes].([]any)
	var out [][]float32
	for _, s := range list {
		n := 1
		for _, d := range s.([]any) {
			n *= int(d.(float64))
		}
		if n > len(all) {
			t.Fatalf("%s: %d values left for a piece of %d", key, len(all), n)
		}
		out, all = append(out, all[:n]), all[n:]
	}
	if len(all) != 0 {
		t.Fatalf("%s: %d values left over", key, len(all))
	}
	return out
}
