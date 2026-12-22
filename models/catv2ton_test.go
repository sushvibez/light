package models

import (
	"encoding/json"
	"github.com/sushvibez/light/internal/testfix"
	"image"
	"math"
	"testing"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/safetensors"
	"github.com/sushvibez/light/tensor"
)

// TestCatV2TONTinyMatchesReference runs a tiny CatV2TON (EasyAnimate V4's
// HunyuanDiT, MagViT VAE and DDPM with CatV2TON's attention and PoseNet,
// random weights in the checkpoints' layouts) on a 20-frame 32 x 48 video
// against scripts/verify/ref_catv2ton.py (CatV2TON's V2TONPipeline):
// 3 steps per clip, 8-frame clips overlapping by 4 with AdaCN, the pose and
// guidance 3 (4 clips), and back-to-back clips without either at guidance
// 1 (3 clips); the VAE tiles its decoding and smooths the result. Checked:
// the masked video's latents, clip 0's first guided prediction, the joined
// latents, the video and its repaint.
func TestCatV2TONTinyMatchesReference(t *testing.T) {
	testfix.Need(t)
	var dir = testfix.Path("../diffusion/testdata/catv2ton-tiny/")
	ref, meta, err := safetensors.LoadFiles([]string{dir + "ref.safetensors"}, device.CPU())
	if err != nil {
		t.Fatal(err)
	}
	u8 := func(n string) []uint8 { return tensor.MustSlice[uint8](ref[n]) }
	f32 := func(n string) []float32 { return tensor.MustSlice[float32](ref[n]) }
	F, H, W := ref["video"].Dim(0), ref["video"].Dim(1), ref["video"].Dim(2)
	rgba := func(v []uint8) image.Image {
		im := image.NewRGBA(image.Rect(0, 0, W, H))
		for i := range W * H {
			copy(im.Pix[4*i:4*i+3], v[3*i:3*i+3])
			im.Pix[4*i+3] = 255
		}
		return im
	}
	video, mask, pose := u8("video"), u8("mask"), u8("pose")
	frames, poses, masks := make([]image.Image, F), make([]image.Image, F), make([][]bool, F)
	for f := range F {
		frames[f] = rgba(video[f*H*W*3 : (f+1)*H*W*3])
		poses[f] = rgba(pose[f*H*W*3 : (f+1)*H*W*3])
		masks[f] = make([]bool, H*W)
		for i := range H * W {
			masks[f][i] = mask[f*H*W+i] >= 128
		}
	}
	garment := rgba(u8("garment"))
	cmp := func(t *testing.T, name string, got, want []float32, tol float64) {
		t.Helper()
		if len(got) != len(want) {
			t.Fatalf("%s: %d values, want %d", name, len(got), len(want))
		}
		var worst, scale float64
		for i := range want {
			worst = math.Max(worst, math.Abs(float64(got[i]-want[i])))
			scale = math.Max(scale, math.Abs(float64(want[i])))
		}
		t.Logf("%s: max |diff| %.2g of values up to %.3g", name, worst, scale)
		if worst > tol*math.Max(scale, 1) {
			t.Errorf("%s: max |diff| %g", name, worst)
		}
	}
	for _, dev := range testDevices() {
		t.Run(dev.String(), func(t *testing.T) {
			m, err := LoadCatV2TON(CatV2TONLoadOptions{Base: dir + "base", Finetuned: dir + "finetuned"}, dev)
			if err != nil {
				t.Fatal(err)
			}
			for _, name := range []string{"adacn", "plain"} {
				t.Run(name, func(t *testing.T) {
					var r struct {
						Guidance     float32
						AdaCN, Pose  bool
						Steps, Clips int
						Slice        int     `json:"slice_frames"`
						Pre          int     `json:"pre_frames"`
						Shapes       [][]int `json:"init_shapes"`
					}
					if err := json.Unmarshal([]byte(meta[name]), &r); err != nil {
						t.Fatal(err)
					}
					// The recorded noise, split per clip and per step.
					var inits, noises [][]float32
					iv, nv := f32(name+".init"), f32(name+".noise")
					for _, s := range r.Shapes {
						n := 1
						for _, d := range s {
							n *= d
						}
						inits, iv = append(inits, iv[:n]), iv[n:]
						for range r.Steps {
							noises, nv = append(noises, nv[:n]), nv[n:]
						}
					}
					if len(iv) != 0 || len(nv) != 0 {
						t.Fatalf("%d initial and %d step noise values left over", len(iv), len(nv))
					}
					o := CatV2TONOptions{Frames: frames, Masks: masks, Garment: garment, Steps: r.Steps, Guidance: r.Guidance,
						SliceFrames: r.Slice, PreFrames: r.Pre, NoAdaCN: !r.AdaCN, Repaint: name == "adacn", Inits: inits, Noises: noises}
					if r.Pose {
						o.Pose = poses
					}
					var masked, joined lat
					var pred0 []float32
					o.onMasked = func(l lat) { masked = l }
					o.onLatents = func(l lat) { joined = l }
					o.onPred = func(clip, step int, p []float32) {
						if clip == 0 && step == 0 {
							pred0 = append([]float32(nil), p...)
						}
					}
					res, err := m.Generate(o)
					if err != nil {
						t.Fatal(err)
					}
					if res.Clips != r.Clips {
						t.Errorf("%d clips, want %d", res.Clips, r.Clips)
					}
					cmp(t, "masked video latents", masked.v, f32(name+".enc_masked"), 1e-4)
					cmp(t, "clip 0 first prediction", pred0, f32(name+".pred0"), 1e-4)
					cmp(t, "joined latents", joined.v, f32(name+".latents"), 1e-4)
					half := func(v []float32) []float32 { // [−1, 1] → [0, 1]
						r := make([]float32, len(v))
						for i, a := range v {
							r[i] = a*0.5 + 0.5
						}
						return r
					}
					cmp(t, "video", tensor.MustSlice[float32](res.Unpainted), half(f32(name+".out")), 2e-4)
					if o.Repaint {
						cmp(t, "repainted video", tensor.MustSlice[float32](res.Video), half(f32(name+".repaint")), 2e-4)
					}
				})
			}
		})
	}
}
