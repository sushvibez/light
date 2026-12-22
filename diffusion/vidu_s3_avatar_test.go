package diffusion

import (
	"encoding/json"
	"fmt"
	"github.com/sushvibez/light/internal/testfix"
	"math"
	"os"
	"testing"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/models"
	"github.com/sushvibez/light/ops"
	"github.com/sushvibez/light/safetensors"
	"github.com/sushvibez/light/tensor"
)

var viduAvatarDir = testfix.Path("testdata/vidu-s3-avatar-tiny/")

func viduAvatarLoad(t *testing.T, name string) map[string]*tensor.Tensor {
	t.Helper()
	r, _, err := safetensors.LoadFiles([]string{viduAvatarDir + name}, device.CPU())
	if err != nil {
		t.Fatal(err)
	}
	return r
}

func viduAvatarDevices() []device.Device {
	devs := []device.Device{device.CPU()}
	if g, err := device.WebGPU(0); err == nil {
		devs = append(devs, g)
	}
	return devs
}

// viduAvatarHost reads a tensor's values at F32.
func viduAvatarHost(t *testing.T, x *tensor.Tensor) []float32 {
	t.Helper()
	g, err := x.To(device.CPU())
	if err != nil {
		t.Fatal(err)
	}
	if g.DType() != dtype.F32 {
		if g, err = ops.Cast(g, dtype.F32); err != nil {
			t.Fatal(err)
		}
	}
	if g, err = g.Contiguous(); err != nil {
		t.Fatal(err)
	}
	return tensor.MustSlice[float32](g)
}

func viduAvatarCmp(t *testing.T, name string, got, want *tensor.Tensor, tol float64) {
	t.Helper()
	if !got.Shape().Equal(want.Shape()) {
		t.Fatalf("%s: shape %v, want %v", name, got.Shape(), want.Shape())
	}
	viduAvatarCmpSlices(t, name, viduAvatarHost(t, got), viduAvatarHost(t, want), tol)
}

func viduAvatarCmpSlices(t *testing.T, name string, gv, wv []float32, tol float64) {
	t.Helper()
	if len(gv) != len(wv) {
		t.Fatalf("%s: %d values, want %d", name, len(gv), len(wv))
	}
	md := 0.0
	for i := range gv {
		md = math.Max(md, math.Abs(float64(gv[i]-wv[i])))
	}
	t.Logf("%s: max diff %.3g", name, md)
	if !(md <= tol) {
		t.Errorf("%s differs by %.3g (tolerance %.3g)", name, md, tol)
	}
}

// viduAvatarWave is the reference's (1, 2, n) track as two channels, the
// first n samples.
func viduAvatarWave(t *testing.T, x *tensor.Tensor, n int) [][]float32 {
	t.Helper()
	v := viduAvatarHost(t, x)
	L := x.Dim(2)
	return [][]float32{append([]float32(nil), v[:n]...), append([]float32(nil), v[L:L+n]...)}
}

func viduAvatarAudio(t *testing.T, dev device.Device) *ViduS3Avatar {
	t.Helper()
	avae, err := models.LoadViduS3AudioVAE(viduAvatarDir+"audio_vae", dev)
	if err != nil {
		t.Fatal(err)
	}
	w2v, err := models.LoadWav2Vec2(viduAvatarDir+"wav2vec", dev)
	if err != nil {
		t.Fatal(err)
	}
	return &ViduS3Avatar{Dev: dev, AudioVAE: avae, Wav2Vec: w2v}
}

// TestViduS3AvatarAudioMatchesReference checks Avatar's audio conditioning
// against Vidu's code with tiny random weights: the DAC VAE encoder (weight
// norm, Snake, strided convs, latent normalisation) on 0.5 s, the sinc
// resampler to 16 kHz, a transformers Wav2Vec2Model (group-norm conv
// stack, grouped position conv, post-norm layers) on 1.5 s, the whole
// _build_avatar_audio (silent head, DAC chunks with context), and
// load_audio's linear resample. CPU and WebGPU.
func TestViduS3AvatarAudioMatchesReference(t *testing.T) {
	testfix.Need(t)
	ref := viduAvatarLoad(t, "audio_ref.safetensors")
	n := ref["wave"].Dim(2)
	wave := viduAvatarWave(t, ref["wave"], n)
	mono := make([]float32, n)
	for i := range n {
		mono[i] = (wave[0][i] + wave[1][i]) / 2
	}
	viduAvatarCmpSlices(t, "sinc resample", viduS3SincResample(mono, 48000, 16000), viduAvatarHost(t, ref["resampled"]), 1e-5)
	viduAvatarCmpSlices(t, "linear resample", ViduS3LinearResample(viduAvatarHost(t, ref["mono16k"]), 16000, 48000),
		viduAvatarHost(t, ref["linear48k"]), 1e-6)
	for _, dev := range viduAvatarDevices() {
		t.Run(dev.String(), func(t *testing.T) {
			p := viduAvatarAudio(t, dev)
			x, err := viduS3Stereo(wave, 0, 24000, device.CPU())
			if err != nil {
				t.Fatal(err)
			}
			z, err := p.AudioVAE.Encode(x)
			if err != nil {
				t.Fatal(err)
			}
			viduAvatarCmp(t, "dac latent", z, ref["chunk_latent"], 1e-4)
			h, err := p.speechFeatures(wave)
			if err != nil {
				t.Fatal(err)
			}
			want := ref["speech"]
			if want, err = want.Reshape(want.Dim(1), want.Dim(2)); err != nil {
				t.Fatal(err)
			}
			viduAvatarCmp(t, "wav2vec", h, want, 1e-4)
			dac, speech, err := p.AudioFeatures(wave, 1.5)
			if err != nil {
				t.Fatal(err)
			}
			feats, err := ops.Concat([]*tensor.Tensor{dac, speech}, 1)
			if err != nil {
				t.Fatal(err)
			}
			viduAvatarCmp(t, "features", feats, ref["features"], 1e-4)
		})
	}
}

// TestViduS3AvatarMatchesReference runs one second of Vidu S3 Avatar Mini
// with tiny random weights against Vidu's own flow
// (scripts/verify/ref_vidu_s3_avatar.py, after validate_transformers.py):
// the audio features of a 1 s stereo track, a 32 x 48 portrait encoded as
// the head latent and at 64 x 96 as the refiner's first reference, three
// backbone chunks (head, two of three frames), two refiner windows (BF16
// layout) with the decoded frame fed back, and the LightVAE streaming
// decode (25 frames; five are kept). The VAE is the Editing reference's
// (testdata/vidu-s3-tiny). CPU and WebGPU.
func TestViduS3AvatarMatchesReference(t *testing.T) {
	testfix.Need(t)
	var vaeDir = testfix.Path("testdata/vidu-s3-tiny/")
	raw, err := os.ReadFile(vaeDir + "cases.json")
	if err != nil {
		t.Fatal(err)
	}
	var cases struct {
		VAE struct {
			Dim    int       `json:"dim"`
			DecDim int       `json:"dec_dim"`
			ZDim   int       `json:"z_dim"`
			Mean   []float32 `json:"mean"`
			Std    []float32 `json:"std"`
		} `json:"vae"`
	}
	if err := json.Unmarshal(raw, &cases); err != nil {
		t.Fatal(err)
	}
	raw, err = os.ReadFile(viduAvatarDir + "cases.json")
	if err != nil {
		t.Fatal(err)
	}
	var acases struct {
		Avatar struct {
			Seed     int64   `json:"seed"`
			Duration float64 `json:"duration"`
		} `json:"avatar"`
	}
	if err := json.Unmarshal(raw, &acases); err != nil {
		t.Fatal(err)
	}
	vcfg := models.ViduS3VAEConfig(cases.VAE.DecDim)
	vcfg.BaseDim, vcfg.ZDim = cases.VAE.Dim, cases.VAE.ZDim
	vcfg.LatentsMean, vcfg.LatentsStd = cases.VAE.Mean, cases.VAE.Std
	ref := viduAvatarLoad(t, "avatar_ref.safetensors")
	aref := viduAvatarLoad(t, "audio_ref.safetensors")
	dur := acases.Avatar.Duration
	wave := viduAvatarWave(t, aref["wave"], int(dur*ViduS3AvatarSampleRate))
	mask := tensor.MustSlice[float32](ref["mask"])
	for _, dev := range viduAvatarDevices() {
		t.Run(dev.String(), func(t *testing.T) {
			p := viduAvatarAudio(t, dev)
			if p.VAE, err = models.LoadViduS3VAEWith(vcfg, vaeDir+"wan_vae.safetensors", vaeDir+"lightvae.safetensors", dev); err != nil {
				t.Fatal(err)
			}
			if p.Backbone, err = models.LoadViduS3AvatarBackbone(viduAvatarDir+"backbone", dev, false); err != nil {
				t.Fatal(err)
			}
			if p.Refiner, err = models.LoadViduS3Refiner(viduAvatarDir+"refiner_bf16", dev); err != nil {
				t.Fatal(err)
			}
			dac, speech, err := p.AudioFeatures(wave, dur)
			if err != nil {
				t.Fatal(err)
			}
			feats, err := ops.Concat([]*tensor.Tensor{dac, speech}, 1)
			if err != nil {
				t.Fatal(err)
			}
			viduAvatarCmp(t, "features", feats, ref["features"], 1e-4)
			names := map[string]string{"source": "source_latent"}
			video, err := p.Animate(ViduS3AvatarOptions{
				Portrait: ref["image"], PortraitHR: ref["hr_image"], Audio: wave, Duration: dur,
				Prompt: ref["prompt"], Mask: mask, Seed: acases.Avatar.Seed,
				BackboneNoise: func(i int) *tensor.Tensor { return ref[fmt.Sprintf("bnoise%d", i)] },
				RefinerNoise:  func(f int) *tensor.Tensor { return ref[fmt.Sprintf("rnoise%d", f)] },
				Trace: func(name string, x *tensor.Tensor) {
					key := name
					if k, ok := names[name]; ok {
						key = k
					}
					want, ok := ref[key]
					if !ok {
						t.Errorf("no reference for %s", name)
						return
					}
					viduAvatarCmp(t, name, x, want, 1e-4)
				},
			})
			if err != nil {
				t.Fatal(err)
			}
			if video.Dim(2) != 1+24*int(dur) {
				t.Fatalf("video %v: want %d frames", video.Shape(), 1+24*int(dur))
			}
			v := viduAvatarHost(t, video)
			C, F, HW := video.Dim(1), video.Dim(2), video.Dim(3)*video.Dim(4)
			idx := viduAvatarHost(t, ref["frame_index"])
			var got []float32
			for c := range C {
				for _, f := range idx {
					got = append(got, v[(c*F+int(f))*HW:(c*F+int(f)+1)*HW]...)
				}
			}
			viduAvatarCmpSlices(t, "frames", got, viduAvatarHost(t, ref["frames"]), 1e-4)
		})
	}
}
