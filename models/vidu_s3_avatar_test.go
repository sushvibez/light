package models

import (
	"fmt"
	"github.com/sushvibez/light/internal/testfix"
	"testing"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/safetensors"
	"github.com/sushvibez/light/tensor"
)

var viduAvatarTiny = testfix.Path("../diffusion/testdata/vidu-s3-avatar-tiny/")

func viduAvatarRef(t *testing.T, name string) map[string]*tensor.Tensor {
	t.Helper()
	ref, _, err := safetensors.LoadFiles([]string{viduAvatarTiny + name}, device.CPU())
	if err != nil {
		t.Fatal(err)
	}
	return ref
}

// viduSlice is x[:, :, from:from+n] (contiguous).
func viduSlice(t *testing.T, x *tensor.Tensor, from, n int) *tensor.Tensor {
	t.Helper()
	s, err := x.Narrow(2, from, n)
	if err != nil {
		t.Fatal(err)
	}
	if s, err = s.Contiguous(); err != nil {
		t.Fatal(err)
	}
	return s
}

// TestViduS3AvatarBackboneMatchesReference runs the Avatar Mini backbone
// with tiny random weights (BF16 layout) against Vidu's own
// ViduS3DenseBackbone (scripts/verify/ref_vidu_s3_avatar.py): a prefill
// with the head latent, a masked caption, two references and 8 audio
// tokens, then six chunks of three frames with 25 audio tokens each, a
// 2-chunk sink (the second re-encoded clean) and a 2-chunk window (chunks
// 5 and 6 evict). CPU and WebGPU.
func TestViduS3AvatarBackboneMatchesReference(t *testing.T) {
	testfix.Need(t)
	ref := viduAvatarRef(t, "backbone_ref.safetensors")
	refs := []*tensor.Tensor{ref["ref0"], ref["ref1"]}
	audio := func(i int) ViduS3AvatarInput {
		from, n := 0, ViduS3AvatarHeadAudio
		if i > 0 {
			from, n = ViduS3AvatarHeadAudio+(i-1)*ViduS3AvatarChunkAudio, ViduS3AvatarChunkAudio
		}
		return ViduS3AvatarInput{DAC: viduSlice(t, ref["dac"], from, n), Speech: viduSlice(t, ref["speech"], from, n),
			References: refs}
	}
	for _, dev := range viduDevices() {
		t.Run(dev.String(), func(t *testing.T) {
			m, err := LoadViduS3AvatarBackbone(viduAvatarTiny+"backbone", dev, false)
			if err != nil {
				t.Fatal(err)
			}
			m.SinkChunks, m.WindowChunks = 2, 2
			in := audio(0)
			in.Prompt, in.Mask = ref["prompt"], viduMask(t, ref["mask"])
			st, err := m.Prefill(ref["head"], in)
			if err != nil {
				t.Fatal(err)
			}
			for i := 1; ; i++ {
				want, ok := ref[fmt.Sprintf("bf16_out%d", i)]
				if !ok {
					break
				}
				out, err := m.Chunk(st, ref[fmt.Sprintf("noise%d", i)], audio(i))
				if err != nil {
					t.Fatal(err)
				}
				viduCmp(t, fmt.Sprintf("chunk %d", i), out, want, 1e-4)
			}
		})
	}
}

// TestViduS3AvatarRefinerMatchesReference runs the Avatar refiner (one
// layer; W8A8 as released and the BF16 layout) against Vidu's
// ViduS3DenseRefiner: the first window (the head and three frames, the
// first replaced by the HR reference), then three more frames after the
// previous LR frame, with the DAC tokens and the carried two-token tail.
func TestViduS3AvatarRefinerMatchesReference(t *testing.T) {
	testfix.Need(t)
	ref := viduAvatarRef(t, "refiner_ref.safetensors")
	noise := func(f int) (*tensor.Tensor, error) {
		n, ok := ref[fmt.Sprintf("noise%d", f)]
		if !ok {
			return nil, fmt.Errorf("no noise for frame %d", f)
		}
		return n, nil
	}
	for _, dev := range viduDevices() {
		for _, tc := range []struct {
			tag, dir string
			tol      float64
		}{
			// W8A8: one activation moved across an int8 rounding boundary
			// moves a frame by a few 1e-3 (see the Editing refiner test).
			{"int8", "refiner", 1e-2}, {"bf16", "refiner_bf16", 1e-4},
		} {
			t.Run(dev.String()+"/"+tc.tag, func(t *testing.T) {
				m, err := LoadViduS3Refiner(viduAvatarTiny+tc.dir, dev)
				if err != nil {
					t.Fatal(err)
				}
				for i := range 2 {
					out, err := m.RefineAvatar(ref[fmt.Sprintf("lr%d", i)], ref[fmt.Sprintf("hr%d", i)],
						ref[fmt.Sprintf("audio%d", i)], noise)
					if err != nil {
						t.Fatal(err)
					}
					viduCmp(t, fmt.Sprintf("window %d", i), out, ref[fmt.Sprintf("%s_out%d", tc.tag, i)], tc.tol)
				}
			})
		}
	}
}
