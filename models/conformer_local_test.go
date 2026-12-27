package models

import (
	"encoding/json"
	"fmt"
	"os"
	"testing"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/internal/testfix"
	"github.com/sushvibez/light/safetensors"
)

// TestConformerLocalAttentionMatchesNeMo replays scripts/verify/ref_parakeet_local.py:
// NeMo's own ConformerEncoder (a tiny FastConformer, random weights) with
// full relative-position attention and after change_attention_model
// ("rel_pos_local_attn", [w, w]) for w = 4, 7, 16 (blocks of 2w frames
// over 51 encoder frames, the last short) and 64 (wider than the audio).
// Encode against the full run, EncodeLocal against each local one (also
// with query blocks of 1 and 5 frames), F32 relative error 1e-4.
func TestConformerLocalAttentionMatchesNeMo(t *testing.T) {
	dir := testfix.Path("testdata/parakeet-local")
	raw, err := os.ReadFile(dir + "/ref.json")
	if err != nil {
		t.Fatal(err)
	}
	var meta struct {
		Frames   int   `json:"frames"`
		Encoder  int   `json:"encoder_frames"`
		Contexts []int `json:"contexts"`
		Config   struct {
			FeatIn   int     `json:"feat_in"`
			Layers   int     `json:"n_layers"`
			DModel   int     `json:"d_model"`
			Heads    int     `json:"n_heads"`
			FF       float64 `json:"ff_expansion_factor"`
			Kernel   int     `json:"conv_kernel_size"`
			Factor   int     `json:"subsampling_factor"`
			Channels int     `json:"subsampling_conv_channels"`
			XScaling bool    `json:"xscaling"`
		} `json:"config"`
	}
	if err := json.Unmarshal(raw, &meta); err != nil {
		t.Fatal(err)
	}
	ref, _, err := safetensors.LoadFiles([]string{dir + "/ref.safetensors"}, device.CPU())
	if err != nil {
		t.Fatal(err)
	}
	c := meta.Config
	cfg := ConformerConfig{NumMelBins: c.FeatIn, Hidden: c.DModel, Layers: c.Layers, Heads: c.Heads,
		FFN: int(c.FF * float64(c.DModel)), ConvKernel: c.Kernel, SubsamplingFactor: c.Factor,
		SubsamplingChannels: c.Channels, SubsamplingKernel: 3, Bias: true, ConvBias: true, ScaleInput: c.XScaling}
	if cfg.SubsampledLen(meta.Frames) != meta.Encoder {
		t.Fatalf("%d encoder frames for %d, NeMo %d", cfg.SubsampledLen(meta.Frames), meta.Frames, meta.Encoder)
	}
	mel := refF32(t, ref, "mel")
	for _, dev := range testDevices() {
		t.Run(fmt.Sprint(dev), func(t *testing.T) {
			hf, _, err := safetensors.LoadFiles([]string{dir + "/model.safetensors"}, device.CPU())
			if err != nil {
				t.Fatal(err)
			}
			m, err := loadConformer(cfg, hf, "", dev)
			if err != nil {
				t.Fatal(err)
			}
			check := func(name string, w int) {
				t.Helper()
				enc, err := m.Encode(mel, meta.Frames)
				if w > 0 {
					enc, err = m.EncodeLocal(mel, meta.Frames, w)
				}
				if err != nil {
					t.Fatal(err)
				}
				got, err := kHost(enc)
				if err != nil {
					t.Fatal(err)
				}
				asrCmp(t, name, got, refF32(t, ref, name))
			}
			check("enc_full", 0)
			for _, w := range meta.Contexts {
				check(fmt.Sprintf("enc_local_%d", w), w)
			}
			// Other query blocks than 2w: the same answer.
			defer func() { localAttnBlock = 0 }()
			for _, blk := range []int{1, 5} {
				localAttnBlock = blk
				check("enc_local_4", 4)
				check("enc_local_64", 64)
			}
		})
	}
}
