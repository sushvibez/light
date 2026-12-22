package models

import (
	"encoding/json"
	"os"
	"path/filepath"
	"testing"
	"time"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/safetensors"
)

// TestCodecRealMatchesReference replays scripts/verify/ref_codecs_real.py
// (snac's own modules and transformers' EncodecModel, F32 on the CPU):
// LIGHT_CODECS_REF is its output folder with snac_32khz, snac_44khz and
// encodec_48khz (any of them). Each runs on the CPU, WebGPU and CUDA when
// present: SNAC's encoder latent, codes and decoded audio (checkSNAC);
// EnCodec's first-chunk embeddings, codes, scales, last-chunk padding and
// decoded stereo audio (checkEncodec).
//
//	LIGHT_CODECS_REF=<out>/codecs go test ./models -run TestCodecRealMatchesReference -v -timeout 30m
//
// Bars, as for the verified 24 kHz checkpoints: every code exact; audio
// within 2e-4 max |diff| (1e-3 on CUDA), the latent / embeddings within
// that times their range.
func TestCodecRealMatchesReference(t *testing.T) {
	root := os.Getenv("LIGHT_CODECS_REF")
	if root == "" {
		t.Skip("set LIGHT_CODECS_REF to the folder of scripts/verify/ref_codecs_real.py")
	}
	devs := codecDevices()
	if device.CUDAAvailable() {
		if d, err := device.CUDA(0); err == nil {
			devs = append(devs, d)
		}
	}
	found := 0
	for _, name := range []string{"snac_32khz", "snac_44khz", "encodec_48khz"} {
		dir := filepath.Join(root, name)
		raw, err := os.ReadFile(filepath.Join(dir, "ref.json"))
		if err != nil {
			t.Logf("%s: no reference, not checked (%v)", name, err)
			continue
		}
		found++
		var meta struct{ Repo, Kind string }
		if err := json.Unmarshal(raw, &meta); err != nil {
			t.Fatal(err)
		}
		for _, dev := range devs {
			tol := 2e-4
			if dev.Kind() == device.KindCUDA {
				tol = 1e-3
			}
			t.Run(name+"/"+dev.String(), func(t *testing.T) {
				t0 := time.Now()
				switch meta.Kind {
				case "snac":
					m, err := LoadSNAC(meta.Repo, dev)
					if err != nil {
						t.Fatal(err)
					}
					ref, _, err := safetensors.LoadFiles([]string{filepath.Join(dir, "ref.safetensors")}, device.CPU())
					if err != nil {
						t.Fatal(err)
					}
					checkSNAC(t, m, ref, tol)
				case "encodec":
					m, err := LoadEncodec(meta.Repo, dev)
					if err != nil {
						t.Fatal(err)
					}
					checkEncodec(t, m, dir, tol)
				default:
					t.Fatalf("kind %q", meta.Kind)
				}
				t.Logf("%s on %v: %.1f s with the load", meta.Repo, dev, time.Since(t0).Seconds())
			})
		}
	}
	if found == 0 {
		t.Fatalf("no snac_32khz, snac_44khz or encodec_48khz folder in %s", root)
	}
}
