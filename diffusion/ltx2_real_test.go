package diffusion

import (
	"encoding/json"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"slices"
	"strconv"
	"testing"
	"time"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/models"
	"github.com/sushvibez/light/safetensors"
	"github.com/sushvibez/light/tensor"
)

// LTX-2 against diffusers at BF16 (scripts/colab/ltx2_check.py writes
// <dir>/pipe and ltx2.ref.*), stage by stage on CUDA with Light's BF16
// weights (BF16 GEMMs, F32 activations): the token ids (exact), the
// prompt's stacked Gemma 3 states, both prompts' connector states, the
// transformer forward on diffusers' connector states (and isolated), then
// the pipeline from the reference's noise: video and audio latents, the
// video and the waveform. Writes <dir>/ltx2_light.mp4 (+ .wav). Runs when
// LIGHT_LTX2_REF names that folder; LIGHT_LTX2_RESIDENT=n streams the DiT
// blocks after the first n (a 40 GB GPU: 40); LIGHT_LTX2_CPU=1 runs on the
// CPU when there is no CUDA device (a High-RAM CPU runtime: stream with 0).
func TestLTX2RealMatchesDiffusers(t *testing.T) {
	dir := os.Getenv("LIGHT_LTX2_REF")
	if dir == "" {
		t.Skip("LIGHT_LTX2_REF not set")
	}
	var meta struct {
		Prompt, Negative             string
		IDs                          []int64
		NegIDs                       []int64 `json:"neg_ids"`
		Width, Height, Frames, Steps int
		FPS                          float64
		L                            int
		AudioFrames                  int `json:"audio_frames"`
		Timings                      map[string]float64
	}
	raw, err := os.ReadFile(filepath.Join(dir, "ltx2.ref.json"))
	if err != nil {
		t.Fatal(err)
	}
	if err := json.Unmarshal(raw, &meta); err != nil {
		t.Fatal(err)
	}
	ref, _, err := safetensors.LoadFiles([]string{filepath.Join(dir, "ltx2.ref.safetensors")}, device.CPU())
	if err != nil {
		t.Fatal(err)
	}
	dev, err := device.CUDA(0)
	if err != nil {
		if os.Getenv("LIGHT_LTX2_CPU") == "" {
			t.Skip("no CUDA device (LIGHT_LTX2_CPU=1 runs on the CPU)")
		}
		dev = device.CPU()
	}
	t.Logf("diffusers timings: %v", meta.Timings)
	compare := func(name string, got, want *tensor.Tensor) (mean float64) {
		t.Helper()
		g, err := host(got)
		if err != nil {
			t.Fatal(err)
		}
		w, err := host(want)
		if err != nil {
			t.Fatal(err)
		}
		if len(g) != len(w) {
			t.Fatalf("%s: %v (%d values), want %v", name, got.Shape(), len(g), want.Shape())
		}
		var mx, ref float64
		for i := range w {
			d := math.Abs(float64(g[i] - w[i]))
			mean += d
			mx = math.Max(mx, d)
			ref += math.Abs(float64(w[i]))
		}
		mean /= float64(len(w))
		ref /= float64(len(w))
		t.Logf("%s %v: mean |diff| %.3g (%.2g of mean |ref| %.3g), max %.3g", name, got.Shape(), mean, mean/ref, ref, mx)
		return mean
	}
	half := func(name string, i int) *tensor.Tensor {
		r := ref[name]
		h, err := r.Narrow(0, i, 1)
		if err != nil {
			t.Fatal(err)
		}
		return h
	}
	o := LTX2LoadOptions{Storage16: true, Sequential: true}
	if s := os.Getenv("LIGHT_LTX2_RESIDENT"); s != "" {
		n, _ := strconv.Atoi(s)
		o.StreamBlocks, o.ResidentBlocks = true, n
	}
	p, err := LoadLTX2(filepath.Join(dir, "pipe"), dev, o)
	if err != nil {
		t.Fatal(err)
	}
	ids, err := p.tokenize(meta.Prompt, meta.L)
	if err != nil {
		t.Fatal(err)
	}
	neg, err := p.tokenize(meta.Negative, meta.L)
	if err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(ids, meta.IDs) || !slices.Equal(neg, meta.NegIDs) {
		t.Fatalf("token ids differ:\n got %v / %v\nwant %v / %v", ids, neg, meta.IDs, meta.NegIDs)
	}
	t.Logf("token ids equal (%d, %d)", len(ids), len(neg))
	start := time.Now()
	if err := p.loadEncoder(); err != nil {
		t.Fatal(err)
	}
	t.Logf("text encoder + connectors load %.1f s", time.Since(start).Seconds())
	x, _ := tensor.New(ids, []int{1, len(ids)}, dev)
	start = time.Now()
	hs, err := p.TextEncoder.HiddenStates(x)
	if err != nil {
		t.Fatal(err)
	}
	n, D, K := len(ids), hs[0].Dim(2), len(hs)
	stack := make([]float32, n*D*K)
	for k, h := range hs {
		v, err := host(h)
		if err != nil {
			t.Fatal(err)
		}
		for i, val := range v {
			stack[i*K+k] = val
		}
	}
	t.Logf("gemma %.2f s", time.Since(start).Seconds())
	st, _ := tensor.New(stack, []int{n, D * K}, device.CPU())
	compare("text states", st, ref["states"])
	start = time.Now()
	cv, ca, err := p.EncodeIDs(ids, meta.L)
	if err != nil {
		t.Fatal(err)
	}
	nv, na, err := p.EncodeIDs(neg, meta.L)
	if err != nil {
		t.Fatal(err)
	}
	t.Logf("encode (both prompts) %.2f s", time.Since(start).Seconds())
	compare("connector video", cv, half("conn_video", 1))
	compare("connector audio", ca, half("conn_audio", 1))
	compare("connector video (negative)", nv, half("conn_video", 0))
	compare("connector audio (negative)", na, half("conn_audio", 0))
	p.prompt = ltx2Prompt{key: fmt.Sprint(ids, "|", neg, "|", meta.L), video: cv, audio: ca, negVideo: nv,
		negAudio: na, ids: ids, encodes: 2}
	p.TextEncoder, p.Connectors = nil, nil
	releaseMemory()
	start = time.Now()
	if err := p.loadTransformer(); err != nil {
		t.Fatal(err)
	}
	t.Logf("transformer load %.1f s (streamed: %v)", time.Since(start).Seconds(), p.Transformer.Streamed())
	F, h, w := (meta.Frames-1)/8+1, meta.Height/32, meta.Width/32
	noise, anoise := ref["noise"], ref["audio_noise"]
	pv, err := packVideo(noise)
	if err != nil {
		t.Fatal(err)
	}
	pa, err := packAudio(anoise)
	if err != nil {
		t.Fatal(err)
	}
	vt, _ := tensor.New(pv, []int{1, F * h * w, 128}, dev)
	at, _ := tensor.New(pa, []int{1, meta.AudioFrames, 128}, dev)
	rv, err := half("conn_video", 1).To(dev)
	if err != nil {
		t.Fatal(err)
	}
	ra, err := half("conn_audio", 1).To(dev)
	if err != nil {
		t.Fatal(err)
	}
	for _, iso := range []bool{false, true} {
		start = time.Now()
		vo, ao, err := p.Transformer.Forward(models.LTX2Inputs{Video: vt, Audio: at, Text: rv, AText: ra,
			Timesteps: []float32{1000}, F: F, H: h, W: w, FPS: meta.FPS, Isolate: iso})
		if err != nil {
			t.Fatal(err)
		}
		vh, _ := host(vo)
		sfx := ""
		if iso {
			sfx = "_iso"
		}
		t.Logf("forward%s %.2f s", sfx, time.Since(start).Seconds())
		vo2, _ := tensor.New(vh, vo.Shape().Dims(), device.CPU())
		compare("forward video"+sfx, vo2, ref["fwd_video"+sfx])
		compare("forward audio"+sfx, ao, ref["fwd_audio"+sfx])
	}
	start = time.Now()
	res, err := p.Generate(LTX2Options{PromptIDs: ids, NegativeIDs: neg, Width: meta.Width, Height: meta.Height,
		Frames: meta.Frames, FPS: meta.FPS, Steps: meta.Steps, MaxSequenceLength: meta.L, Latents: noise,
		AudioLatents: anoise, DecodeAudio: true})
	if err != nil {
		t.Fatal(err)
	}
	t.Logf("pipeline %.1f s (diffusers %.1f s)", time.Since(start).Seconds(), meta.Timings["pipeline"])
	compare("latents", res.Latents, ref["latents"])
	if r, ok := ref["audio_latents"]; ok {
		compare("audio latents", res.AudioLatents, r)
	}
	if mv := compare("video", res.Video, ref["video"]); mv > 0.08 {
		t.Errorf("video mean |diff| %.3g", mv)
	}
	compare("waveform", res.Audio, ref["wav"])
	files, err := SaveLTX2(filepath.Join(dir, "ltx2_light.mp4"), res, meta.FPS)
	if err != nil {
		t.Logf("save: %v", err)
	} else {
		t.Logf("wrote %v", files)
	}
}
