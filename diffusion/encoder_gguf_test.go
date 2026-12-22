package diffusion

import (
	"bytes"
	"encoding/json"
	"github.com/sushvibez/light/internal/testfix"
	"math"
	"os"
	"path/filepath"
	"testing"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/hub"
	"github.com/sushvibez/light/internal/testtmp"
	"github.com/sushvibez/light/models"
	"github.com/sushvibez/light/tensor"
)

// Z-Image with its text encoder as a GGUF file (models.WriteEncoderGGUF
// of the tiny pipeline's Qwen3; -text-encoder file.gguf): at F32 the image
// equals the safetensors run; at Q8_0 (the down projections and nothing
// else quantize at this width) it stays close; the same in the
// sequential (load, encode, free) residency, whose memory plan reads the
// GGUF's tensor sizes.
func TestZImageGGUFTextEncoder(t *testing.T) {
	testfix.Need(t)
	raw, err := os.ReadFile("testdata/zimage-tiny-pipe.json")
	if err != nil {
		t.Fatal(err)
	}
	var ref struct {
		Prompt       string    `json:"prompt"`
		Height       int       `json:"height"`
		Width        int       `json:"width"`
		Steps        int       `json:"steps"`
		MaxSeqLen    int       `json:"max_seq_len"`
		Guidance     float32   `json:"guidance"`
		Latents      []float32 `json:"latents"`
		LatentsShape []int     `json:"latents_shape"`
	}
	if err := json.Unmarshal(raw, &ref); err != nil {
		t.Fatal(err)
	}
	tj, err := hub.Download("black-forest-labs/FLUX.2-klein-4B", "main", "tokenizer/tokenizer.json")
	if err != nil {
		t.Skip(err)
	}
	files := map[dtype.DType]string{}
	for _, q := range []dtype.DType{dtype.F32, dtype.Q8_0} {
		var buf bytes.Buffer
		if err := models.WriteEncoderGGUF(testfix.Path("testdata/zimage-tiny-pipe/text_encoder"), &buf, q, nil); err != nil {
			t.Fatal(err)
		}
		files[q] = filepath.Join(testtmp.Dir(t), q.String()+".gguf")
		if err := os.WriteFile(files[q], buf.Bytes(), 0o644); err != nil {
			t.Fatal(err)
		}
	}
	gen := func(t *testing.T, enc string, seq bool) []float32 {
		o := ZImageLoadOptions{TokenizerJSON: tj, Sequential: seq}
		if enc != "" {
			o.Components = map[string]string{"text_encoder": enc}
		}
		p, err := LoadZImage(testfix.Path("testdata/zimage-tiny-pipe"), device.CPU(), o)
		if err != nil {
			t.Fatal(err)
		}
		lat, _ := tensor.New(ref.Latents, ref.LatentsShape, device.CPU())
		res, err := p.Generate(ZImageOptions{Prompt: ref.Prompt, Width: ref.Width, Height: ref.Height,
			Steps: ref.Steps, Guidance: ref.Guidance, MaxSeqLen: ref.MaxSeqLen, Latents: lat})
		if err != nil {
			t.Fatal(err)
		}
		return append([]float32(nil), tensor.MustSlice[float32](res.Image)...)
	}
	base := gen(t, "", false)
	for _, c := range []struct {
		q   dtype.DType
		seq bool
		tol float64
	}{{dtype.F32, false, 1e-6}, {dtype.Q8_0, false, 0.05}, {dtype.Q8_0, true, 0.05}} {
		got := gen(t, files[c.q], c.seq)
		md := 0.0
		for i := range base {
			md = math.Max(md, math.Abs(float64(got[i]-base[i])))
		}
		t.Logf("%v (sequential %v): image max diff %.3g from the safetensors encoder", c.q, c.seq, md)
		if md > c.tol {
			t.Errorf("%v (sequential %v): image differs by %.3g", c.q, c.seq, md)
		}
	}
}
