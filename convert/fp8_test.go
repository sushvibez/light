package convert

import (
	"bytes"
	"github.com/sushvibez/light/internal/testfix"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/internal/testtmp"
	"github.com/sushvibez/light/safetensors"
	"github.com/sushvibez/light/tensor"
)

const td = "../diffusion/testdata/"

func loadDir(t *testing.T, dir string) map[string]*tensor.Tensor {
	t.Helper()
	files, _ := filepath.Glob(filepath.Join(dir, "*.safetensors"))
	if len(files) == 0 {
		t.Fatalf("no weights in %s", dir)
	}
	m, _, err := safetensors.LoadFiles(files, device.CPU())
	if err != nil {
		t.Fatal(err)
	}
	return m
}

func raw(t *testing.T, x *tensor.Tensor) []byte {
	t.Helper()
	c, err := x.Contiguous()
	if err != nil {
		t.Fatal(err)
	}
	return c.Storage().CPUBytes()[:c.DType().ByteSize(c.NumElements())]
}

// The Go converter writes what scripts/verify/make_{zimage,flux3}_fp8_real.py
// wrote with PyTorch (the fixtures): the same tensors, FP8 codes and scales,
// bit for bit.
func TestFP8MatchesTorchFixtures(t *testing.T) {
	testfix.Need(t)
	for _, name := range []string{"zimage-tiny-pipe", "flux3-tiny-pipe"} {
		t.Run(name, func(t *testing.T) {
			if _, err := os.Stat(testfix.Path(td + name + "-fp8")); err != nil {
				t.Skip(err)
			}
			want := loadDir(t, testfix.Path(td+name+"-fp8"))
			scale := "off" // the fixture decides: it was made with or without --no-scale
			for k := range want {
				if strings.HasSuffix(k, ".weight_scale") {
					scale = "on"
				}
			}
			out := filepath.Join(testtmp.Dir(t), "out")
			res, err := FP8(Options{Source: testfix.Path(td + name), Out: out, Scale: scale})
			if err != nil {
				t.Fatal(err)
			}
			if res.Scaled != (scale == "on") || res.ParamsFP8 == 0 || res.RelErr <= 0 || res.RelErr > 0.2 {
				t.Errorf("result %+v", res)
			}
			t.Logf("scale %s: %d of %d params in FP8, relative RMS error %.4g", scale, res.ParamsFP8, res.Params, res.RelErr)
			got := loadDir(t, out)
			if len(got) != len(want) {
				t.Fatalf("%d tensors, the fixture has %d", len(got), len(want))
			}
			n8 := 0
			for k, w := range want {
				g, ok := got[k]
				if !ok {
					t.Fatalf("missing %s", k)
				}
				if g.DType() != w.DType() || !g.Shape().Equal(w.Shape()) {
					t.Fatalf("%s: %v %v, fixture %v %v", k, g.DType(), g.Shape(), w.DType(), w.Shape())
				}
				if !bytes.Equal(raw(t, g), raw(t, w)) {
					t.Errorf("%s (%v): values differ from the PyTorch conversion", k, g.DType())
				}
				if g.DType() == dtype.F8E4M3 {
					n8++
				}
			}
			if n8 == 0 {
				t.Error("no FP8 tensors")
			}
			f, ok := Inspect(out)
			if !ok || f.Component != Transformer || f.Scaled != res.Scaled || f.Source != testfix.Path(td+name) {
				t.Errorf("Inspect: %+v %v", f, ok)
			}
			if _, err := FP8(Options{Source: testfix.Path(td + name), Out: out}); err == nil || !strings.Contains(err.Error(), "-force") {
				t.Errorf("second conversion into the same folder: %v", err)
			}
			if _, err := FP8(Options{Source: out, Out: filepath.Join(testtmp.Dir(t), "again")}); err == nil || !strings.Contains(err.Error(), "already FP8") {
				t.Errorf("converting FP8 weights: %v", err)
			}
		})
	}
}

// Sharding, the plain cast FLUX.2 takes, and the text encoder's rules
// (embedding kept, config files copied, an index for the shards).
func TestFP8Flux2TransformerAndEncoder(t *testing.T) {
	src := testfix.Path(td + "flux2-tiny-pipe")
	if _, err := os.Stat(src); err != nil {
		t.Skip(err)
	}
	dir := testtmp.Dir(t)
	tr, err := FP8(Options{Source: src, Out: filepath.Join(dir, "tr"), ShardBytes: 64 << 10})
	if err != nil {
		t.Fatal(err)
	}
	if tr.Scaled || len(tr.Files) < 2 {
		t.Errorf("FLUX.2 transformer: scaled %v, %d files (want a plain cast in several shards)", tr.Scaled, len(tr.Files))
	}
	if _, err := os.Stat(filepath.Join(dir, "tr", indexName(Transformer))); err != nil {
		t.Error(err)
	}
	srcT, gotT := loadDir(t, src+"/transformer"), loadDir(t, filepath.Join(dir, "tr"))
	if len(srcT) != len(gotT) {
		t.Errorf("transformer: %d tensors from %d", len(gotT), len(srcT))
	}
	for k, g := range gotT {
		two := g.Rank() == 2 && strings.HasSuffix(k, ".weight")
		if two != (g.DType() == dtype.F8E4M3) {
			t.Errorf("%s: rank %d stored as %v", k, g.Rank(), g.DType())
		}
		if !two && !bytes.Equal(raw(t, g), raw(t, srcT[k])) {
			t.Errorf("%s: a tensor that is not cast changed", k)
		}
	}

	te, err := FP8(Options{Source: src, Component: TextEncoder, Out: filepath.Join(dir, "te")})
	if err != nil {
		t.Fatal(err)
	}
	if !te.Scaled {
		t.Error("text encoder: want per-tensor scales")
	}
	gotE := loadDir(t, filepath.Join(dir, "te"))
	for k, g := range gotE {
		if strings.Contains(k, "embed_tokens") && g.DType() == dtype.F8E4M3 {
			t.Errorf("%s: the embedding must keep its stored dtype", k)
		}
		if g.DType() == dtype.F8E4M3 {
			if _, ok := gotE[strings.TrimSuffix(k, ".weight")+".weight_scale"]; !ok {
				t.Errorf("%s has no scale", k)
			}
		}
	}
	for _, f := range []string{"config.json", indexName(TextEncoder), ManifestName} {
		if _, err := os.Stat(filepath.Join(dir, "te", f)); err != nil {
			t.Error(err)
		}
	}

	// Discovery: both folders are found and match the pipeline they came
	// from by source; a copy without any note matches by config; a folder
	// cast from another repo does not.
	found := Find([]string{dir})
	if len(found) != 2 {
		t.Fatalf("Find: %+v", found)
	}
	for _, comp := range []string{Transformer, TextEncoder} {
		if f, how, ok := Match(src, comp, found); !ok || how != "source" || f.Component != comp {
			t.Errorf("Match %s: %+v %q %v", comp, f, how, ok)
		}
	}
	anon := found[1] // "tr"
	if anon.Component != Transformer {
		anon = found[0]
	}
	anon.Source = ""
	if _, how, ok := Match(src, Transformer, []Found{anon}); !ok || how != "config" {
		t.Errorf("Match by config: %q %v", how, ok)
	}
	anon.Source = "someone/another-finetune"
	if _, _, ok := Match(src, Transformer, []Found{anon}); ok {
		t.Error("a folder cast from another repo matched")
	}
	if _, _, ok := Match(testfix.Path(td+"zimage-tiny-pipe"), Transformer, []Found{{Path: anon.Path, Component: Transformer}}); ok {
		t.Error("a FLUX.2 transformer matched Z-Image by config")
	}
}

func TestDefaultOut(t *testing.T) {
	t.Setenv("LIGHT_MODELS_DIR", "/lib")
	want := filepath.Join("/lib", "converted", "black-forest-labs--FLUX.2-klein-4B-text-encoder-fp8")
	if got := DefaultOut("black-forest-labs/FLUX.2-klein-4B", TextEncoder); got != want {
		t.Error(got)
	}
}
