package cli

import (
	"bytes"
	"github.com/sushvibez/light/internal/testfix"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/sushvibez/light/hub"
	"github.com/sushvibez/light/internal/testtmp"
)

// -lora specs: strength suffixes, Windows drive letters, local files.
func TestParseLoRAs(t *testing.T) {
	dir := testtmp.Dir(t)
	f := filepath.Join(dir, "a.safetensors")
	if err := os.WriteFile(f, nil, 0o644); err != nil {
		t.Fatal(err)
	}
	ls, err := parseLoRAs([]string{f, f + ":0.6", f + ":-1.5"})
	if err != nil {
		t.Fatal(err)
	}
	for i, want := range []float32{1, 0.6, -1.5} {
		if ls[i].Path != f || ls[i].Scale != want {
			t.Errorf("%d: %+v, want %s at %v", i, ls[i], f, want)
		}
	}
	if _, err := parseLoRAs([]string{dir}); err == nil {
		t.Error("a folder was accepted")
	}
	if _, err := parseLoRAs([]string{"no-such-file.safetensors:0.5"}); err == nil {
		t.Error("a missing file was accepted")
	}
}

// light image -lora end to end on the tiny FLUX.1 pipeline (its PEFT
// LoRA, diffusion/testdata/flux-tiny-lora): at strength 0.7 it changes the
// image, at 0 it does not. On the tiny FLUX.2 klein pipeline (whose 4-layer
// text encoder the CLI's default layers cannot run) the BFL-layout LoRA
// loads onto the transformer and a FLUX.1 LoRA is refused; Z-Image refuses
// -lora.
func TestImageCommandTinyLoRA(t *testing.T) {
	testfix.Need(t)
	dir := testtmp.Dir(t)
	dd := "../diffusion/testdata/"
	run := func(name string, extra ...string) []byte {
		t.Helper()
		out := filepath.Join(dir, name+".png")
		args := append([]string{"-device", "cpu", "-steps", "2", "-width", "32", "-height", "32", "-guidance", "3.5", "-seed", "3", "-o", out}, extra...)
		if err := cmdImage(append(args, dd+"flux-tiny-pipe", "a red cube on a blue table")); err != nil {
			t.Fatal(err)
		}
		png, err := os.ReadFile(out)
		if err != nil {
			t.Fatal(err)
		}
		return png
	}
	lora1 := dd + "flux-tiny-lora.safetensors"
	base := run("base")
	if bytes.Equal(run("lora", "-lora", lora1+":0.7"), base) {
		t.Error("-lora left the image unchanged")
	}
	if !bytes.Equal(run("lora0", "-lora", lora1+":0"), base) {
		t.Error("-lora at strength 0 changed the image")
	}

	tok, err := hub.Download("black-forest-labs/FLUX.2-klein-4B", "main", "tokenizer/tokenizer.json")
	if err != nil {
		t.Skip(err)
	}
	pipe := filepath.Join(dir, "flux2")
	copyTree(t, dd+"flux2-tiny-pipe", pipe)
	b, err := os.ReadFile(tok)
	if err != nil {
		t.Fatal(err)
	}
	os.MkdirAll(filepath.Join(pipe, "tokenizer"), 0o755)
	if err := os.WriteFile(filepath.Join(pipe, "tokenizer", "tokenizer.json"), b, 0o644); err != nil {
		t.Fatal(err)
	}
	flux2 := func(lora string) error {
		return cmdImage([]string{"-device", "cpu", "-keep-loaded", "-steps", "1", "-o", filepath.Join(dir, "f2.png"), "-lora", lora, pipe, "x"})
	}
	// -keep-loaded applies the LoRA at load; the run then stops at the text encoder.
	if err := flux2(dd + "flux2-tiny-lora/bfl.safetensors:0.7"); err == nil || strings.Contains(err.Error(), "lora") {
		t.Errorf("FLUX.2 with its LoRA: %v (want only the tiny encoder's layer error)", err)
	}
	if err := flux2(lora1); err == nil || !strings.Contains(err.Error(), "not in the model") {
		t.Errorf("FLUX.2 with a FLUX.1 LoRA: %v", err)
	}
	// Z-Image takes its own LoRAs (a FLUX.1 one is refused by module name).
	zi := filepath.Join(dir, "zimage")
	copyTree(t, dd+"zimage-tiny-pipe", zi)
	os.MkdirAll(filepath.Join(zi, "tokenizer"), 0o755)
	if err := os.WriteFile(filepath.Join(zi, "tokenizer", "tokenizer.json"), b, 0o644); err != nil {
		t.Fatal(err)
	}
	zimage := func(name string, extra ...string) ([]byte, error) {
		out := filepath.Join(dir, name+".png")
		args := append([]string{"-device", "cpu", "-steps", "1", "-width", "64", "-height", "64", "-seed", "3", "-o", out}, extra...)
		if err := cmdImage(append(args, zi, "x")); err != nil {
			return nil, err
		}
		return os.ReadFile(out)
	}
	if _, err := zimage("zf1", "-lora", lora1); err == nil || !strings.Contains(err.Error(), "not a Z-Image transformer linear") {
		t.Errorf("Z-Image with a FLUX.1 LoRA: %v", err)
	}
	zb, err := zimage("zbase")
	if err != nil {
		t.Fatal(err)
	}
	zl, err := zimage("zlora", "-lora", dd+"image-lora/zimage.kohya.safetensors:0.5")
	if err != nil {
		t.Fatal(err)
	}
	if bytes.Equal(zb, zl) {
		t.Error("Z-Image -lora left the image unchanged")
	}
}
