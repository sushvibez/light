package diffusion

import (
	"context"
	"errors"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/sushvibez/light/hub"
	"github.com/sushvibez/light/internal/testtmp"
)

func TestJeverationAssetsOfflineCache(t *testing.T) {
	home := testtmp.Dir(t)
	t.Setenv("HF_HOME", home)
	t.Setenv("HF_HUB_OFFLINE", "1")
	put := func(repo, rev, name, body string) {
		t.Helper()
		p := filepath.Join(home, "hub", "models--"+strings.ReplaceAll(repo, "/", "--"), "snapshots", rev, name)
		if err := os.MkdirAll(filepath.Dir(p), 0755); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(p, []byte(body), 0644); err != nil {
			t.Fatal(err)
		}
	}
	groups := []struct {
		repo, rev string
		names     []string
	}{
		{jeverationRepo, jeverationRevision, []string{"jeveration.pt", "decoder512.pt"}},
		{jeverationBackboneRepo, jeverationBackboneRevision, []string{"config.json", "tokenizer.json", "tokenizer_config.json", "chat_template.jinja", "model-1.safetensors", "model-2.safetensors"}},
		{jeverationTokenizerRepo, jeverationTokenizerRevision, []string{"config.json", "model.safetensors"}},
		{jeverationCLIPRepo, jeverationCLIPRevision, []string{"open_clip_model.safetensors"}},
		{jeverationCLIPTokenizerRepo, jeverationCLIPTokenizerRevision, []string{"vocab.json", "merges.txt"}},
	}
	for _, g := range groups {
		for _, name := range g.names {
			put(g.repo, g.rev, name, "fixture")
		}
	}
	put(jeverationBackboneRepo, jeverationBackboneRevision, "model.safetensors.index.json", `{"weight_map":{"a":"model-1.safetensors","b":"model-2.safetensors","c":"model-1.safetensors"}}`)
	o, err := ResolveJeverationAssets(context.Background(), JeverationOptions{})
	if err != nil {
		t.Fatal(err)
	}
	folders := []string{o.Weights, o.Backbone, o.Tokenizer, o.CLIP, o.CLIPTokenizer}
	for i, g := range groups {
		want := filepath.Join(home, "hub", "models--"+strings.ReplaceAll(g.repo, "/", "--"), "snapshots", g.rev)
		if folders[i] != want {
			t.Fatalf("folder %d: got %q want %q", i, folders[i], want)
		}
	}
	if o.CLIP == o.CLIPTokenizer {
		t.Fatal("different repositories combined into one snapshot")
	}
}

func TestJeverationAssetsLocalAndCancellation(t *testing.T) {
	t.Setenv("HF_HOME", testtmp.Dir(t))
	t.Setenv("HF_HUB_OFFLINE", "1")
	dir := testtmp.Dir(t)
	for _, name := range []string{"vocab.json", "merges.txt"} {
		if err := os.WriteFile(filepath.Join(dir, name), []byte("fixture"), 0644); err != nil {
			t.Fatal(err)
		}
	}
	input := JeverationOptions{Weights: "weights", Backbone: "backbone", Tokenizer: "tatitok", CLIP: dir}
	o, err := ResolveJeverationAssets(context.Background(), input)
	if err != nil {
		t.Fatal(err)
	}
	if o.Weights != input.Weights || o.CLIPTokenizer != dir {
		t.Fatal("local overrides changed")
	}
	ctx, cancel := context.WithCancel(context.Background())
	cancel()
	if _, err = ResolveJeverationAssets(ctx, JeverationOptions{}); !errors.Is(err, context.Canceled) {
		t.Fatal(err)
	}
	if _, err = ResolveJeverationAssets(context.Background(), JeverationOptions{}); !errors.Is(err, hub.ErrOffline) {
		t.Fatalf("cache miss: %v", err)
	}
}
