package engine

import (
	"context"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync"
	"testing"

	"github.com/sushvibez/light/internal/testtmp"
)

// A text-only Apertus 1.5 prefetch fetches the language model's shards and
// not the vision and audio tokenizers' (0.9 GB and 0.3 GB on the real repo,
// named as there).
func TestPrefetchApertus15SkipsMediaTokenizers(t *testing.T) {
	const repo = "org/apertus15"
	files := map[string]string{
		"config.json": `{"model_type":"apertus1p5","text_config":{"model_type":"apertus1p5_text"}}`,
		"model.safetensors.index.json": `{"weight_map":{
			"model.language_model.embed_tokens.weight":"model-apertus-model-00001-of-00002.safetensors",
			"model.language_model.norm.weight":"model-apertus-model-00002-of-00002.safetensors",
			"lm_head.weight":"model-apertus-model-00002-of-00002.safetensors",
			"model.vision_tokenizer.encoder.weight":"model-vision_tokenizer-model.safetensors",
			"model.audio_tokenizer.decoder.weight":"model-wavtokenizer-model.safetensors"}}`,
		"model-apertus-model-00001-of-00002.safetensors": "a",
		"model-apertus-model-00002-of-00002.safetensors": "b",
		"model-vision_tokenizer-model.safetensors":       "v",
		"model-wavtokenizer-model.safetensors":           "w",
	}
	var mu sync.Mutex
	var fetched []string
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path == "/api/models/"+repo+"/revision/main" {
			_, _ = w.Write([]byte(`{"sha":"` + fakeSHA + `"}`))
			return
		}
		_, after, ok := strings.Cut(r.URL.Path, "/resolve/")
		_, file, _ := strings.Cut(after, "/")
		body, found := files[file]
		if !ok || !found {
			http.NotFound(w, r)
			return
		}
		mu.Lock()
		fetched = append(fetched, file)
		mu.Unlock()
		w.Header().Set("X-Repo-Commit", fakeSHA)
		_, _ = w.Write([]byte(body))
	}))
	defer srv.Close()
	t.Setenv("HF_HOME", testtmp.Dir(t))
	t.Setenv("HF_ENDPOINT", srv.URL)
	t.Setenv("HF_HUB_OFFLINE", "")

	if err := prefetchSpec(context.Background(), Spec{ID: "apertus15", Repo: repo}); err != nil {
		t.Fatal(err)
	}
	mu.Lock()
	defer mu.Unlock()
	got := strings.Join(fetched, " ")
	for _, want := range []string{"model-apertus-model-00001-of-00002.safetensors", "model-apertus-model-00002-of-00002.safetensors"} {
		if !strings.Contains(got, want) {
			t.Errorf("%s not fetched (fetched: %s)", want, got)
		}
	}
	for _, skip := range []string{"vision_tokenizer", "wavtokenizer"} {
		if strings.Contains(got, skip) {
			t.Errorf("%s fetched (fetched: %s)", skip, got)
		}
	}
}
