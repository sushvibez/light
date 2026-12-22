package diffusion

import (
	"encoding/json"
	"github.com/sushvibez/light/internal/testtmp"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

// A modular pipeline repo laid out as black-forest-labs/flux-3-image-klein
// (no model_index.json: modular_model_index.json, component folders, a
// root single-file checkpoint and assets) snapshots through a fake Hub:
// the component folders download, the root checkpoint and assets do not.
func TestSnapshotModularRepo(t *testing.T) {
	const sha = "0123456789abcdef0123456789abcdef01234567"
	files := map[string]string{
		"modular_model_index.json":    `{"_class_name":"Flux3DistilledModularPipeline","transformer":["diffusers","Flux3Transformer2DModel",{}],"vae":["diffusers","AutoencoderKLFlux2",{}],"text_encoder":["transformers","Qwen3VLForConditionalGeneration",{}],"tokenizer":["transformers","Qwen3VLProcessor",{"subfolder":"text_encoder"}]}`,
		"transformer/config.json":     `{"_class_name":"Flux3Transformer2DModel"}`,
		"vae/config.json":             `{}`,
		"text_encoder/tokenizer.json": `{}`,
		"model.safetensors":           "root single file",
		"assets/a.jpg":                "jpg",
	}
	var fetched []string
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if strings.HasPrefix(r.URL.Path, "/api/models/org/f3") {
			var sib []map[string]any
			for n, b := range files {
				sib = append(sib, map[string]any{"rfilename": n, "size": len(b)})
			}
			json.NewEncoder(w).Encode(map[string]any{"sha": sha, "siblings": sib})
			return
		}
		name, ok := strings.CutPrefix(r.URL.Path, "/org/f3/resolve/"+sha+"/")
		if !ok {
			name, ok = strings.CutPrefix(r.URL.Path, "/org/f3/resolve/main/")
		}
		b, found := files[name]
		if !ok || !found {
			http.NotFound(w, r)
			return
		}
		fetched = append(fetched, name)
		w.Write([]byte(b))
	}))
	defer srv.Close()
	t.Setenv("HF_HOME", testtmp.Dir(t))
	t.Setenv("HF_ENDPOINT", srv.URL)
	t.Setenv("HF_HUB_OFFLINE", "")
	dir, err := Snapshot("org/f3")
	if err != nil {
		t.Fatal(err)
	}
	for _, f := range []string{"modular_model_index.json", "transformer/config.json", "vae/config.json", "text_encoder/tokenizer.json"} {
		if _, err := os.Stat(filepath.Join(dir, f)); err != nil {
			t.Errorf("%s not in the snapshot: %v", f, err)
		}
	}
	for _, f := range fetched {
		if f == "model.safetensors" || strings.HasPrefix(f, "assets/") {
			t.Errorf("fetched %s", f)
		}
	}
}
