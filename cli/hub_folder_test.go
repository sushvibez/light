package cli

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

func TestResolveFolder(t *testing.T) {
	const sha = "0123456789abcdef0123456789abcdef01234567"
	repo := map[string]string{
		"README.md": "x", ".gitattributes": "x",
		"tr-fp8/config.json": "{}", "tr-fp8/light_convert.json": "{}", "tr-fp8/a.safetensors": "weights", "tr-fp8/notes.txt": "x",
		"te-fp8/config.json": "{}", "te-fp8/b.safetensors": "other",
		"empty/config.json": "{}",
	}
	var fetched []string
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if strings.HasPrefix(r.URL.Path, "/api/models/me/fp8/") {
			var sib []map[string]any
			for n, b := range repo {
				sib = append(sib, map[string]any{"rfilename": n, "size": len(b)})
			}
			_ = json.NewEncoder(w).Encode(map[string]any{"sha": sha, "siblings": sib})
			return
		}
		_, name, ok := strings.Cut(r.URL.Path, "/me/fp8/resolve/"+sha+"/")
		if b, have := repo[name]; ok && have {
			if r.Method == http.MethodGet {
				fetched = append(fetched, name)
			}
			w.Header().Set("X-Repo-Commit", sha)
			_, _ = w.Write([]byte(b))
			return
		}
		http.NotFound(w, r)
	}))
	defer srv.Close()
	t.Setenv("HF_ENDPOINT", srv.URL)
	t.Setenv("HF_HOME", testtmp.Dir(t))
	t.Setenv("HF_HUB_CACHE", testtmp.Dir(t))

	dir, err := resolveFolder("me/fp8/tr-fp8")
	if err != nil {
		t.Fatal(err)
	}
	if b, err := os.ReadFile(filepath.Join(dir, "a.safetensors")); err != nil || string(b) != "weights" {
		t.Fatalf("weights: %q, %v", b, err)
	}
	if len(fetched) != 3 {
		t.Fatalf("fetched %v, want the folder's json and safetensors files only", fetched)
	}
	if got, err := resolveFolder(dir); err != nil || got != dir {
		t.Fatalf("local folder: %q, %v", got, err)
	}
	for _, bad := range []string{"me/fp8/empty", "me/fp8/nope", "me/fp8", "me/none/x", "single", "./a/b", "~/a/b", "/a/b/c"} {
		if got, err := resolveFolder(bad); err == nil {
			t.Errorf("%s: resolved to %s", bad, got)
		}
	}
}
