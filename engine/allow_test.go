package engine

import (
	"github.com/sushvibez/light/internal/testtmp"
	"io"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func writeCacheFile(t *testing.T, p, body string) {
	t.Helper()
	if err := os.MkdirAll(filepath.Dir(p), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(p, []byte(body), 0o644); err != nil {
		t.Fatal(err)
	}
}

// fakeCache lays out an HF cache with a complete repo, a sharded repo
// missing a shard, and a config-only repo.
func fakeCache(t *testing.T) string {
	home := testtmp.Dir(t)
	t.Setenv("HF_HOME", home)
	t.Setenv("HF_HUB_OFFLINE", "1") // nothing in these tests may reach the network
	hubDir := filepath.Join(home, "hub")
	snap := func(repo string) string {
		d := filepath.Join(hubDir, "models--"+strings.ReplaceAll(repo, "/", "--"))
		writeCacheFile(t, filepath.Join(d, "refs", "main"), "abc")
		return filepath.Join(d, "snapshots", "abc")
	}
	s := snap("org/complete")
	writeCacheFile(t, filepath.Join(s, "config.json"), "{}")
	writeCacheFile(t, filepath.Join(s, "model.safetensors"), "x")
	s = snap("org/sharded")
	writeCacheFile(t, filepath.Join(s, "model.safetensors.index.json"), `{"weight_map":{"a":"model-00001-of-00002.safetensors","b":"model-00002-of-00002.safetensors"}}`)
	writeCacheFile(t, filepath.Join(s, "model-00001-of-00002.safetensors"), "x")
	s = snap("org/configonly")
	writeCacheFile(t, filepath.Join(s, "config.json"), "{}")
	return home
}

// Requests may load only allowed, local or fully cached models unless
// AllowDownload is set.
func TestMayLoad(t *testing.T) {
	fakeCache(t)
	local := testtmp.Dir(t)
	gguf := filepath.Join(local, "m.gguf")
	writeCacheFile(t, gguf, "x")
	var lim Limits
	for _, c := range []struct {
		spec Spec
		ok   bool
	}{
		{Spec{ID: "org/complete", Repo: "org/complete"}, true},
		{Spec{ID: "org/sharded", Repo: "org/sharded"}, false},
		{Spec{ID: "org/configonly", Repo: "org/configonly"}, false},
		{Spec{ID: "org/absent", Repo: "org/absent"}, false},
		{Spec{ID: "folder", Repo: local}, true},
		{Spec{ID: "q", GGUF: gguf, TokenizerPath: filepath.Join(local, "t.json")}, true},
		{Spec{ID: "q2", GGUF: filepath.Join(local, "missing.gguf")}, false},
		{Spec{ID: "../escape", Repo: "../escape"}, false},
	} {
		if err := lim.mayLoad(c.spec); (err == nil) != c.ok {
			t.Errorf("%s: err %v, want ok=%v", c.spec.ID, err, c.ok)
		}
	}
	lim.Allow = []string{"org/absent"}
	if err := lim.mayLoad(Spec{ID: "org/absent", Repo: "org/absent"}); err != nil {
		t.Errorf("allow-listed: %v", err)
	}
	if err := (Limits{AllowDownload: true}).mayLoad(Spec{ID: "org/x", Repo: "org/x"}); err != nil {
		t.Errorf("AllowDownload: %v", err)
	}
}

// /v1/audio/speech naming an uncached repo is refused with 403 before any
// load; an allow-listed one gets as far as the (offline) Hub, also 403.
func TestOpenAISpeechNoDownload(t *testing.T) {
	fakeCache(t)
	post := func(h http.Handler, model string) (int, string) {
		srv := httptest.NewServer(h)
		defer srv.Close()
		resp, err := http.Post(srv.URL+"/v1/audio/speech", "application/json", strings.NewReader(`{"input":"hi","model":"`+model+`"}`))
		if err != nil {
			t.Fatal(err)
		}
		defer resp.Body.Close()
		b, _ := io.ReadAll(resp.Body)
		return resp.StatusCode, string(b)
	}
	rt := NewRuntime()
	if code, body := post(OpenAIHandler(rt), "evil/huge-model"); code != 403 || !strings.Contains(body, "-allow-download") {
		t.Errorf("uncached repo: %d %s", code, body)
	}
	if code, body := post(OpenAIHandler(rt), "org/sharded"); code != 403 {
		t.Errorf("partly cached repo: %d %s", code, body)
	}
	lim := DefaultLimits
	lim.Allow = []string{"evil/huge-model"}
	if code, body := post(OpenAIHandlerLimits(rt, lim), "evil/huge-model"); code != 403 || !strings.Contains(body, "HF_HUB_OFFLINE") {
		t.Errorf("allowed but offline: %d %s", code, body)
	}
}
