package cli

import (
	"context"
	"fmt"
	"io"
	"net/http"
	"os"
	"path/filepath"
	"strings"
	"time"

	"github.com/sushvibez/light/engine"
	"github.com/sushvibez/light/hub"
)

// HunyuanVideo 1.5's prompt rewriting (the release's
// hyvideo/utils/rewrite: t2v_rewrite_system_prompt as the system message,
// the prompt as the user turn; for image to video i2v_rewrite_system_prompt
// with the prompt in its {} as the only user turn, which the release sends
// with the image to a vision model). The instructions are the release's
// files under the Tencent Hunyuan Community licence, so Light does not ship
// them: they are fetched at a pinned commit of the release's repository and
// cached under ~/.cache/light/hunyuanvideo-1.5 (or $LIGHT_HV15_REWRITE_DIR).

const (
	hv15RewriteCommit = "632d02695c9b816731ca35cac7f0c8164cd7fe92"
	hv15RewriteURL    = "https://raw.githubusercontent.com/Tencent-Hunyuan/HunyuanVideo-1.5/" + hv15RewriteCommit + "/hyvideo/utils/rewrite/"
)

// hv15RewriteDir is where the instruction files are cached.
func hv15RewriteDir() string {
	if d := os.Getenv("LIGHT_HV15_REWRITE_DIR"); d != "" {
		return d
	}
	home, err := os.UserHomeDir()
	if err != nil {
		home = "."
	}
	return filepath.Join(home, ".cache", "light", "hunyuanvideo-1.5", hv15RewriteCommit[:12])
}

// hv15RewriteFile returns a cached instruction file, downloading it when
// missing (not with HF_HUB_OFFLINE set).
func hv15RewriteFile(name string) ([]byte, error) {
	dir := hv15RewriteDir()
	p := filepath.Join(dir, name)
	if raw, err := os.ReadFile(p); err == nil {
		return raw, nil
	}
	if hub.Offline() {
		return nil, fmt.Errorf("hunyuanvideo-1.5 rewrite: %s not cached in %s and offline mode is set", name, dir)
	}
	if err := os.MkdirAll(dir, 0o755); err != nil {
		return nil, err
	}
	ctx, cancel := context.WithTimeout(context.Background(), 2*time.Minute)
	defer cancel()
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, hv15RewriteURL+name, nil)
	if err != nil {
		return nil, err
	}
	resp, err := http.DefaultClient.Do(req)
	if err != nil {
		return nil, fmt.Errorf("hunyuanvideo-1.5 rewrite: download %s: %w", name, err)
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		return nil, fmt.Errorf("hunyuanvideo-1.5 rewrite: download %s: HTTP %d", name, resp.StatusCode)
	}
	raw, err := io.ReadAll(io.LimitReader(resp.Body, 1<<20))
	if err != nil {
		return nil, fmt.Errorf("hunyuanvideo-1.5 rewrite: download %s: %w", name, err)
	}
	if err := os.WriteFile(p, raw, 0o644); err != nil {
		return nil, err
	}
	return raw, nil
}

// pyTripleQuoted is the value of `name = """..."""` in Python source (no
// escapes are interpreted: the release's files have none).
func pyTripleQuoted(src, name string) (string, error) {
	start := name + ` = """`
	i := strings.Index(src, start)
	if i < 0 {
		return "", fmt.Errorf("no %s in the file", name)
	}
	rest := src[i+len(start):]
	j := strings.Index(rest, `"""`)
	if j < 0 {
		return "", fmt.Errorf("%s is not closed", name)
	}
	if strings.Contains(rest[:j], `\`) {
		return "", fmt.Errorf("%s has escapes", name)
	}
	return rest[:j], nil
}

// hv15RewriteStyle is the release's rewriter for text (i2v false) or image
// to video. Its reply is English (text to video) or Chinese (image to
// video), as the instructions ask; Qwen-style reasoning is turned off.
func hv15RewriteStyle(i2v bool) (engine.RewriteStyle, error) {
	file, name := "t2v_prompt.py", "t2v_rewrite_system_prompt"
	if i2v {
		file, name = "i2v_prompt.py", "i2v_rewrite_system_prompt"
	}
	raw, err := hv15RewriteFile(file)
	if err != nil {
		return engine.RewriteStyle{}, err
	}
	sys, err := pyTripleQuoted(string(raw), name)
	if err != nil {
		return engine.RewriteStyle{}, fmt.Errorf("hunyuanvideo-1.5 rewrite %s: %w", file, err)
	}
	st := engine.RewriteStyle{Name: "HunyuanVideo 1.5 " + name, NoThink: true}
	if i2v {
		if !strings.Contains(sys, "{}") {
			return engine.RewriteStyle{}, fmt.Errorf("hunyuanvideo-1.5 rewrite %s: no {} for the prompt", file)
		}
		st.Messages = func(p string) []engine.Message {
			return []engine.Message{{Role: "user", Content: strings.Replace(sys, "{}", p, 1)}}
		}
	} else {
		st.Messages = func(p string) []engine.Message {
			return []engine.Message{{Role: "system", Content: sys}, {Role: "user", Content: p}}
		}
	}
	return st, nil
}
