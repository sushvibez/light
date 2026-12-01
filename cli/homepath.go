package cli

import (
	"fmt"
	"os"
	"path/filepath"
	"strings"
)

// expandHomeArgs replaces a leading ~ in path-like arguments ("~", "~/x",
// "~\x", and "-flag=~/x") with the home directory. POSIX shells do this
// before Light sees the argument; PowerShell and cmd pass "~" through to
// native programs, so `light convert ... ~/ck/model` failed on Windows.
func expandHomeArgs(args []string) []string {
	home, err := os.UserHomeDir()
	if err != nil || home == "" {
		return args
	}
	out := make([]string, len(args))
	for i, a := range args {
		out[i] = expandHome(a, home)
	}
	return out
}

func expandHome(a, home string) string {
	if strings.HasPrefix(a, "-") {
		if flag, val, ok := strings.Cut(a, "="); ok {
			return flag + "=" + expandHome(val, home)
		}
		return a
	}
	switch {
	case a == "~":
		return home
	case strings.HasPrefix(a, "~/") || strings.HasPrefix(a, `~\`):
		return filepath.Join(home, filepath.FromSlash(a[2:]))
	}
	return a
}

// notAPipelineHint explains a local folder that `light image` cannot use as
// its model: a text encoder or LLM folder (config.json with architectures,
// no model_index.json), e.g. a converted encoder passed where the pipeline
// repo goes. "" when repo is not such a folder.
func notAPipelineHint(repo string) string {
	st, err := os.Stat(repo)
	if err != nil || !st.IsDir() {
		return ""
	}
	b, err := os.ReadFile(filepath.Join(repo, "config.json"))
	if err != nil || !strings.Contains(string(b), `"architectures"`) {
		return ""
	}
	return fmt.Sprintf("%s is a language-model / text-encoder folder, not an image pipeline: "+
		"give it as -text-encoder and the pipeline repo as the model, e.g.\n"+
		"  light image -text-encoder %s black-forest-labs/FLUX.2-klein-4B \"prompt\"", repo, repo)
}
