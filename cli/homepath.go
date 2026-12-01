package cli

import (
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
