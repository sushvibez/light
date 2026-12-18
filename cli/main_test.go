package cli

import (
	"os"
	"testing"
)

// TestMain keeps the tests' MiniMax-H3 AdaLN rows out of the user's cache,
// which holds only the most recent schedules: the tiny pipelines' entries
// pushed out real ones.
func TestMain(m *testing.M) {
	dir, err := os.MkdirTemp("", "light-cli-adaln-")
	if err != nil {
		panic(err)
	}
	os.Setenv("LIGHT_H3_ADALN_CACHE", dir)
	code := m.Run()
	os.RemoveAll(dir)
	os.Exit(code)
}
