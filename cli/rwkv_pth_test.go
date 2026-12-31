package cli

import (
	"path/filepath"
	"testing"

	"github.com/sushvibez/light/internal/testfix"
)

// `light run -model <file>.pth` (or a folder holding one and no
// config.json) resolves to the BlinkDL RWKV checkpoint itself.
func TestResolveChatRWKVPth(t *testing.T) {
	testfix.Need(t)
	dir := testfix.Path("../models/testdata/rwkv6-tiny")
	for _, q := range []string{dir, filepath.Join(dir, "rwkv6-tiny.pth")} {
		e, err := resolveChat(nil, q)
		if err != nil {
			t.Fatal(err)
		}
		if e.Kind != "pytorch" || e.ModelType != "rwkv6" || filepath.Base(e.Spec.Repo) != "rwkv6-tiny.pth" || !filepath.IsAbs(e.Spec.Repo) {
			t.Errorf("%s: %+v", q, e)
		}
	}
}
