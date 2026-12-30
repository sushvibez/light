package cli

import (
	"os"
	"path/filepath"
	"testing"
)

// TestHV15Repo maps `light video hunyuanvideo-1.5` to the Diffusers repos.
func TestHV15Repo(t *testing.T) {
	for _, c := range []struct {
		arg, variant string
		image        bool
		want         string
	}{
		{"hunyuanvideo-1.5", "", false, "hunyuanvideo-community/HunyuanVideo-1.5-Diffusers-480p_t2v"},
		{"hunyuanvideo-1.5", "", true, "hunyuanvideo-community/HunyuanVideo-1.5-Diffusers-480p_i2v"},
		{"HunyuanVideo-1.5", "720p_t2v", false, "hunyuanvideo-community/HunyuanVideo-1.5-Diffusers-720p_t2v"},
		{"some/repo", "720p_t2v", false, "some/repo"},
	} {
		if got := hv15Repo(c.arg, c.variant, c.image); got != c.want {
			t.Errorf("hv15Repo(%q, %q, %v) = %q, want %q", c.arg, c.variant, c.image, got, c.want)
		}
	}
	if !isHV15Video([]string{"-variant", "480p_t2v", "hunyuanvideo-1.5", "a cat"}) {
		t.Error("isHV15Video: the short name is not recognised")
	}
}

// TestHV15SRVersion maps -sr to the release's super-resolution versions.
func TestHV15SRVersion(t *testing.T) {
	for _, c := range []struct {
		flag string
		size int
		want string
	}{
		{"auto", 640, "720p_sr_distilled"}, {"", 960, "1080p_sr_distilled"}, {"off", 640, ""},
		{"1080p", 640, "1080p_sr_distilled"}, {"720p", 960, "720p_sr_distilled"},
	} {
		if got, err := hv15SRVersion(c.flag, c.size); err != nil || got != c.want {
			t.Errorf("hv15SRVersion(%q, %d) = %q, %v; want %q", c.flag, c.size, got, err, c.want)
		}
	}
	if _, err := hv15SRVersion("auto", 1440); err == nil {
		t.Error("no error for a base stage without a super-resolution stage")
	}
	if _, err := hv15SRVersion("4k", 640); err == nil {
		t.Error("no error for -sr 4k")
	}
}

// TestHV15RewriteStyle reads the rewriter instructions from cached files in
// the release's form (stand-in text: the real files are fetched, not
// shipped).
func TestHV15RewriteStyle(t *testing.T) {
	dir := t.TempDir()
	t.Setenv("LIGHT_HV15_REWRITE_DIR", dir)
	files := map[string]string{
		"t2v_prompt.py": "# header\n\nt2v_rewrite_system_prompt = \"\"\"Expand the prompt.\nOnly the prompt.\n\"\"\"\n",
		"i2v_prompt.py": "i2v_rewrite_system_prompt = \"\"\"\nRewrite for the image: {}\nOutput:\n\"\"\"\n",
	}
	for n, s := range files {
		if err := os.WriteFile(filepath.Join(dir, n), []byte(s), 0o644); err != nil {
			t.Fatal(err)
		}
	}
	st, err := hv15RewriteStyle(false)
	if err != nil {
		t.Fatal(err)
	}
	m := st.Messages("a cat")
	if len(m) != 2 || m[0].Role != "system" || m[0].Content != "Expand the prompt.\nOnly the prompt.\n" || m[1].Content != "a cat" || !st.NoThink {
		t.Errorf("t2v messages %+v", m)
	}
	if st, err = hv15RewriteStyle(true); err != nil {
		t.Fatal(err)
	}
	if m = st.Messages("a cat"); len(m) != 1 || m[0].Role != "user" || m[0].Content != "\nRewrite for the image: a cat\nOutput:\n" {
		t.Errorf("i2v messages %+v", m)
	}
	if _, err := pyTripleQuoted("x = 1\n", "t2v_rewrite_system_prompt"); err == nil {
		t.Error("no error for a missing name")
	}
}
