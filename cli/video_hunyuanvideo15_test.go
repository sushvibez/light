package cli

import "testing"

// TestHV15Repo maps `light video hunyuanvideo-1.5` to the Diffusers repos.
func TestHV15Repo(t *testing.T) {
	for _, c := range []struct {
		arg, variant string
		image        bool
		want         string
	}{
		{"hunyuanvideo-1.5", "", false, "hunyuanvideo-community/HunyuanVideo-1.5-Diffusers-480p_t2v_distilled"},
		{"hunyuanvideo-1.5", "", true, "hunyuanvideo-community/HunyuanVideo-1.5-Diffusers-480p_i2v_step_distilled"},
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
