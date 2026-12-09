package diffusion

import "testing"

// The first Qwen-Image-Edit's prompt (diffusers' QwenImageEditPipeline)
// holds its one image's tokens unlabelled; 2509 / 2511 label each image.
func TestQwenEditPictures(t *testing.T) {
	const tok = "<|vision_start|><|image_pad|><|vision_end|>"
	if got := qwenEditPictures(1, true); got != tok {
		t.Errorf("single: %q", got)
	}
	if got, want := qwenEditPictures(2, false), "Picture 1: "+tok+"Picture 2: "+tok; got != want {
		t.Errorf("plus: %q, want %q", got, want)
	}
}
