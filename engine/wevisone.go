package engine

import (
	"errors"
	"fmt"
	"image"

	"github.com/sushvibez/light/models"
	"github.com/sushvibez/light/tensor"
)

// qwenImageConfig is the Qwen tower's processor geometry: Model.QwenImage
// when set, else the tower's default.
func (m *Model) qwenImageConfig() models.Qwen35ImageConfig {
	if m.QwenImage != nil {
		return *m.QwenImage
	}
	return m.vision.ImageConfig()
}

// WeVisOneImageConfig is the processor geometry WeVisOne-VL's engine
// passes to its AutoProcessor (min_pixels 16·32², max_pixels 2025·32²);
// transformers 5 resizes with torchvision's antialiased bicubic.
func WeVisOneImageConfig() models.Qwen35ImageConfig {
	return models.Qwen35ImageConfig{PatchSize: 16, TemporalPatchSize: 2, MergeSize: 2,
		MinPixels: 16 * 32 * 32, MaxPixels: 2025 * 32 * 32, TorchResize: true}
}

// WeVisOneFeatures teacher-forces a reply for WeVisOne-VL's pixel decoder:
// msgs (one image) rendered as for Generate, followed by reply (the
// generated tokens), run once without a cache through the Qwen3-VL tower and
// LM. It returns the pre-merge maps of vision blocks layers and the
// last-layer hidden states at the seg (<OBJ>) tokens.
func (m *Model) WeVisOneFeatures(msgs []Message, reply []int32, layers []int, seg int64) (*models.WeVisOneFeatures, error) {
	if !m.mu.TryLock() {
		return nil, ErrBusy
	}
	defer m.mu.Unlock()
	lm, ok := m.LM.(*models.Llama)
	if !ok || !lm.IsQwen3VL() {
		return nil, fmt.Errorf("engine: %s is not a Qwen3-VL model", m.Spec.ID)
	}
	var imgs []image.Image
	for _, msg := range msgs {
		imgs = append(imgs, msg.Images...)
	}
	if len(imgs) != 1 {
		return nil, errors.New("engine: WeVisOne decodes masks for exactly one image")
	}
	if m.vision == nil {
		var v *models.Qwen35Vision
		err := m.loadTower(func() (err error) { v, err = models.LoadQwen35VisionFromHF(m.Spec.Repo, m.Dev); return })
		if err != nil {
			return nil, fmt.Errorf("engine: vision tower: %w", err)
		}
		m.vision = v
	}
	ids, err := m.PromptIDs(msgs, GenOpts{})
	if err != nil {
		return nil, err
	}
	cfg := m.qwenImageConfig()
	px, grid, err := models.Qwen35ImagePatches(imgs[0], cfg)
	if err != nil {
		return nil, err
	}
	pt, err := tensor.New(px, []int{grid[1] * grid[2], len(px) / (grid[1] * grid[2])}, m.Dev)
	if err != nil {
		return nil, err
	}
	tok := lm.Cfg.ImageTokenID
	n := grid[0] * grid[1] * grid[2] / (cfg.MergeSize * cfg.MergeSize)
	var seq []int64
	placed := 0
	for _, id := range ids {
		if int64(id) != tok {
			seq = append(seq, int64(id))
			continue
		}
		placed++
		for range n {
			seq = append(seq, tok)
		}
	}
	if placed != 1 {
		return nil, fmt.Errorf("engine: the template placed %d images, want 1", placed)
	}
	for _, id := range reply {
		seq = append(seq, int64(id))
	}
	if len(seq) > lm.MaxContext() {
		return nil, fmt.Errorf("engine: prompt and reply have %d tokens, model max is %d", len(seq), lm.MaxContext())
	}
	f, err := models.WeVisOneTeacherForce(lm, m.vision, layers, pt, grid, seq, seg)
	settle()
	return f, err
}
