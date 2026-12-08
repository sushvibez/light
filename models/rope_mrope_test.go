package models

import (
	"encoding/json"
	"testing"
)

// Qwen2.5-VL configs (Kandinsky 6's text encoder) carry
// rope_scaling {"type": "mrope", "mrope_section": [16, 24, 24]}: plain
// RoPE frequencies for the generic loader, not an error.
func TestRopeScalingMRoPEIsPlain(t *testing.T) {
	var p hfRopeParams
	if err := json.Unmarshal([]byte(`{"type": "mrope", "mrope_section": [16, 24, 24]}`), &p); err != nil {
		t.Fatal(err)
	}
	s, err := p.scaling(0, 128000)
	if err != nil || s != nil {
		t.Fatalf("scaling = %v, %v; want nil, nil", s, err)
	}
}
