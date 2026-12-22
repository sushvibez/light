package diffusion

import (
	"fmt"
	"io"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/models"
	"github.com/sushvibez/light/tensor"
)

// promptCache is one prompt's text conditioning.
type promptCache struct {
	key    string
	embeds *tensor.Tensor
	neg    *tensor.Tensor // the negative / empty prompt's (classifier-free guidance), if computed
	ids    []int64
}

// promptMemo is the last prompt's text conditioning, shared by the
// pipelines whose Generate reuses it for an unchanged prompt (FLUX.2,
// FLUX 3, Z-Image): no encoder load or run.
type promptMemo struct {
	prompt  promptCache
	encodes int
	// Notes, when set, receives one-line notices ("reusing prompt
	// embeddings").
	Notes io.Writer
}

// Encodes counts text encoder runs (one per prompt encoded; the negative
// prompt of classifier-free guidance counts as one).
func (m *promptMemo) Encodes() int { return m.encodes }

// reuse returns the cached conditioning for key (with the negative one
// when cfg), printing the notice; ok is false when it must be encoded, and
// the old conditioning is then dropped.
func (m *promptMemo) reuse(key string, cfg bool) (c promptCache, ok bool) {
	if c := m.prompt; c.embeds != nil && c.key == key && (!cfg || c.neg != nil) {
		if m.Notes != nil {
			fmt.Fprintln(m.Notes, "reusing prompt embeddings")
		}
		return c, true
	}
	m.prompt = promptCache{}
	return promptCache{}, false
}

// encoderOptions are a pipeline's text encoder load options: the first
// depth decoder layers, streamed (with a host copy of them off the CPU)
// in the StreamedEncoder residency.
func encoderOptions(depth int, res Residency, encDev device.Device) models.CausalLMOptions {
	o := models.CausalLMOptions{Layers: depth, Stream: res == StreamedEncoder}
	if o.Stream && !encDev.SameAs(device.CPU()) {
		o.HostAlloc = streamHostAlloc(encDev)
	}
	return o
}

// streamedHostCache is HostCache for a pipeline in the StreamedEncoder
// residency: the streamed encoder's host copy of its layers.
func streamedHostCache(enc *models.Llama, encDev device.Device) (int64, bool) {
	if enc == nil {
		return 0, false
	}
	n, _ := enc.StreamHostCopy()
	return n, n > 0 && device.IsCUDA(encDev)
}

// streamedHostErr is why a streamed encoder reads its layers from the
// mapped files instead of a host copy (nil otherwise).
func streamedHostErr(res Residency, enc *models.Llama) error {
	if res != StreamedEncoder || enc == nil {
		return nil
	}
	_, err := enc.StreamHostCopy()
	return err
}

// afterEncode frees the text encoder when the models load in turn (drop
// clears the pipeline's field) and the last streamed layers otherwise.
func (r *residency) afterEncode(enc *models.Llama, drop func(), pt *phaseTimer) {
	switch {
	case r.inTurn():
		drop()
		releaseMemory()
		pt.mark("free encoder", nil)
	case enc != nil && enc.Streamed():
		releaseMemory()
	}
}

// encodePhase names the encode phase for the timings.
func encodePhase(enc *models.Llama) string {
	if enc != nil && enc.Streamed() {
		return "encode (streamed)"
	}
	return "encode"
}
