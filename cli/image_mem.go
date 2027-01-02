package cli

import (
	"errors"
	"fmt"
	"io"
	"os"
	"strconv"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/diffusion"
)

// residencyPipe is a two-model pipeline (text encoder, then transformer)
// whose memory residency can change after loading (diffusion.Residency).
type residencyPipe interface {
	SetResidency(diffusion.Residency) error
	Residency() diffusion.Residency
	HostCache() (bytes int64, pinned bool)
}

// encoderStreamer is a pipeline that can keep its transformer resident and
// stream its text encoder (diffusion.StreamedEncoder: FLUX.2, FLUX 3,
// Z-Image).
type encoderStreamer interface {
	StreamHostErr() error
}

// memPlan is how light image holds a two-model pipeline.
type memPlan struct {
	start diffusion.Residency
	// auto: an out-of-memory error with both models resident (at load or
	// generating) switches to keeping the transformer resident with the
	// text encoder streamed (FLUX.2 / FLUX 3 / Z-Image), then to the
	// host-cached swap mode, or failing that to loading in turn, with one
	// notice line each (a session without an explicit -keep-loaded / -host-cache /
	// -stream-encoder). Those sessions also pick their start from the
	// free device memory (pickResidency).
	auto bool
	// swap: the host-cached mode is worth trying (a CUDA device).
	swap bool
	msg  io.Writer
}

// loadTwoModel loads a pipeline (load(true): nothing but the small parts;
// the models load per phase) as plan says, falling back on an
// out-of-memory error at load when plan.auto.
func loadTwoModel[P residencyPipe](plan memPlan, load func(inTurn bool) (P, error)) (P, error) {
	both := plan.start == diffusion.Resident || plan.start == diffusion.StreamedEncoder // loaded at load time
	p, err := load(!both)
	if err != nil {
		if !both || !plan.auto || !isOOM(err) {
			return p, err
		}
		diffusion.ReleaseMemory() // whatever the failed load left
		if p, err = load(true); err != nil {
			return p, err
		}
		fmt.Fprintln(plan.msg, degrade(p, plan.start, plan.swap))
		return p, nil
	}
	if plan.start == diffusion.HostCached {
		if err := p.SetResidency(diffusion.HostCached); err != nil {
			fmt.Fprintf(plan.msg, "host cache: %v; loading the text encoder and transformer in turn instead\n", err)
		}
	}
	return p, nil
}

// degrade moves a pipeline off mode from after an out-of-memory error:
// from Resident to the transformer resident with the text encoder streamed
// (FLUX.2 / FLUX 3 / Z-Image), else (and from that) to the host-cached swap
// mode when swap and the host memory allow, else to loading in turn; it
// returns the notice to print.
func degrade(p residencyPipe, from diffusion.Residency, swap bool) string {
	head := "out of memory with the text encoder and transformer both on the device: "
	if _, ok := p.(encoderStreamer); ok && from == diffusion.Resident {
		if err := p.SetResidency(diffusion.StreamedEncoder); err == nil {
			return head + "keeping the transformer loaded and running the text encoder layer by layer"
		}
	}
	if from == diffusion.StreamedEncoder {
		head = "out of memory with the transformer loaded and the text encoder streamed: "
	}
	why := ""
	if swap {
		err := p.SetResidency(diffusion.HostCached)
		if err == nil {
			return head + "switching to the host-cached swap mode (" + hostCacheText(p) + ")"
		}
		why = fmt.Sprintf(" (host cache: %v)", err)
		if !errors.Is(err, diffusion.ErrHostMemory) {
			why = fmt.Sprintf(" (host cache failed: %v)", err)
		}
	}
	if err := p.SetResidency(diffusion.SequentialLoad); err != nil {
		return head + fmt.Sprintf("could not switch to loading in turn: %v", err)
	}
	return head + "loading them in turn for each prompt" + why
}

// hostCacheText describes a pipeline's host cache.
func hostCacheText(p residencyPipe) string {
	b, pinned := p.HostCache()
	kind := "pageable"
	if pinned {
		kind = "pinned"
	}
	return fmt.Sprintf("%.1f GB of text encoder + transformer weights in %s host memory, each moved to the device for its phase", float64(b)/(1<<30), kind)
}

// residentText is the session banner's memory line for a two-model
// pipeline.
func residentText(p residencyPipe, resident string) string {
	switch p.Residency() {
	case diffusion.StreamedEncoder:
		return "keeping the transformer loaded; " + streamedText(p)
	case diffusion.HostCached:
		return "host-cached swap mode: " + hostCacheText(p)
	case diffusion.SequentialLoad:
		return "loading the text encoder and transformer in turn for each prompt: every image pays the loads"
	}
	return resident
}

// sessionFallback is the interactive session's reaction to an
// out-of-memory error while generating with both models resident: degrade
// and report; nil when it does not apply.
func sessionFallback(p residencyPipe, plan memPlan) func() string {
	degradable := func() bool {
		r := p.Residency()
		return r == diffusion.Resident || r == diffusion.StreamedEncoder
	}
	if !plan.auto || !degradable() {
		return nil
	}
	return func() string {
		if !degradable() {
			return ""
		}
		return degrade(p, p.Residency(), plan.swap)
	}
}

// streamedText describes a streamed text encoder's weights.
func streamedText(p residencyPipe) string {
	const s = "the text encoder runs layer by layer, each uploaded before it runs"
	b, pinned := p.HostCache()
	if b > 0 {
		kind := "pageable"
		if pinned {
			kind = "pinned"
		}
		return fmt.Sprintf("%s (%.1f GB of its layers in %s host memory)", s, float64(b)/(1<<30), kind)
	}
	if es, ok := p.(encoderStreamer); ok {
		if err := es.StreamHostErr(); err != nil {
			return fmt.Sprintf("%s (from the mapped files: %v)", s, err)
		}
	}
	return s + " (from the mapped files)"
}

// deviceFreeBytes reports the device's free memory, when it can tell
// (CUDA); tests inject limits. LIGHT_DEVICE_FREE_GB stands in for it (any
// device), so a session can be made to start with both models resident on
// a card they do not fit and take the out-of-memory fallback.
var deviceFreeBytes = func(d device.Device) (int64, bool) {
	if gb, err := strconv.ParseFloat(os.Getenv("LIGHT_DEVICE_FREE_GB"), 64); err == nil && gb > 0 {
		return int64(gb * (1 << 30)), true
	}
	if !device.IsCUDA(d) {
		return 0, false
	}
	f, _, err := device.CUDAMemInfo(d.Ordinal())
	if err != nil {
		return 0, false
	}
	return int64(f), true
}

// planMargin is the device memory a plan leaves for activations, the VAE
// decode and the allocator.
const planMargin = 3 << 30

// pick sets a session's start (plan.auto) from the free device memory and
// the pipeline's footprint (pickResidency), printing its notice; it keeps
// the start when either is unknown (no CUDA device, unreadable headers).
func (plan *memPlan) pick(d device.Device, footprint func() (diffusion.PipelineSizes, error)) {
	if !plan.auto {
		return
	}
	free, ok := deviceFreeBytes(d)
	if !ok {
		return
	}
	sz, err := footprint()
	if err != nil {
		return
	}
	var note string
	if plan.start, note = pickResidency(free, sz); note != "" {
		fmt.Fprintln(plan.msg, note)
	}
}

// pickResidency is a FLUX.2 / FLUX 3 / Z-Image session's start from the free device memory:
// both models resident when they fit, else the transformer resident with
// the text encoder streamed when that fits (each prompt pays one upload
// of the encoder's layers instead of loading both models), else resident
// (the out-of-memory fallback takes over). It returns the notice to print
// ("" for resident).
func pickResidency(free int64, s diffusion.PipelineSizes) (diffusion.Residency, string) {
	gb := func(b int64) float64 { return float64(b) / (1 << 30) }
	if s.Encoder+s.Transformer+planMargin <= free {
		return diffusion.Resident, ""
	}
	if s.Transformer+s.StreamedEncoder()+planMargin <= free {
		return diffusion.StreamedEncoder, fmt.Sprintf("%.1f GB free on the device: the text encoder (%.1f GB) and transformer (%.1f GB) do not both fit with %.0f GB to work in; "+
			"keeping the transformer loaded and streaming the encoder's %d layers (%.1f GB uploaded per new prompt)",
			gb(free), gb(s.Encoder), gb(s.Transformer), gb(planMargin), s.EncoderLayers, gb(s.StreamedBytes()))
	}
	return diffusion.Resident, ""
}
