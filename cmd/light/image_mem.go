package main

import (
	"errors"
	"fmt"
	"io"

	"light/diffusion"
)

// residencyPipe is a two-model pipeline (text encoder, then transformer)
// whose memory residency can change after loading (diffusion.Residency).
type residencyPipe interface {
	SetResidency(diffusion.Residency) error
	Residency() diffusion.Residency
	HostCache() (bytes int64, pinned bool)
}

// memPlan is how light image holds a two-model pipeline.
type memPlan struct {
	start diffusion.Residency
	// auto: an out-of-memory error with both models resident (at load or
	// generating) switches to the host-cached swap mode, or failing that
	// to loading in turn, with one notice line (a session without an
	// explicit -keep-loaded).
	auto bool
	// swap: the host-cached mode is worth trying (a CUDA device).
	swap bool
	msg  io.Writer
}

// loadTwoModel loads a pipeline (load(true): nothing but the small parts;
// the models load per phase) as plan says, falling back on an
// out-of-memory error at load when plan.auto.
func loadTwoModel[P residencyPipe](plan memPlan, load func(inTurn bool) (P, error)) (P, error) {
	p, err := load(plan.start != diffusion.Resident)
	if err != nil {
		if plan.start != diffusion.Resident || !plan.auto || !isOOM(err) {
			return p, err
		}
		diffusion.ReleaseMemory() // whatever the failed load left
		if p, err = load(true); err != nil {
			return p, err
		}
		fmt.Fprintln(plan.msg, degrade(p, plan.swap))
		return p, nil
	}
	if plan.start == diffusion.HostCached {
		if err := p.SetResidency(diffusion.HostCached); err != nil {
			fmt.Fprintf(plan.msg, "host cache: %v; loading the text encoder and transformer in turn instead\n", err)
		}
	}
	return p, nil
}

// degrade moves a pipeline off the resident mode after an out-of-memory
// error, to the host-cached swap mode when swap and the host memory allow,
// else to loading in turn; it returns the notice to print.
func degrade(p residencyPipe, swap bool) string {
	const head = "out of memory with the text encoder and transformer both on the device: "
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
	if !plan.auto || p.Residency() != diffusion.Resident {
		return nil
	}
	return func() string {
		if p.Residency() != diffusion.Resident {
			return ""
		}
		return degrade(p, plan.swap)
	}
}
