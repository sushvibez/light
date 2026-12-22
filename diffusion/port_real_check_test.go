package diffusion

import (
	"fmt"
	"os"
	"strconv"

	"github.com/sushvibez/light/tensor"
)

// The real-weight port checks (Vidu S3, the try-on ports, TRELLIS.2,
// LTX-2.3: scripts/verify/ref_<model>_real.py, run together by
// scripts/verify/run_real_port_checks.sh) reuse imageReal
// (image_real_check_test.go): newImageReal reads the reference folder and
// skips without it or without CUDA, Step records Light's latents, Compare
// and CompareSteps report relative RMS, Finish writes light.json.
//
// A port whose reference runs in F32 (the try-on UNets released as F32
// .bin files, run in F32 by their own code) is held to the tighter F32
// bars below; BF16 runs keep realTol* (TF32-free F32 GEMMs on both sides
// still round differently, and a sampler carries that to the end).
const (
	portTolF32Embeds  = 1e-3 // conditioning (image / text encoders)
	portTolF32Step1   = 3e-3 // latents after the first step
	portTolF32Latents = 2e-2 // after the last step
	portTolF32Image   = 2e-2 // decoded pixels
)

// CompareStepsTol is CompareSteps with other bars for the first and the
// last step.
func (r *imageReal) CompareStepsTol(first, last float64) {
	r.t.Helper()
	n := len(r.marks)
	for i := range n {
		v, ok := r.steps[i]
		if !ok {
			continue
		}
		tol := 0.0
		switch i {
		case 0:
			tol = first
		case n - 1:
			tol = last
		}
		r.CompareF32(fmt.Sprintf("latents after step %d", i+1), v, nil, fmt.Sprintf("step%d", i), tol)
	}
}

// Ref returns the reference tensor key (nil when missing).
func (r *imageReal) Ref(key string) *tensor.Tensor { return r.ref[key] }

// RawInt reads an integer field of ref.json (def when missing).
func (r *imageReal) RawInt(key string, def int) int {
	if v, ok := r.raw[key].(float64); ok {
		return int(v)
	}
	return def
}

// RawFloat reads a number field of ref.json (def when missing).
func (r *imageReal) RawFloat(key string, def float64) float64 {
	if v, ok := r.raw[key].(float64); ok {
		return v
	}
	return def
}

// RawString reads a string field of ref.json ("" when missing).
func (r *imageReal) RawString(key string) string {
	s, _ := r.raw[key].(string)
	return s
}

// portEnvFloat reads a float environment variable (def when unset), for
// bars a run overrides (LIGHT_PORT_TOL_SCALE multiplies every bar).
func portEnvFloat(name string, def float64) float64 {
	if v, err := strconv.ParseFloat(os.Getenv(name), 64); err == nil {
		return v
	}
	return def
}

// portTol scales a bar by LIGHT_PORT_TOL_SCALE (default 1).
func portTol(tol float64) float64 { return tol * portEnvFloat("LIGHT_PORT_TOL_SCALE", 1) }
