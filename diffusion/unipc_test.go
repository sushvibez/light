package diffusion

import (
	"encoding/json"
	"math"
	"os"
	"path/filepath"
	"testing"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/internal/testtmp"
	"github.com/sushvibez/light/tensor"
)

// Flow UniPC against diffusers' UniPCMultistepScheduler (Wan's flow
// settings; order 2 at shifts 3 and 5 over 10 and 50 steps, order 3 with the
// corrector off for the first two steps) and the Wan repo's
// FlowUniPCMultistepScheduler (scripts/verify/ref_unipc.py): sigmas,
// timesteps and every sample of a toy-model trajectory, on the CPU and
// WebGPU.
func TestFlowUniPCMatchesDiffusers(t *testing.T) {
	raw, err := os.ReadFile("testdata/unipc.json")
	if err != nil {
		t.Fatal(err)
	}
	var ref struct {
		X0, D []float32
		Cases map[string]struct {
			Cfg struct {
				Shift   float64
				Order   int
				Solver  string
				Disable []int
				Wan     bool
				N       int
			}
			Sigmas    []float64
			Timesteps []int64
			Traj      [][]float32
		}
	}
	if err := json.Unmarshal(raw, &ref); err != nil {
		t.Fatal(err)
	}
	devs := []device.Device{device.CPU()}
	if g, err := device.WebGPU(0); err == nil {
		devs = append(devs, g)
	}
	for name, c := range ref.Cases {
		s := &FlowUniPC{NumTrainTimesteps: 1000, FlowShift: c.Cfg.Shift, SolverOrder: c.Cfg.Order, SolverType: c.Cfg.Solver,
			LowerOrderFinal: true, DisableCorrector: c.Cfg.Disable, WanSpacing: c.Cfg.Wan}
		s.SetTimesteps(c.Cfg.N)
		for i, w := range c.Sigmas {
			if float64(s.Sigmas[i]) != w {
				t.Fatalf("%s: sigma %d = %v, want %v", name, i, s.Sigmas[i], w)
			}
		}
		for i, w := range c.Timesteps {
			if s.Timesteps[i] != w {
				t.Fatalf("%s: timesteps %v, want %v", name, s.Timesteps, c.Timesteps)
			}
		}
		for _, dev := range devs {
			s.SetTimesteps(c.Cfg.N)
			x, err := tensor.New(ref.X0, []int{2, 32}, dev)
			if err != nil {
				t.Fatal(err)
			}
			md := 0.0
			for i, ts := range s.Timesteps {
				xc, _ := x.To(device.CPU())
				xs := tensor.MustSlice[float32](xc)
				k := float32(0.3 * float64(ts) / 1000)
				v := make([]float32, len(xs))
				for j, xv := range xs {
					v[j] = (xv - ref.D[j]) + k*xv*xv
				}
				vt, err := tensor.New(v, []int{2, 32}, dev)
				if err != nil {
					t.Fatal(err)
				}
				if x, err = s.Step(vt, x); err != nil {
					t.Fatal(err)
				}
				xc, _ = x.To(device.CPU())
				for j, g := range tensor.MustSlice[float32](xc) {
					md = math.Max(md, math.Abs(float64(g-c.Traj[i][j])))
				}
			}
			t.Logf("%s %v: max |light - reference| %.3g over %d steps", name, dev, md, c.Cfg.N)
			if md > 1e-6 {
				t.Errorf("%s %v: trajectory differs by %.3g", name, dev, md)
			}
		}
	}
}

// The Wan2.1 / Wan2.2 Diffusers scheduler_config.json parses to the
// settings above.
func TestLoadFlowUniPC(t *testing.T) {
	dir := testtmp.Dir(t)
	cfg := `{"_class_name": "UniPCMultistepScheduler", "beta_end": 0.02, "beta_schedule": "linear", "disable_corrector": [],
	"final_sigmas_type": "zero", "flow_shift": 5.0, "lower_order_final": true, "num_train_timesteps": 1000, "predict_x0": true,
	"prediction_type": "flow_prediction", "solver_order": 2, "solver_p": null, "solver_type": "bh2", "thresholding": false,
	"time_shift_type": "exponential", "timestep_spacing": "linspace", "use_dynamic_shifting": false, "use_flow_sigmas": true}`
	if err := os.WriteFile(filepath.Join(dir, "scheduler_config.json"), []byte(cfg), 0o644); err != nil {
		t.Fatal(err)
	}
	s, err := LoadFlowUniPC(dir)
	if err != nil {
		t.Fatal(err)
	}
	if s.FlowShift != 5 || s.SolverOrder != 2 || s.SolverType != "bh2" || !s.LowerOrderFinal || s.NumTrainTimesteps != 1000 {
		t.Fatalf("parsed %+v", s)
	}
}
