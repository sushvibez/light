package diffusion

import (
	"fmt"
	"path/filepath"
	"regexp"
	"strconv"
	"strings"

	"github.com/sushvibez/light/hub"
	"github.com/sushvibez/light/models"
)

// Few-step sampling for MiniMax-H3: the sigma schedules its distilled
// adapters were published with, and which adapter uses which. A trajectory is
// always Euler steps with each stream on its own clock (video and audio share
// the unshifted grid and shift it by their own factor).

// MiniMaxH3Sampling is a denoising schedule.
type MiniMaxH3Sampling struct {
	// Name says where it comes from ("" for the base model's).
	Name string
	// Schedule is the unshifted grid over Forwards transformer evaluations:
	//   "uniform" (or ""): MiniMaxH3Scheduler's, linspace(1, 0);
	//   "simple": ComfyUI's simple scheduler, every (1000 / Forwards)-th of
	//     1000 training sigmas; the same grid when Forwards divides 1000;
	//   "pi": pi-H3's, from MaxT down to a last step FinalStep as long as
	//     the others (LakonLab's FlowEulerODEScheduler).
	Schedule string
	Forwards int
	// VideoShift / AudioShift are the sigma shifts (0: the pipeline's 12, 3).
	VideoShift, AudioShift float64
	MaxT, FinalStep        float64 // "pi"
	// Task is the checkpoint the adapter was trained for: "fl2va"
	// (transformer: text and keyframes), "ref2va" (transformer_ref) or "".
	Task string
	// AnyFlow: an AnyFlow 2.0 adapter, whose output heads are set for each
	// step (MiniMaxH3Transformer.SetAnyFlowStep).
	AnyFlow bool
	// RefShortEdge is the reference image size the adapter was trained
	// with (0: the checkpoint's, MiniMaxH3RefShortEdge).
	RefShortEdge int
}

// MiniMaxH3Schedules are the names Schedule takes.
var MiniMaxH3Schedules = []string{"uniform", "simple", "pi"}

func h3ShiftSigma(b, shift float32) float32 { return shift * b / (1 + (shift-1)*b) }

// Sigmas is the grid shifted by shift, Forwards + 1 values ending in 0.
func (s MiniMaxH3Sampling) Sigmas(shift float64) ([]float32, error) {
	n := s.Forwards
	if n < 1 {
		return nil, fmt.Errorf("minimax-h3: %d sampling steps", n)
	}
	var base []float32
	switch s.Schedule {
	case "", "uniform":
		return MiniMaxH3Sigmas(n+1, shift), nil
	case "simple":
		if n > 1000 {
			return nil, fmt.Errorf("minimax-h3: the simple schedule has at most 1000 steps, not %d", n)
		}
		for i := range n {
			base = append(base, float32(1000-int(float64(i)*(1000/float64(n))))/1000)
		}
	case "pi":
		if s.MaxT <= 0 || s.MaxT > 1 || s.FinalStep <= 0 {
			return nil, fmt.Errorf("minimax-h3: pi-H3 schedule from %g with a last step of %g", s.MaxT, s.FinalStep)
		}
		last := s.MaxT * s.FinalStep / (float64(n-1) + s.FinalStep) // np.linspace(MaxT, last, n)
		for i := range n {
			v := s.MaxT
			if i > 0 {
				v += float64(i) * ((last - s.MaxT) / float64(n-1))
			}
			if i > 0 && i == n-1 {
				v = last
			}
			base = append(base, float32(v))
		}
	default:
		return nil, fmt.Errorf("minimax-h3: schedule %q (one of %s)", s.Schedule, strings.Join(MiniMaxH3Schedules, ", "))
	}
	for i, b := range base {
		base[i] = h3ShiftSigma(b, float32(shift))
	}
	return append(base, 0), nil
}

var (
	reH3Pika = regexp.MustCompile(`pika_h3_flex_turbo_(\d+)step_.*?(fl2va|ref2va)`)
	reH3Pi   = regexp.MustCompile(`pi_h3_(1_5_)?(2|4)step_adapter`)
)

// MiniMaxH3LoRASampling is the schedule the publisher of the adapter at path
// runs it with, nil when it is not one of the few-step adapters known here.
// The files say little about themselves, so this goes by contents where they
// tell (the larryvrh metadata, pi-H3's replacement weights) and else by the
// published file or folder name.
func MiniMaxH3LoRASampling(path string, ad *models.MiniMaxH3LoRA) (*MiniMaxH3Sampling, error) {
	name := filepath.Base(path)
	label := filepath.Base(filepath.Dir(path)) + "/" + name
	switch {
	case ad.AnyFlow():
		// NVlabs/AnyFlow (Apache-2.0) H3-*/inference.yml and
		// H3FlowMapDiscreteScheduler: raw times 1 − i / (n − 1 + final scale),
		// then 0, shifted by 12 (video) and 3 (audio), no guidance. The file's
		// metadata (sfumato-ai's conversion) has the steps and the final scale;
		// the name says the checkpoint.
		n := 4
		if v, err := strconv.Atoi(ad.Meta["horizon_steps"]); err == nil && v > 0 {
			n = v
		}
		fs, err := strconv.ParseFloat(ad.Meta["horizon_final_step_scale"], 64)
		if err != nil || fs <= 0 {
			return nil, fmt.Errorf("an AnyFlow adapter without horizon_final_step_scale in its metadata: use sfumato-ai/AnyFlow2-H3-safetensors' files")
		}
		task, refSize := "", 0
		switch low := strings.ToLower(name); {
		case strings.Contains(low, "ref2va"):
			// MiniMaxH3AnyFlow2Ref2VAPipeline sets reference_image_short_edge
			// to 768 (diffusers' default is the checkpoint's 2048).
			task, refSize = "ref2va", 768
		case strings.Contains(low, "t2va"):
			task = "fl2va"
		default:
			return nil, fmt.Errorf("an AnyFlow adapter, but %s does not say whether it is for t2va or ref2va: keep its published name", name)
		}
		return &MiniMaxH3Sampling{Name: fmt.Sprintf("AnyFlow 2.0, %d steps", n), Schedule: "pi", Forwards: n, VideoShift: 12, AudioShift: 3,
			MaxT: 1, FinalStep: fs, Task: task, AnyFlow: true, RefShortEdge: refSize}, nil
	case ad.Pi():
		// Lakonik/pi-H3's card and LakonLab's demo/example_pih3_vae_pipeline.py
		// (Apache-2.0): shifts 12 / 3; 1.5 starts at 1 with a last step of 0.5,
		// 1.0 (their revisions of 2026-11-21) at 0.93 / 0.96 with 0.6.
		m := reH3Pi.FindStringSubmatch(label)
		if m == nil {
			return nil, fmt.Errorf("a pi-H3 adapter, but %s does not say which: keep its published folder or name (pi_h3_1_5_4step_adapter, pi_h3_2step_adapter, ...), which sets the schedule", label)
		}
		n, _ := strconv.Atoi(m[2])
		s := &MiniMaxH3Sampling{Name: fmt.Sprintf("pi-H3 1.5, %d steps", n), Schedule: "pi", Forwards: n, VideoShift: 12, AudioShift: 3,
			MaxT: 1, FinalStep: 0.5, Task: "fl2va"}
		if m[1] == "" {
			s.Name, s.MaxT, s.FinalStep = fmt.Sprintf("pi-H3 1.0, %d steps", n), 0.96, 0.6
			if n == 2 {
				s.MaxT = 0.93
			}
		}
		return s, nil
	case reH3Pika.MatchString(name):
		// The model card's "Usage": 2, 4 or 8 steps to match the file, euler
		// (first of the three samplers it lists) on simple, video shift 6 for
		// FL2VA and 12 for Ref2VA, audio 3.
		m := reH3Pika.FindStringSubmatch(name)
		n, _ := strconv.Atoi(m[1])
		s := &MiniMaxH3Sampling{Name: fmt.Sprintf("Pika H3 Flex Turbo, %d steps", n), Schedule: "simple", Forwards: n,
			VideoShift: 6, AudioShift: 3, Task: m[2]}
		if s.Task == "ref2va" {
			s.VideoShift = 12
		}
		return s, nil
	case strings.Contains(ad.Meta["application"], "lora_B @ lora_A") && ad.Meta["base_model"] == "MiniMax-H3":
		// generate.py (Apache-2.0): shift(1 - i / n) at 12 and 3, 4 steps; the
		// card recommends 6 to 8 for v4.
		s := &MiniMaxH3Sampling{Name: "MiniMax-H3 Turbo, 4 steps", Schedule: "uniform", Forwards: 4, VideoShift: 12, AudioShift: 3, Task: "fl2va"}
		if strings.Contains(name, "_v4_") {
			s.Name, s.Forwards = "MiniMax-H3 Turbo v4, 6 steps", 6
		}
		return s, nil
	}
	return nil, nil
}

// The pi-H3 base weights (19.4 MB; models.MiniMaxH3PiBase): the AdaLN-pruned
// checkpoint's timestep table and AdaLN biases as h3-ncnn-vulkan's model repo
// extracts them. The table and the biases of blocks 0 and 49 were compared
// byte for byte with multimodalart/MiniMax-H3-Pruned's.
const (
	h3PiBaseRepo = "nihui-szyl/h3-ncnn"
	h3PiBaseRev  = "61c41b418728c618d89d8626f706f0144a2c3c4c"
	h3PiBaseFile = "h3/transformer/pi-h3.safetensors"
)

// h3Adapters are a load's parsed adapters.
type h3Adapters struct {
	ads      []*models.MiniMaxH3LoRA
	scales   []float32
	base     *models.MiniMaxH3PiBase
	sampling *MiniMaxH3Sampling
}

func (a *h3Adapters) pi() bool { return a.base != nil }

// loadH3Adapters reads o's LoRAs and picks the schedule: a pi-H3 adapter's,
// else the first few-step one's.
func loadH3Adapters(o MiniMaxH3LoadOptions) (*h3Adapters, error) {
	r := &h3Adapters{}
	for _, l := range o.Loras {
		name := filepath.Base(l.Path)
		ad, err := models.LoadMiniMaxH3LoRA(l.Path)
		if err != nil {
			return nil, fmt.Errorf("lora %s: %w", name, err)
		}
		s, err := MiniMaxH3LoRASampling(l.Path, ad)
		if err != nil {
			return nil, fmt.Errorf("lora %s: %w", name, err)
		}
		// With Transformer given the checkpoint is the caller's: its task is
		// not known from here.
		if want := map[bool]string{false: "fl2va", true: "ref2va"}[o.Ref]; s != nil && o.Transformer == "" && s.Task != "" && s.Task != want {
			return nil, fmt.Errorf("lora %s: trained for the %s checkpoint, and this run is %s", name, s.Task, want)
		}
		if ad.Pi() {
			if o.Ref {
				return nil, fmt.Errorf("lora %s: pi-H3 adapters are for text and keyframes, not references", name)
			}
			if l.Scale != 1 {
				return nil, fmt.Errorf("lora %s: a pi-H3 adapter runs at strength 1 only", name)
			}
			p := o.PiBase
			if p == "" {
				if p, err = hub.Download(h3PiBaseRepo, h3PiBaseRev, h3PiBaseFile); err != nil {
					return nil, fmt.Errorf("lora %s: pi-H3 base weights: %w", name, err)
				}
			}
			if r.base, err = models.LoadMiniMaxH3PiBase(p); err != nil {
				return nil, fmt.Errorf("lora %s: %w", name, err)
			}
		}
		if s != nil && (r.sampling == nil || ad.Pi() || ad.AnyFlow()) {
			r.sampling = s
		}
		r.ads, r.scales = append(r.ads, ad), append(r.scales, l.Scale)
	}
	return r, nil
}

func (a *h3Adapters) apply(m *models.MiniMaxH3Transformer, ls []FluxLoRA) error {
	for i, ad := range a.ads {
		if err := m.ApplyLoRA(ad, a.scales[i], a.base); err != nil {
			return fmt.Errorf("lora %s: %w", filepath.Base(ls[i].Path), err)
		}
	}
	return nil
}
