package cli

import (
	"flag"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"strconv"
	"strings"

	"github.com/sushvibez/light/engine"
	"github.com/sushvibez/light/models"
)

const motionUsage = `usage: light motion -weights <dir> [flags] <clip.bvh | clip.csv>

Fills a gap in a motion clip with MotionBricks (NVIDIA, real-time motion
in-betweening). The four frames ending at -from are the context, the frames
starting at -to (1 to 4 of them, -targets) the target; MotionBricks picks a
length (4 x tokens - 6 frames at 30 Hz, tokens from -tokens) and generates the
motion between them. The output is the clip up to -from, the generated frames,
then the clip from -to on (with -only, just the generated frames).

Input formats:
  SOMA human (.bvh): a BVH whose skeleton contains the 30 SOMA joints by name
    (Hips first; Spine1 Spine2 Chest Neck1 Neck2 Head Jaw LeftEye RightEye,
    Left/Right Shoulder Arm ForeArm Hand HandThumbEnd HandMiddleEnd,
    Left/Right Leg Shin Foot ToeBase); y up, facing +z; other joints keep their
    rest pose. Any channel order; positions in cm (rest skeleton taller than
    5 units) or m. Written back on the same hierarchy with ZYX channels.
  Unitree G1 (.csv): MotionBricks' robot CSV: Frame, root_translateX..Z (cm),
    root_rotateX..Z (extrinsic XYZ Euler, degrees), then the 29 joint angles
    (degrees) in MuJoCo order; z up. The file has no frame rate (-fps).

The input rate must be 30 Hz or a whole multiple of it (frames are then
subsampled, and the output is 30 Hz). The weights folder holds a rig's
pose / root / vqvae .safetensors with mean.npy and std.npy (nvidia/motionbricks
on Hugging Face, soma/ or g1/ subfolder, picked with -rig).

flags:`

// cmdMotion runs MotionBricks in-betweening on a BVH (SOMA) or CSV (G1) clip.
func cmdMotion(args []string) error {
	fs := flag.NewFlagSet("motion", flag.ContinueOnError)
	dev := fs.String("device", "", "cpu, webgpu or gpu (default: CUDA when present, else cpu)")
	weights := fs.String("weights", "", "MotionBricks folder (a rig's checkpoints, or one with soma/ and g1/ subfolders)")
	rig := fs.String("rig", "", "soma or g1 (default: from the input's extension)")
	from := fs.Int("from", -1, "last context frame of the input (default: frame 3)")
	to := fs.Int("to", -1, "first target frame of the input (default: the last frame)")
	targets := fs.Int("targets", 1, "target frames given to the model, 1 to 4")
	tokens := fs.String("tokens", "8-14", "token counts the model may choose, e.g. 8-14 or 6,10,16 (frames = 4 x tokens - 6)")
	heading := fs.String("heading", "", "ground direction the model works in: x,z for SOMA, x,y for G1 (default 1,0)")
	noCorr := fs.Bool("no-correction", false, "keep the predicted endpoints instead of matching the context and target poses")
	only := fs.Bool("only", false, "write only the generated frames")
	fps := fs.Float64("fps", 120, "frame rate of a G1 CSV (the file does not store it)")
	out := fs.String("o", "", "output .bvh (SOMA) or .csv (G1) (default: <input>-motion.<ext>)")
	fs.Usage = func() {
		fmt.Fprintln(os.Stderr, motionUsage)
		fs.PrintDefaults()
	}
	if err := parseFlags(fs, args); err != nil {
		return err
	}
	if fs.NArg() != 1 || *weights == "" {
		fs.Usage()
		return fmt.Errorf("want -weights and one clip")
	}
	in := fs.Arg(0)
	ext := strings.ToLower(filepath.Ext(in))
	if *rig == "" {
		*rig = map[string]string{".bvh": "soma", ".csv": "g1"}[ext]
	}
	if *rig != "soma" && *rig != "g1" {
		return fmt.Errorf("want a .bvh (SOMA) or .csv (G1) clip, or -rig soma|g1")
	}
	if *out == "" {
		*out = strings.TrimSuffix(in, filepath.Ext(in)) + "-motion" + ext
	}
	opt := models.MotionBricksOptions{NoCorrection: *noCorr}
	var err error
	if opt.TokenCounts, err = parseTokenCounts(*tokens); err != nil {
		return err
	}
	if *heading != "" {
		p := strings.Split(*heading, ",")
		if len(p) != 2 {
			return fmt.Errorf("-heading wants two numbers, x,z or x,y")
		}
		for i := range 2 {
			if opt.Heading[i], err = strconv.ParseFloat(strings.TrimSpace(p[i]), 64); err != nil {
				return fmt.Errorf("-heading: %w", err)
			}
		}
	}
	dir := *weights
	if st, err := os.Stat(filepath.Join(dir, *rig)); err == nil && st.IsDir() {
		dir = filepath.Join(dir, *rig)
	}
	d, err := engine.PickDevice(*dev)
	if err != nil {
		return err
	}
	m, err := models.LoadMotionBricks(dir, d)
	if err != nil {
		return err
	}
	if m.Cfg.Rig != *rig {
		return fmt.Errorf("%s holds a %s model, the clip wants %s", dir, m.Cfg.Rig, *rig)
	}

	// pick returns the subsampled frame indices and the context / target slots.
	pick := func(n int, rate float64) (idx []int, c0, t0 int, err error) {
		step := int(math.Round(rate / 30))
		if step < 1 || math.Abs(rate-30*float64(step)) > 0.01*rate {
			return nil, 0, 0, fmt.Errorf("input at %.3g Hz; want 30 Hz or a whole multiple", rate)
		}
		for i := 0; i < n; i += step {
			idx = append(idx, i)
		}
		f, t := *from, *to
		if f < 0 {
			f = 3 * step
		}
		if t < 0 {
			t = idx[len(idx)-1]
		}
		if f%step != 0 || t%step != 0 {
			return nil, 0, 0, fmt.Errorf("-from and -to must be multiples of %d at %.3g Hz", step, rate)
		}
		c0, t0 = f/step-3, t/step
		if c0 < 0 || t0+*targets > len(idx) || t0 <= c0+3 || *targets < 1 || *targets > 4 {
			return nil, 0, 0, fmt.Errorf("want 4 context frames up to -from, then %d target frames from -to, inside the %d frames", *targets, n)
		}
		return idx, c0, t0, nil
	}

	if *rig == "soma" {
		clip, err := readBVH(in)
		if err != nil {
			return err
		}
		scale := clip.autoScale()
		sk, jidx := clip.skeleton(scale)
		idx, c0, t0, err := pick(len(clip.frames), 1/clip.frameTime)
		if err != nil {
			return err
		}
		poses := make([]models.MotionBricksPose, len(idx))
		for i, f := range idx {
			poses[i] = clip.pose(f, scale, jidx)
		}
		gen, _, ntok, err := m.GenerateSOMA(sk, poses[c0:c0+4], poses[t0:t0+*targets], opt)
		if err != nil {
			return err
		}
		res := splice(poses, gen, c0+3, t0, *only)
		if err := writeBVH(*out, clip, jidx, res, scale, 30); err != nil {
			return err
		}
		fmt.Fprintf(os.Stderr, "%d tokens: %d generated frames, %d frames in %s\n", ntok, len(gen), len(res), *out)
		return nil
	}
	clip, err := readG1CSV(in)
	if err != nil {
		return err
	}
	idx, c0, t0, err := pick(len(clip.frames), *fps)
	if err != nil {
		return err
	}
	frames := make([][]float32, len(idx))
	for i, f := range idx {
		frames[i] = clip.frames[f]
	}
	gen, _, ntok, err := m.GenerateG1(frames[c0:c0+4], frames[t0:t0+*targets], opt)
	if err != nil {
		return err
	}
	res := splice(frames, gen, c0+3, t0, *only)
	if err := writeG1CSV(*out, clip.header, res); err != nil {
		return err
	}
	fmt.Fprintf(os.Stderr, "%d tokens: %d generated frames, %d frames at 30 Hz in %s\n", ntok, len(gen), len(res), *out)
	return nil
}

// splice joins clip[:last] (the generated motion starts at clip[last]),
// the generated frames and clip[first:] (it ends at clip[first]).
func splice[T any](clip, gen []T, last, first int, only bool) []T {
	if only || len(gen) < 2 {
		return gen
	}
	r := append([]T(nil), clip[:last]...)
	r = append(r, gen...)
	return append(r, clip[first+1:]...)
}

func parseTokenCounts(s string) ([]int, error) {
	var r []int
	for _, part := range strings.Split(s, ",") {
		lo, hi, rng := strings.Cut(strings.TrimSpace(part), "-")
		a, err := strconv.Atoi(lo)
		if err != nil {
			return nil, fmt.Errorf("-tokens %q: %w", s, err)
		}
		b := a
		if rng {
			if b, err = strconv.Atoi(hi); err != nil {
				return nil, fmt.Errorf("-tokens %q: %w", s, err)
			}
		}
		for c := a; c <= b; c++ {
			r = append(r, c)
		}
	}
	return r, nil
}
