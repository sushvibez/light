package cli

import (
	"encoding/binary"
	"flag"
	"fmt"
	"math"
	"os"
	"time"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/engine"
	"github.com/sushvibez/light/models"
	"github.com/sushvibez/light/npy"
	"github.com/sushvibez/light/tensor"
)

// cmdFlow is optical flow between two frames with torchvision's RAFT.
func cmdFlow(args []string) error {
	fs := flag.NewFlagSet("flow", flag.ContinueOnError)
	dev := fs.String("device", "", "cpu, webgpu or gpu (default: CUDA when present, else cpu)")
	arch := fs.String("model", "raft_large", "raft_large or raft_small")
	weights := fs.String("weights", "", "its state_dict as torchvision downloads it (.pth or .safetensors)")
	iters := fs.Int("iters", models.TVRAFTDefaultIters, "flow updates (RAFT.forward's default; torchvision's Sintel / KITTI evaluation uses 32)")
	out := fs.String("o", "flow.png", "flow visualisation PNG (torchvision.utils.flow_to_image)")
	npyOut := fs.String("npy", "", "also write the raw flow (2, H, W) float32 as .npy (x then y displacement, pixels)")
	floOut := fs.String("flo", "", "also write the raw flow as a Middlebury .flo file")
	list := fs.Bool("list", false, "list the architectures and their weights files, then exit")
	fs.Usage = func() {
		fmt.Fprintln(os.Stderr, "usage: light flow -model raft_large -weights raft_large_C_T_SKHT_V2-ff5fadd5.pth [flags] <frame1> <frame2>\n\nOptical flow from frame1 to frame2 with torchvision's RAFT (raft_large, raft_small) and the\nstate_dict download.pytorch.org serves (OpticalFlow preset: pixels to [-1, 1]). Sizes that are\nnot multiples of 8 are replicate-padded evenly and the flow cropped back; frames must be at\nleast 128 pixels on each side. Writes the flow as a colour image (hue: direction, saturation:\nmagnitude), optionally the raw flow as .npy or .flo.\n\nflags:")
		fs.PrintDefaults()
	}
	if err := parseFlags(fs, args); err != nil {
		return err
	}
	if *list {
		for _, a := range models.TVFlowArchs() {
			fmt.Println(a)
			for _, w := range models.TVFlowWeightsFor(a) {
				def := ""
				if w.Default {
					def = " (default)"
				}
				fmt.Printf("  %-16s %s%s\n", w.Name, w.File(), def)
			}
		}
		return nil
	}
	if fs.NArg() != 2 || *weights == "" {
		fs.Usage()
		return fmt.Errorf("want -weights and two frames")
	}
	d, err := engine.PickDevice(*dev)
	if err != nil {
		return err
	}
	a, err := engine.LoadImage(fs.Arg(0))
	if err != nil {
		return err
	}
	b, err := engine.LoadImage(fs.Arg(1))
	if err != nil {
		return err
	}
	t0 := time.Now()
	m, err := models.LoadTorchvisionRAFT(*arch, *weights, d)
	if err != nil {
		return err
	}
	t1 := time.Now()
	flow, w, h, err := m.FlowImages(a, b, *iters)
	if err != nil {
		return err
	}
	var mean, mx float64
	n := w * h
	for i := range n {
		e := math.Hypot(float64(flow[i]), float64(flow[n+i]))
		mean += e / float64(n)
		mx = math.Max(mx, e)
	}
	fmt.Fprintf(os.Stderr, "%s (%s, %d updates, %dx%d): loaded in %.1f s, flow in %.2f s on %v; mean %.2f px, max %.2f px\n",
		*arch, m.Weights.Name, *iters, w, h, t1.Sub(t0).Seconds(), time.Since(t1).Seconds(), d, mean, mx)
	if err := writePNG(*out, models.FlowToImage(flow, w, h)); err != nil {
		return err
	}
	if *npyOut != "" {
		t, err := tensor.New(flow, []int{2, h, w}, device.CPU())
		if err != nil {
			return err
		}
		if err := npy.WriteFile(*npyOut, t); err != nil {
			return err
		}
	}
	if *floOut != "" {
		if err := writeFlo(*floOut, flow, w, h); err != nil {
			return err
		}
	}
	return nil
}

// writeFlo writes a Middlebury .flo file: "PIEH", width, height, then (u, v)
// float32 pairs row by row, little-endian.
func writeFlo(path string, flow []float32, w, h int) error {
	buf := make([]byte, 0, 12+8*w*h)
	buf = append(buf, "PIEH"...)
	buf = binary.LittleEndian.AppendUint32(buf, uint32(w))
	buf = binary.LittleEndian.AppendUint32(buf, uint32(h))
	n := w * h
	for i := range n {
		buf = binary.LittleEndian.AppendUint32(buf, math.Float32bits(flow[i]))
		buf = binary.LittleEndian.AppendUint32(buf, math.Float32bits(flow[n+i]))
	}
	return os.WriteFile(path, buf, 0o644)
}
