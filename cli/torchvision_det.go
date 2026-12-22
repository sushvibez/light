package cli

import (
	"encoding/json"
	"flag"
	"fmt"
	"image"
	"image/color"
	"os"
	"path/filepath"
	"strings"
	"time"

	"github.com/sushvibez/light/engine"
	"github.com/sushvibez/light/models"
)

// tvDetJSON is light detect's output.
type tvDetJSON struct {
	Image      string        `json:"image"`
	Model      string        `json:"model"`
	Width      int           `json:"width"`
	Height     int           `json:"height"`
	Detections []tvDetObject `json:"detections"`
}

type tvDetObject struct {
	Label int        `json:"label"`
	Name  string     `json:"name"`
	Score float32    `json:"score"`
	Box   [4]float32 `json:"box"` // x1, y1, x2, y2 in image pixels
	Mask  string     `json:"mask,omitempty"`
	// Keypoint R-CNN: COCO's 17 person keypoints
	Keypoints []tvKeypoint `json:"keypoints,omitempty"`
}

type tvKeypoint struct {
	Name  string  `json:"name"`
	X     float32 `json:"x"`
	Y     float32 `json:"y"`
	Score float32 `json:"score"` // heatmap logit, as torchvision's keypoints_scores
}

// cmdDetect is object detection with torchvision's detectors.
func cmdDetect(args []string) error {
	fs := flag.NewFlagSet("detect", flag.ContinueOnError)
	dev := fs.String("device", "", "cpu, webgpu or gpu (default: CUDA when present, else cpu)")
	arch := fs.String("model", "fasterrcnn_resnet50_fpn_v2", "torchvision architecture (see -list)")
	weights := fs.String("weights", "", "its state_dict as torchvision downloads it (.pth or .safetensors)")
	score := fs.Float64("score", 0.5, "keep detections scoring at least this")
	out := fs.String("o", "", "output JSON (default: stdout)")
	maskDir := fs.String("masks", "", "folder for Mask R-CNN's masks as PNGs (default: next to the JSON, or the image)")
	thresh := fs.Float64("mask-threshold", 0.5, "mask probability above which a pixel is in the mask")
	minSize := fs.Int("min-size", 0, "the transform's min_size (0: the model's, 800; 320 for the 320 models; SSD ignores it)")
	maxSize := fs.Int("max-size", 0, "the transform's max_size (0: the model's, 1333)")
	list := fs.Bool("list", false, "list the architectures and their weights files, then exit")
	fs.Usage = func() {
		fmt.Fprintln(os.Stderr, "usage: light detect -model maskrcnn_resnet50_fpn -weights maskrcnn_resnet50_fpn_coco-bf2d0c1e.pth [flags] <image>\n\nObject detection with torchvision's COCO detectors (Faster R-CNN on ResNet-50 FPN v1 / v2 and\nMobileNet v3 FPN / 320 FPN, Mask R-CNN v1 / v2, Keypoint R-CNN, RetinaNet v1 / v2, FCOS, SSD300\nVGG16, SSDlite320 MobileNet v3) from the state_dict download.pytorch.org serves. Writes JSON:\neach detection's label, COCO name, score and box (x1, y1, x2, y2 in image pixels), and Keypoint\nR-CNN's 17 keypoints; Mask R-CNN's masks go next to it as black-and-white PNGs.\n\nflags:")
		fs.PrintDefaults()
	}
	if err := parseFlags(fs, args); err != nil {
		return err
	}
	if *list {
		for _, a := range models.TVDetArchs() {
			fmt.Printf("%-30s %s\n", a, models.TVDetWeightsFile(a))
		}
		return nil
	}
	if fs.NArg() != 1 || *weights == "" {
		fs.Usage()
		return fmt.Errorf("want -weights and an image")
	}
	in := fs.Arg(0)
	d, err := engine.PickDevice(*dev)
	if err != nil {
		return err
	}
	img, err := engine.LoadImage(in)
	if err != nil {
		return err
	}
	t0 := time.Now()
	m, err := models.LoadTorchvisionDetectionWith(*arch, *weights, d, models.TVDetOptions{MinSize: *minSize, MaxSize: *maxSize})
	if err != nil {
		return err
	}
	t1 := time.Now()
	dets, err := m.DetectImage(img)
	if err != nil {
		return err
	}
	b := img.Bounds()
	fmt.Fprintf(os.Stderr, "%s: loaded in %.1f s, detected in %.2f s on %v (%d above %.2f of %d)\n", *arch,
		t1.Sub(t0).Seconds(), time.Since(t1).Seconds(), d, countAbove(dets, *score), *score, len(dets))
	res := tvDetJSON{Image: in, Model: *arch, Width: b.Dx(), Height: b.Dy(), Detections: []tvDetObject{}}
	dir := *maskDir
	if dir == "" {
		dir = filepath.Dir(in)
		if *out != "" {
			dir = filepath.Dir(*out)
		}
	}
	stem := strings.TrimSuffix(filepath.Base(in), ext(in))
	for i, det := range dets {
		if float64(det.Score) < *score {
			continue
		}
		o := tvDetObject{Label: det.Label, Name: det.Name, Score: det.Score, Box: det.Box}
		for k, p := range det.Keypoints {
			kp := tvKeypoint{X: p[0], Y: p[1], Score: det.KeypointScores[k]}
			if k < len(m.Keypoints) {
				kp.Name = m.Keypoints[k]
			}
			o.Keypoints = append(o.Keypoints, kp)
		}
		if det.Mask != nil {
			g := image.NewGray(image.Rect(0, 0, b.Dx(), b.Dy()))
			for y := det.Mask.Y0; y < det.Mask.Y0+det.Mask.H; y++ {
				for x := det.Mask.X0; x < det.Mask.X0+det.Mask.W; x++ {
					if float64(det.Mask.At(x, y)) > *thresh {
						g.SetGray(x, y, color.Gray{Y: 255})
					}
				}
			}
			o.Mask = filepath.Join(dir, fmt.Sprintf("%s_mask_%d.png", stem, i))
			if err := writePNG(o.Mask, g); err != nil {
				return err
			}
		}
		res.Detections = append(res.Detections, o)
	}
	return writeJSON(*out, res)
}

func countAbove(dets []models.TVDetection, s float64) int {
	n := 0
	for _, d := range dets {
		if float64(d.Score) >= s {
			n++
		}
	}
	return n
}

// writeJSON writes v indented to path, or stdout when path is empty.
func writeJSON(path string, v any) error {
	raw, err := json.MarshalIndent(v, "", "  ")
	if err != nil {
		return err
	}
	raw = append(raw, '\n')
	if path == "" {
		_, err = os.Stdout.Write(raw)
		return err
	}
	return os.WriteFile(path, raw, 0o644)
}

// tvSegJSON is light segment's output for torchvision's semantic models.
type tvSegJSON struct {
	Image   string       `json:"image"`
	Model   string       `json:"model"`
	Width   int          `json:"width"`
	Height  int          `json:"height"`
	Map     string       `json:"map"`
	Classes []tvSegClass `json:"classes"`
}

type tvSegClass struct {
	Class    int     `json:"class"`
	Name     string  `json:"name"`
	Fraction float64 `json:"fraction"` // of the image's pixels
	Mask     string  `json:"mask"`
}

// segmentTorchvision is light segment -model <torchvision arch> -weights
// f.pth: per-pixel classes into a colour map PNG, one mask PNG per class
// present, and JSON.
func segmentTorchvision(arch, weights, dev, in, out string) error {
	d, err := engine.PickDevice(dev)
	if err != nil {
		return err
	}
	img, err := engine.LoadImage(in)
	if err != nil {
		return err
	}
	t0 := time.Now()
	m, err := models.LoadTorchvisionSegmentation(arch, weights, d)
	if err != nil {
		return err
	}
	t1 := time.Now()
	seg, err := m.Segment(img)
	if err != nil {
		return err
	}
	fmt.Fprintf(os.Stderr, "%s: loaded in %.1f s, segmented in %.2f s on %v\n", arch, t1.Sub(t0).Seconds(), time.Since(t1).Seconds(), d)
	stem := strings.TrimSuffix(in, ext(in))
	if out != "" {
		stem = strings.TrimSuffix(out, ext(out))
	}
	res := tvSegJSON{Image: in, Model: arch, Width: seg.W, Height: seg.H, Map: stem + "_classes.png", Classes: []tvSegClass{}}
	pal := image.NewRGBA(image.Rect(0, 0, seg.W, seg.H))
	counts := make([]int, m.Classes)
	for i, c := range seg.Classes {
		counts[c]++
		pal.Set(i%seg.W, i/seg.W, tvSegColour(c))
	}
	if err := writePNG(res.Map, pal); err != nil {
		return err
	}
	for c, n := range counts {
		if n == 0 {
			continue
		}
		name := fmt.Sprint(c)
		if c < len(m.Labels) {
			name = m.Labels[c]
		}
		g := image.NewGray(image.Rect(0, 0, seg.W, seg.H))
		for i, k := range seg.Classes {
			if k == c {
				g.SetGray(i%seg.W, i/seg.W, color.Gray{Y: 255})
			}
		}
		p := fmt.Sprintf("%s_class_%d.png", stem, c)
		if err := writePNG(p, g); err != nil {
			return err
		}
		res.Classes = append(res.Classes, tvSegClass{Class: c, Name: name, Fraction: float64(n) / float64(len(seg.Classes)), Mask: p})
	}
	return writeJSON(stem+".json", res)
}

// tvSegColour is the Pascal VOC colour map (bit-interleaved class index).
func tvSegColour(c int) color.RGBA {
	var r, g, b uint8
	for i := 0; i < 8; i++ {
		r |= uint8((c>>0)&1) << (7 - i)
		g |= uint8((c>>1)&1) << (7 - i)
		b |= uint8((c>>2)&1) << (7 - i)
		c >>= 3
	}
	return color.RGBA{r, g, b, 255}
}
