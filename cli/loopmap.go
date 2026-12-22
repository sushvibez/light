package cli

import (
	"bufio"
	"encoding/binary"
	"encoding/json"
	"flag"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"time"

	"github.com/sushvibez/light/engine"
	"github.com/sushvibez/light/models"
	"github.com/sushvibez/light/tensor"
)

func cmdLoopMap(args []string) error {
	fs := flag.NewFlagSet("loopmap", flag.ContinueOnError)
	dev := fs.String("device", "", "cpu, webgpu or gpu (default: CUDA when present, else cpu)")
	model := fs.String("model", "facebook/loopmap", "LoopMap weights: a repo or folder with model.safetensors (and config.json), or a .safetensors file (FAIR Noncommercial Research licence, gated)")
	out := fs.String("o", "loopmap", "output folder for cameras.json and points.ply (created if missing)")
	size := fs.Int("size", 512, "the longer image side the model sees, a multiple of 16")
	steps := fs.Int("steps", 32, "at most this many refinement passes")
	cutoff := fs.Float64("cutoff", 0.2, "stop once the latent change falls below this (0: run every pass)")
	stride := fs.Int("stride", 1, "write every n-th pixel per axis to points.ply")
	stretch := fs.Bool("stretch", false, "allow images whose aspect ratio differs from the first (stretched to its size)")
	fs.Usage = func() {
		fmt.Fprintln(os.Stderr, "usage: light loopmap [flags] <image> <image> [image ...]\n\nStructure from motion with LoopMap: camera poses, intrinsics and a coloured point cloud for\nviews of one scene, refined by running the model's aggregator again until its state settles.\nCameras are camera-to-world in OpenCV axes (x right, y down, z forward) relative to the first\nimage, intrinsics at the size the model sees.\n\nflags:")
		fs.PrintDefaults()
	}
	if err := parseFlags(fs, args); err != nil {
		return err
	}
	if fs.NArg() < 1 {
		fs.Usage()
		return fmt.Errorf("want at least one image")
	}
	if *size < 16 || *size%16 != 0 || *stride < 1 {
		return fmt.Errorf("-size must be a positive multiple of 16 and -stride at least 1")
	}
	d, err := engine.PickDevice(*dev)
	if err != nil {
		return err
	}
	// Load and resize every view to the first one's grid (load_image_sequence).
	var pix []float32
	var rgb [][]uint8
	H, W := 0, 0
	ratio := 0.0
	for _, p := range fs.Args() {
		img, err := engine.LoadImageUpright(p)
		if err != nil {
			return err
		}
		src, w, h := models.ImageRGB(img)
		if H == 0 {
			ratio = float64(w) / float64(h)
			H, W = models.LoopMapInferenceSize(h, w, *size, 16)
		} else if r := float64(w) / float64(h); !*stretch && math.Abs(r-ratio) > 0.01*math.Max(r, ratio) {
			return fmt.Errorf("%s differs in aspect ratio from the first image: crop them alike or pass -stretch", p)
		}
		px := models.ResizeRGB(src, w, h, W, H)
		rgb = append(rgb, px)
		for c := range 3 {
			for i := range H * W {
				pix = append(pix, float32(px[i*3+c])/255)
			}
		}
	}
	F := len(rgb)
	images, err := tensor.New(pix, []int{F, 3, H, W}, d)
	if err != nil {
		return err
	}
	path := *model
	if st, err := os.Stat(path); err != nil || st.IsDir() {
		if path, err = visionSnapshot(*model); err != nil {
			return err
		}
	}
	t0 := time.Now()
	m, err := models.LoadLoopMap(path, d)
	if err != nil {
		return err
	}
	fmt.Fprintf(os.Stderr, "loaded LoopMap in %.1f s on %v; %d views at %dx%d\n", time.Since(t0).Seconds(), d, F, W, H)
	t1 := time.Now()
	res, err := m.Run(images, models.LoopMapOptions{MaxSteps: *steps, Cutoff: *cutoff, Patience: 1,
		OnStep: func(step int, signal float64) {
			if math.IsNaN(signal) {
				fmt.Fprintf(os.Stderr, "pass %d (%.1f s)\n", step, time.Since(t1).Seconds())
			} else {
				fmt.Fprintf(os.Stderr, "pass %d: latent change %.4f (%.1f s)\n", step, signal, time.Since(t1).Seconds())
			}
		}})
	if err != nil {
		return err
	}
	if !res.Stopped {
		fmt.Fprintf(os.Stderr, "no stop within %d passes: using the last one\n", res.Steps)
	}
	c2w, K := models.LoopMapCameras(res.Pose, H, W, true)
	points := models.LoopMapPoints(c2w, K, res.Depth, H, W)
	if err := os.MkdirAll(*out, 0o755); err != nil {
		return err
	}
	type camera struct {
		Image         string      `json:"image"`
		CameraToWorld [][]float64 `json:"camera_to_world"`
		Intrinsics    [][]float64 `json:"intrinsics"`
		PoseEncoding  []float32   `json:"pose_encoding"`
	}
	doc := struct {
		Width           int       `json:"width"`
		Height          int       `json:"height"`
		RefinementSteps int       `json:"refinement_steps"`
		Stopped         bool      `json:"stopped"`
		Signals         []float64 `json:"signals"`
		Cameras         []camera  `json:"cameras"`
	}{Width: W, Height: H, RefinementSteps: res.StopStep, Stopped: res.Stopped, Signals: res.Signals}
	for f, p := range fs.Args() {
		c := camera{Image: p, PoseEncoding: res.Pose[f*9 : f*9+9]}
		for i := range 4 {
			c.CameraToWorld = append(c.CameraToWorld, c2w[f][i*4:i*4+4])
		}
		for i := range 3 {
			c.Intrinsics = append(c.Intrinsics, K[f][i*3:i*3+3])
		}
		doc.Cameras = append(doc.Cameras, c)
	}
	js, err := json.MarshalIndent(doc, "", " ")
	if err != nil {
		return err
	}
	camPath, plyPath := filepath.Join(*out, "cameras.json"), filepath.Join(*out, "points.ply")
	if err := os.WriteFile(camPath, js, 0o644); err != nil {
		return err
	}
	n, err := writeLoopMapPLY(plyPath, points, rgb, F, H, W, *stride)
	if err != nil {
		return err
	}
	fmt.Fprintf(os.Stderr, "%d passes in %.1f s; %d points\n", res.Steps, time.Since(t1).Seconds(), n)
	fmt.Println(camPath)
	fmt.Println(plyPath)
	return nil
}

// writeLoopMapPLY writes world points (F·H·W·3) with their pixels' colours
// as a binary PLY, every stride-th pixel per axis.
func writeLoopMapPLY(path string, points []float32, rgb [][]uint8, F, H, W, stride int) (int, error) {
	n := F * ((H + stride - 1) / stride) * ((W + stride - 1) / stride)
	f, err := os.Create(path)
	if err != nil {
		return 0, err
	}
	bw := bufio.NewWriter(f)
	fmt.Fprintf(bw, "ply\nformat binary_little_endian 1.0\nelement vertex %d\nproperty float x\nproperty float y\nproperty float z\nproperty uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n", n)
	var rec [15]byte
	for v := range F {
		for y := 0; y < H; y += stride {
			for x := 0; x < W; x += stride {
				i := (v*H+y)*W + x
				for c := range 3 {
					binary.LittleEndian.PutUint32(rec[c*4:], math.Float32bits(points[i*3+c]))
				}
				copy(rec[12:], rgb[v][(y*W+x)*3:(y*W+x)*3+3])
				bw.Write(rec[:])
			}
		}
	}
	if err := bw.Flush(); err != nil {
		f.Close()
		return 0, err
	}
	return n, f.Close()
}
