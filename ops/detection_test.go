package ops_test

import (
	"encoding/json"
	"fmt"
	"github.com/sushvibez/light/internal/testfix"
	"math"
	"os"
	"slices"
	"testing"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/ops"
	"github.com/sushvibez/light/tensor"
)

// detectionRef is ops/testdata/detection_ops.json, written by
// scripts/verify/ref_detection_ops.py from torchvision (CPU, F32).
type detectionRef struct {
	Conv []struct {
		C, O, K, Stride, Pad, Dil, Groups int
		XShape                            []int `json:"x_shape"`
		YShape                            []int `json:"y_shape"`
		X, W, B, Y                        []float32
	}
	RoIAlign struct {
		XShape []int `json:"x_shape"`
		X      []float32
		Rois   []float32
		Cases  []struct {
			Aligned  bool
			Sampling int
			Scale    float32
			Out      []int
			Y        []float32
		}
	} `json:"roi_align"`
	MSRoI struct {
		Shapes     [][]int
		Feats      [][]float32
		Boxes      [][]float32
		ImageSizes [][]int `json:"image_sizes"`
		Scales     []float32
		Levels     []int
		Y          []float32
	} `json:"msroi"`
	NMS []struct {
		Boxes, Scores []float32
		IoU           float32
		Keep          []int
	}
	BNMS []struct {
		Boxes, Scores []float32
		Classes       []int
		IoU           float32
		Keep          []int
	}
	Decode []struct {
		Weights     []float32
		Ref, Rel, Y []float32
	}
	Anchors struct {
		Sizes, Ratios [][]float32
		Grids         [][]int
		Strides       [][]int
		Cell          [][]float32
		Anchors       []float32
	}
	Levels struct {
		Boxes  []float32
		Levels []int
	}
	Upsample []struct {
		In, Out []int
		Align   bool
		X, Y    []float32
	}
}

func loadDetectionRef(t *testing.T) *detectionRef {
	raw, err := os.ReadFile(testfix.Path("testdata/detection_ops.json"))
	if err != nil {
		t.Fatal(err)
	}
	var r detectionRef
	if err := json.Unmarshal(raw, &r); err != nil {
		t.Fatal(err)
	}
	return &r
}

func detDevices() []device.Device {
	devs := []device.Device{device.CPU()}
	if g, err := device.WebGPU(0); err == nil {
		devs = append(devs, g)
	}
	return devs
}

// relDiff is max |got − want| / max(1, max |want|).
func relDiff(t *testing.T, got, want []float32) float64 {
	t.Helper()
	if len(got) != len(want) {
		t.Fatalf("%d values, want %d", len(got), len(want))
	}
	scale, md := 1.0, 0.0
	for i := range want {
		scale = math.Max(scale, math.Abs(float64(want[i])))
		md = math.Max(md, math.Abs(float64(got[i]-want[i])))
	}
	return md / scale
}

// hostF32 copies x to the host as contiguous F32 (casting 16-bit dtypes).
func hostF32(t *testing.T, x *tensor.Tensor) []float32 {
	t.Helper()
	h, err := x.To(device.CPU())
	if err == nil && h.DType() != dtype.F32 {
		h, err = ops.Cast(h, dtype.F32)
	}
	if err == nil {
		h, err = h.Contiguous()
	}
	if err != nil {
		t.Fatal(err)
	}
	return tensor.MustSlice[float32](h)
}

func TestConv2dDilatedMatchesTorch(t *testing.T) {
	testfix.Need(t)
	r := loadDetectionRef(t)
	for i, c := range r.Conv {
		for _, dev := range detDevices() {
			t.Run(fmt.Sprintf("%d_d%d_g%d_s%d/%v", i, c.Dil, c.Groups, c.Stride, dev), func(t *testing.T) {
				x, err := tensor.New(c.X, c.XShape, dev)
				if err != nil {
					t.Fatal(err)
				}
				w, err := tensor.New(c.W, []int{c.O, c.C / c.Groups, c.K, c.K}, dev)
				if err != nil {
					t.Fatal(err)
				}
				b, err := tensor.New(c.B, []int{c.O}, dev)
				if err != nil {
					t.Fatal(err)
				}
				y, err := ops.Conv2dDilated(x, w, b, [2]int{c.Stride, c.Stride}, [2]int{c.Pad, c.Pad}, [2]int{c.Dil, c.Dil}, c.Groups)
				if err != nil {
					t.Fatal(err)
				}
				if !slices.Equal(y.Shape().Dims(), c.YShape) {
					t.Fatalf("shape %v, want %v", y.Shape(), c.YShape)
				}
				d := relDiff(t, hostF32(t, y), c.Y)
				t.Logf("max rel diff %.3g", d)
				if d > 1e-5 {
					t.Errorf("differs by %.3g", d)
				}
			})
		}
	}
}

func TestRoIAlignMatchesTorchvision(t *testing.T) {
	testfix.Need(t)
	r := loadDetectionRef(t)
	ra := r.RoIAlign
	for _, dev := range detDevices() {
		x, err := tensor.New(ra.X, ra.XShape, dev)
		if err != nil {
			t.Fatal(err)
		}
		rois, err := tensor.New(ra.Rois, []int{len(ra.Rois) / 5, 5}, dev)
		if err != nil {
			t.Fatal(err)
		}
		for _, c := range ra.Cases {
			t.Run(fmt.Sprintf("aligned%v_s%d_x%g_%dx%d/%v", c.Aligned, c.Sampling, c.Scale, c.Out[0], c.Out[1], dev), func(t *testing.T) {
				y, err := ops.RoIAlign(x, rois, c.Out[0], c.Out[1], c.Scale, c.Sampling, c.Aligned)
				if err != nil {
					t.Fatal(err)
				}
				d := relDiff(t, hostF32(t, y), c.Y)
				t.Logf("max rel diff %.3g", d)
				if d > 1e-5 {
					t.Errorf("differs by %.3g", d)
				}
			})
		}
	}
}

func TestMultiScaleRoIAlignMatchesTorchvision(t *testing.T) {
	testfix.Need(t)
	m := loadDetectionRef(t).MSRoI
	var boxes []float32
	var batch []int
	for b, bs := range m.Boxes {
		boxes = append(boxes, bs...)
		for range len(bs) / 4 {
			batch = append(batch, b)
		}
	}
	if got := ops.LevelMapper(boxes, 2, 5); !slices.Equal(got, m.Levels) {
		t.Errorf("levels %v, want %v", got, m.Levels)
	}
	var scales []float32
	for _, s := range m.Shapes {
		scales = append(scales, ops.FeatureLevel(s[2], m.ImageSizes[0][0]))
	}
	if !slices.Equal(scales, m.Scales) {
		t.Errorf("scales %v, want %v", scales, m.Scales)
	}
	for _, dev := range detDevices() {
		t.Run(fmt.Sprint(dev), func(t *testing.T) {
			var feats []*tensor.Tensor
			for i, f := range m.Feats {
				x, err := tensor.New(f, m.Shapes[i], dev)
				if err != nil {
					t.Fatal(err)
				}
				feats = append(feats, x)
			}
			y, err := ops.MultiScaleRoIAlign(feats, scales, boxes, batch, 7, 2)
			if err != nil {
				t.Fatal(err)
			}
			d := relDiff(t, hostF32(t, y), m.Y)
			t.Logf("max rel diff %.3g", d)
			if d > 1e-5 {
				t.Errorf("differs by %.3g", d)
			}
		})
	}
}

func TestNMSMatchesTorchvision(t *testing.T) {
	testfix.Need(t)
	r := loadDetectionRef(t)
	for i, c := range r.NMS {
		if got := ops.NMS(c.Boxes, c.Scores, c.IoU); !slices.Equal(got, c.Keep) {
			t.Errorf("nms %d: kept %v, want %v", i, got, c.Keep)
		}
	}
	for i, c := range r.BNMS {
		if got := ops.BatchedNMS(c.Boxes, c.Scores, c.Classes, c.IoU); !slices.Equal(got, c.Keep) {
			t.Errorf("batched_nms %d (%d boxes): kept %d, want %d (%v...)", i, len(c.Scores), len(got), len(c.Keep), c.Keep[:min(8, len(c.Keep))])
		}
	}
}

func TestBoxCoderAnchorsMatchTorchvision(t *testing.T) {
	testfix.Need(t)
	r := loadDetectionRef(t)
	for i, c := range r.Decode {
		bc := ops.NewBoxCoder(c.Weights[0], c.Weights[1], c.Weights[2], c.Weights[3])
		d := relDiff(t, bc.Decode(c.Rel, c.Ref), c.Y)
		t.Logf("decode %d: max rel diff %.3g", i, d)
		if d > 1e-6 {
			t.Errorf("decode %d differs by %.3g", i, d)
		}
	}
	a := r.Anchors
	var all []float32
	for l := range a.Sizes {
		cell := ops.CellAnchors(a.Sizes[l], a.Ratios[l])
		if !slices.Equal(cell, a.Cell[l]) {
			t.Errorf("cell anchors %d: %v, want %v", l, cell, a.Cell[l])
		}
		all = append(all, ops.GridAnchors(cell, a.Grids[l][0], a.Grids[l][1], a.Strides[l][0], a.Strides[l][1])...)
	}
	if !slices.Equal(all, a.Anchors) {
		t.Errorf("anchors differ")
	}
	if got := ops.LevelMapper(r.Levels.Boxes, 2, 5); !slices.Equal(got, r.Levels.Levels) {
		t.Errorf("levels %v, want %v", got, r.Levels.Levels)
	}
}

// F.interpolate(mode="bilinear") as the segmentation heads call it.
func TestUpsampleBilinearMatchesTorch(t *testing.T) {
	testfix.Need(t)
	r := loadDetectionRef(t)
	for i, c := range r.Upsample {
		for _, dev := range detDevices() {
			t.Run(fmt.Sprintf("%d/%v", i, dev), func(t *testing.T) {
				x, err := tensor.New(c.X, []int{1, 2, c.In[0], c.In[1]}, dev)
				if err != nil {
					t.Fatal(err)
				}
				y, err := ops.UpsampleBilinear2d(x, c.Out[0], c.Out[1], c.Align)
				if err != nil {
					t.Fatal(err)
				}
				d := relDiff(t, hostF32(t, y), c.Y)
				t.Logf("max rel diff %.3g", d)
				if d > 1e-5 {
					t.Errorf("differs by %.3g", d)
				}
			})
		}
	}
}
