package models

import (
	"encoding/json"
	"math"
	"os"
	"path/filepath"
	"testing"
	"time"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/npy"
	"github.com/sushvibez/light/tensor"
)

const tvRaftTinyDir = "testdata/torchvision-raft-tiny"

// The reduced RAFT models of scripts/verify/ref_torchvision_raft.py
// (torchvision's own _raft builder: the large layout with a convex mask,
// the small one with bilinear upsampling) against torchvision's flow after
// the first and the last update.
func TestTorchvisionRAFTTinyMatchesTorchvision(t *testing.T) {
	for _, name := range []string{"large", "small"} {
		t.Run(name, func(t *testing.T) {
			var ref struct {
				Arch        string
				Iters, H, W int
			}
			raw, err := os.ReadFile(filepath.Join(tvRaftTinyDir, name+".json"))
			if err != nil {
				t.Fatal(err)
			}
			if err := json.Unmarshal(raw, &ref); err != nil {
				t.Fatal(err)
			}
			dev := device.CPU()
			m, err := LoadTorchvisionRAFT(ref.Arch, filepath.Join(tvRaftTinyDir, name+".pth"), dev)
			if err != nil {
				t.Fatal(err)
			}
			n := 3 * ref.H * ref.W
			x1, x2 := make([]float32, n), make([]float32, n)
			for i := range n {
				x1[i] = float32(math.Sin(0.7*float64(i)+0.3) * math.Cos(0.013*float64(i)))
			}
			for i := range n {
				c, y, x := i/(ref.H*ref.W), i/ref.W%ref.H, i%ref.W
				sy, sx := (y-3+ref.H)%ref.H, (x-5+ref.W)%ref.W
				x2[i] = x1[(c*ref.H+sy)*ref.W+sx] + float32(0.1*math.Cos(0.31*float64(i)))
			}
			t1, _ := tensor.New(x1, []int{1, 3, ref.H, ref.W}, dev)
			t2, _ := tensor.New(x2, []int{1, 3, ref.H, ref.W}, dev)
			t0 := time.Now()
			res, err := m.Forward(t1, t2, ref.Iters)
			if err != nil {
				t.Fatal(err)
			}
			t.Logf("%s (radius %d, hidden %d, %d GRUs): %d updates in %v", ref.Arch, m.Radius, m.Hidden, len(m.grus), ref.Iters, time.Since(t0).Round(time.Millisecond))
			for _, c := range []struct {
				file string
				got  []float32
			}{{"_flow1.npy", res.Flows[0]}, {"_flowN.npy", res.Flows[len(res.Flows)-1]}} {
				want, err := npy.ReadFile(filepath.Join(tvRaftTinyDir, name+c.file), dev)
				if err != nil {
					t.Fatal(err)
				}
				ws := tensor.MustSlice[float32](want)
				rel, epe := tvRelRMS(c.got, ws), raftEPE(c.got, ws)
				t.Logf("%s: rel RMS %.3g, mean end-point error %.3g px, max %.3g px", c.file, rel, epe[0], epe[1])
				if rel > 1e-5 {
					t.Errorf("%s: rel RMS %.3g", c.file, rel)
				}
			}
		})
	}
}

// raftEPE is the mean and max end-point error of two (B, 2, H, W) flows.
func raftEPE(got, want []float32) [2]float64 {
	n := len(want) / 2 // B = 1
	var s, mx float64
	for i := range n {
		dx, dy := float64(got[i]-want[i]), float64(got[n+i]-want[n+i])
		e := math.Sqrt(dx*dx + dy*dy)
		s += e
		mx = math.Max(mx, e)
	}
	return [2]float64{s / float64(n), mx}
}

// FlowToImage against torchvision.utils.flow_to_image.
func TestFlowToImageMatchesTorchvision(t *testing.T) {
	var ref struct {
		W, H int
		Flow []float32
		RGB  []int
	}
	raw, err := os.ReadFile(filepath.Join(tvRaftTinyDir, "colors.json"))
	if err != nil {
		t.Fatal(err)
	}
	if err := json.Unmarshal(raw, &ref); err != nil {
		t.Fatal(err)
	}
	img := FlowToImage(ref.Flow, ref.W, ref.H)
	n, off := ref.W*ref.H, 0
	for c := range 3 {
		for i := range n {
			if int(img.Pix[i*4+c]) != ref.RGB[c*n+i] {
				off++
			}
		}
	}
	t.Logf("%d of %d values differ", off, 3*n)
	if off > 0 {
		t.Errorf("%d of %d values differ", off, 3*n)
	}
}
