package models

import (
	"encoding/json"
	"image/png"
	"math"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/npy"
	"github.com/sushvibez/light/tensor"
)

// Real torchvision RAFT weights on CPU: LIGHT_TV_RAFT_REF is the output of
// scripts/verify/ref_torchvision_raft_real.py. Light's own preprocessing of
// the PNG frames must equal torchvision's; then the flow after the first
// and the last update, teacher-forced on torchvision's inputs, to 1e-4
// relative RMS, with the end-point error logged, and flow_to_image of
// Light's flow against torchvision's.
func TestTorchvisionRAFTRealMatchesTorchvision(t *testing.T) {
	rdir := os.Getenv("LIGHT_TV_RAFT_REF")
	if rdir == "" {
		t.Skip("set LIGHT_TV_RAFT_REF")
	}
	refs, err := filepath.Glob(filepath.Join(rdir, "*.json"))
	if err != nil || len(refs) == 0 {
		t.Fatalf("no *.json in %s", rdir)
	}
	for _, rp := range refs {
		var ref struct {
			Arch, File, Frame1, Frame2 string
			Iters                      int
		}
		raw, err := os.ReadFile(rp)
		if err != nil {
			t.Fatal(err)
		}
		if err := json.Unmarshal(raw, &ref); err != nil {
			t.Fatal(err)
		}
		name := strings.TrimSuffix(filepath.Base(rp), ".json")
		t.Run(name, func(t *testing.T) {
			dev := device.CPU()
			read := func(s string) *tensor.Tensor {
				x, err := npy.ReadFile(filepath.Join(rdir, name+s), dev)
				if err != nil {
					t.Fatal(err)
				}
				return x
			}
			m, err := LoadTorchvisionRAFT(ref.Arch, ref.File, dev)
			if err != nil {
				t.Fatal(err)
			}
			in1, in2 := read("_input1.npy"), read("_input2.npy")
			for i, p := range []string{ref.Frame1, ref.Frame2} {
				f, err := os.Open(p)
				if err != nil {
					t.Fatal(err)
				}
				img, err := png.Decode(f)
				f.Close()
				if err != nil {
					t.Fatal(err)
				}
				rgb, w, h := rgbBytes(img)
				x, err := TVFlowPreprocess(rgb, w, h, dev)
				if err != nil {
					t.Fatal(err)
				}
				want := []*tensor.Tensor{in1, in2}[i]
				if d := tvLogitsDiff(tensor.MustSlice[float32](x), tensor.MustSlice[float32](want)); d > 1e-6 {
					t.Errorf("frame %d preprocessed: max diff %.3g", i+1, d)
				}
			}
			t0 := time.Now()
			res, err := m.Forward(in1, in2, ref.Iters)
			if err != nil {
				t.Fatal(err)
			}
			t.Logf("%s (%s, radius %d): %d updates on %dx%d in %v", ref.Arch, m.Weights.Name, m.Radius, ref.Iters, res.W, res.H, time.Since(t0).Round(time.Millisecond))
			for _, c := range []struct {
				file string
				got  []float32
			}{{"_flow1.npy", res.Flows[0]}, {"_flowN.npy", res.Flows[len(res.Flows)-1]}} {
				ws := tensor.MustSlice[float32](read(c.file))
				rel, epe := tvRelRMS(c.got, ws), raftEPE(c.got, ws)
				var mag float64
				n := len(ws) / 2
				for i := range n {
					mag += math.Hypot(float64(ws[i]), float64(ws[n+i])) / float64(n)
				}
				t.Logf("%s: rel RMS %.3g, end-point error mean %.3g px, max %.3g px (torchvision's mean magnitude %.3g px)", c.file, rel, epe[0], epe[1], mag)
				if rel > 1e-4 {
					t.Errorf("%s: rel RMS %.3g", c.file, rel)
				}
			}
			img := FlowToImage(res.Flows[len(res.Flows)-1], res.W, res.H)
			want := tensor.MustSlice[float32](read("_image.npy"))
			n, off, md := res.W*res.H, 0, 0.0
			for c := range 3 {
				for i := range n {
					d := math.Abs(float64(img.Pix[i*4+c]) - float64(want[c*n+i]))
					if d > 0 {
						off++
					}
					md = math.Max(md, d)
				}
			}
			t.Logf("flow_to_image: %d of %d values differ, max %.0f levels", off, 3*n, md)
			if md > 2 {
				t.Errorf("flow_to_image differs by %.0f levels", md)
			}
		})
	}
}
