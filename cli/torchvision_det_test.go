package cli

import (
	"encoding/json"
	"github.com/sushvibez/light/internal/testfix"
	"github.com/sushvibez/light/internal/testtmp"
	"os"
	"path/filepath"
	"strconv"
	"testing"
)

// light detect on the tiny torchvision detectors (random weights, CPU):
// the JSON parses, has detections and Keypoint R-CNN's 17 named keypoints.
func TestDetectCommandTorchvisionTiny(t *testing.T) {
	testfix.Need(t)
	dir := testtmp.Dir(t)
	img := writeTestPNG(t, dir, "in.png", 90, 70)
	for _, arch := range []string{"ssd300_vgg16", "ssdlite320_mobilenet_v3_large", "keypointrcnn_resnet50_fpn",
		"fasterrcnn_mobilenet_v3_large_fpn", "fasterrcnn_mobilenet_v3_large_320_fpn", "maskrcnn_resnet50_fpn"} {
		var td = testfix.Path("../models/testdata/tv-det-tiny/")
		mb, err := os.ReadFile(td + arch + ".json")
		if err != nil {
			t.Fatal(err)
		}
		var meta struct {
			MinSize int `json:"min_size"`
			MaxSize int `json:"max_size"`
		}
		if err := json.Unmarshal(mb, &meta); err != nil {
			t.Fatal(err)
		}
		out := filepath.Join(dir, arch+".json")
		args := []string{"-device", "cpu", "-model", arch, "-weights", td + arch + ".safetensors", "-score", "0",
			"-min-size", strconv.Itoa(meta.MinSize), "-max-size", strconv.Itoa(meta.MaxSize), "-o", out, img}
		if err := cmdDetect(args); err != nil {
			t.Fatalf("%s: %v", arch, err)
		}
		b, err := os.ReadFile(out)
		if err != nil {
			t.Fatal(err)
		}
		var res struct {
			Detections []struct {
				Box       []float64 `json:"box"`
				Keypoints []struct {
					Name string `json:"name"`
				} `json:"keypoints"`
			} `json:"detections"`
		}
		if err := json.Unmarshal(b, &res); err != nil {
			t.Fatalf("%s: %v\n%s", arch, err, b)
		}
		if len(res.Detections) == 0 {
			t.Fatalf("%s: no detections at -score 0", arch)
		}
		kp := len(res.Detections[0].Keypoints)
		if want := map[bool]int{true: 17, false: 0}[arch == "keypointrcnn_resnet50_fpn"]; kp != want {
			t.Fatalf("%s: %d keypoints, want %d", arch, kp, want)
		}
		if kp > 0 && res.Detections[0].Keypoints[0].Name != "nose" {
			t.Fatalf("%s: first keypoint %q, want nose", arch, res.Detections[0].Keypoints[0].Name)
		}
		t.Logf("%s: %d detections", arch, len(res.Detections))
	}
}
