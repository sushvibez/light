package cli

import (
	"flag"
	"fmt"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"time"

	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/engine"
	"github.com/sushvibez/light/models"
	"github.com/sushvibez/light/tensor"
)

// The temporal upscaler (TecoGAN / FRVSR's frame-recurrent network) on
// light upscale: a folder of frames in, a folder of frames out.

var temporalWeightFiles = map[string]string{
	"tecogan-bd": "TecoGAN_BD_iter500000.pth", "tecogan-bi": "TecoGAN_BI_iter500000.pth",
	"frvsr-bd": "FRVSR_BD_iter400000.pth", "frvsr-bi": "FRVSR_BI_iter400000.pth",
}

func isTemporalUpscaler(model string) bool {
	_, ok := temporalWeightFiles[model]
	return ok
}

// parseConv16 reads -conv16: "" keeps F32 (use16 false), f16 or bf16 the
// dtype. dtype.F16 is the zero DType, so the dtype alone cannot say
// whether the flag was given.
func parseConv16(s string) (dtype.DType, bool, error) {
	switch s {
	case "":
		return dtype.F32, false, nil
	case "f16":
		return dtype.F16, true, nil
	case "bf16":
		return dtype.BF16, true, nil
	}
	return dtype.F32, false, fmt.Errorf("-conv16 %q: want f16 or bf16", s)
}

func runTemporalUpscale(fs *flag.FlagSet, model, weights, devName string, bench int, benchSize string, warmup int, conv16 string) error {
	dt16, use16, err := parseConv16(conv16)
	if err != nil {
		return err
	}
	if bench == 0 && fs.NArg() != 2 {
		fs.Usage()
		return fmt.Errorf("want a folder of frames and an output folder (or -bench N)")
	}
	path := weights
	if path == "" {
		path = temporalWeightFiles[model]
		if _, err := os.Stat(path); err != nil {
			return fmt.Errorf("no -weights and no %s here (light upscale -list says where each comes from)", path)
		}
	}
	d, err := engine.PickDevice(devName)
	if err != nil {
		return err
	}
	t0 := time.Now()
	u, err := models.LoadTemporalUpscaler(model, path, d)
	if err != nil {
		return err
	}
	if use16 {
		if err := u.SetConv16(dt16); err != nil {
			return err
		}
	}
	fmt.Fprintf(os.Stderr, "%s: x%d (%s), loaded in %.2f s on %v\n", model, u.Scale, u.Degradation, time.Since(t0).Seconds(), d)
	if bench > 0 {
		w, h, err := parseSize(benchSize)
		if err != nil {
			return err
		}
		x, err := randomFrame(3, h, w, 1, d)
		if err != nil {
			return err
		}
		desc := fmt.Sprintf("%s, %dx%d -> %dx%d, recurrent", model, w, h, w*u.Scale, h*u.Scale)
		return benchFrames(desc, d, bench, 2, func() (*tensor.Tensor, error) { return u.Next(x) })
	}
	entries, err := os.ReadDir(fs.Arg(0))
	if err != nil {
		return err
	}
	var frames []string
	for _, e := range entries {
		ext := strings.ToLower(filepath.Ext(e.Name()))
		if !e.IsDir() && (ext == ".png" || ext == ".jpg" || ext == ".jpeg") {
			frames = append(frames, e.Name())
		}
	}
	slices.Sort(frames)
	if len(frames) == 0 {
		return fmt.Errorf("%s: no PNG or JPEG frames", fs.Arg(0))
	}
	if err := os.MkdirAll(fs.Arg(1), 0o755); err != nil {
		return err
	}
	t1 := time.Now()
	order, warm := models.TemporalReflectPad(warmup, len(frames))
	for k, i := range order {
		name := frames[i]
		img, err := engine.LoadImage(filepath.Join(fs.Arg(0), name))
		if err != nil {
			return err
		}
		out, err := u.NextImage(img)
		if err != nil {
			return fmt.Errorf("%s: %w", name, err)
		}
		if k < warm {
			continue
		}
		dst := filepath.Join(fs.Arg(1), strings.TrimSuffix(name, filepath.Ext(name))+".png")
		if err := writePNG(dst, out); err != nil {
			return err
		}
	}
	fmt.Fprintf(os.Stderr, "%d frames (+%d warm-up) in %.2f s\n", len(frames), warm, time.Since(t1).Seconds())
	fmt.Println(fs.Arg(1))
	return nil
}
