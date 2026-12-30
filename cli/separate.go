package cli

import (
	"bufio"
	"errors"
	"flag"
	"fmt"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"time"

	"github.com/sushvibez/light/audio"
	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/engine"
	"github.com/sushvibez/light/hub"
	"github.com/sushvibez/light/models"
)

const (
	deformerRepo    = "facebook/DeFormer"
	stemFissionRepo = "facebook/stem-fission"
)

// isStemFission tells whether model names Stem Fission: its Hub repo, or a
// folder holding a release encoder checkpoint.
func isStemFission(model string) bool {
	if strings.Contains(strings.ToLower(model), "stem-fission") {
		if st, err := os.Stat(model); err != nil || st.IsDir() {
			return true
		}
	}
	hits, _ := filepath.Glob(filepath.Join(model, "stem-fission-*-encoder-*.pt"))
	return len(hits) > 0
}

// stemFissionDir returns the folder holding variant's checkpoints for
// stems: model itself when it is a folder, else the Hub snapshot the
// files are downloaded to.
func stemFissionDir(model string, rel models.StemFissionRelease, stems []string) (string, error) {
	if st, err := os.Stat(model); err == nil && st.IsDir() {
		return model, nil
	}
	dir := ""
	for _, f := range rel.Files(stems) {
		p, err := hub.Download(model, "main", f)
		if err != nil {
			return "", err
		}
		dir = filepath.Dir(p)
	}
	return dir, nil
}

// deformerCheckpoint returns the checkpoint file: model itself when it is a
// file, ckpt inside it when it is a folder, else ckpt downloaded from the
// Hub repo model.
func deformerCheckpoint(model, ckpt string) (string, error) {
	if st, err := os.Stat(model); err == nil {
		if !st.IsDir() {
			return model, nil
		}
		return filepath.Join(model, ckpt), nil
	}
	return hub.Download(model, "main", ckpt)
}

// cmdSeparate splits songs into stems, written as 32-bit float WAVs to
// <out>/<song>/<stem>.wav at the input's rate and length: with DeFormer
// (the default) 12 instrument stems (drums, bass, vocals, piano,
// ac_guitar, e_guitar, wind, pitched_perc, keys, sitar, sfx, strings);
// with Stem Fission (-model facebook/stem-fission) vocals, drums, bass and
// other, or dry vocals and reverb (-variant dereverb-v1-Large).
func cmdSeparate(args []string) error {
	fs := flag.NewFlagSet("separate", flag.ContinueOnError)
	model := fs.String("model", deformerRepo, "facebook/DeFormer or facebook/stem-fission on the Hub, a local copy of either, or a DeFormer checkpoint file")
	ckpt := fs.String("ckpt", "deformer_paper_adv.pt", "DeFormer checkpoint in the release: deformer_paper.pt, deformer_paper_adv.pt, deformer_s.pt or deformer_m.pt")
	variant := fs.String("variant", "v1-Large", "Stem Fission model: v1-Large, v1-Small or dereverb-v1-Large (isolated vocals into vocals and reverb)")
	quality := fs.String("quality", "", "Stem Fission quality: medium, high or highest (default: medium for v1-Small, else highest)")
	out := fs.String("o", "separated", "output folder (one subfolder per input)")
	stems := fs.String("stems", "", "comma-separated subset of stems to write (default: all the model's)")
	overlap := fs.Float64("overlap", 0.5, "DeFormer: fraction of a 4 s window shared with the next one, in [0, 1)")
	dev := fs.String("device", "", "cpu or gpu (default: CUDA when present, else cpu)")
	if err := parseFlags(fs, args); err != nil {
		return err
	}
	if fs.NArg() == 0 {
		return errors.New("usage: light separate [-model facebook/DeFormer | facebook/stem-fission] [-o folder] <song.wav> [...]")
	}
	d, err := engine.PickDevice(*dev)
	if err != nil {
		return err
	}
	if isStemFission(*model) {
		var names []string
		if *stems != "" {
			names = strings.Split(*stems, ",")
		}
		return separateStemFission(*model, *variant, *quality, names, *out, d, fs.Args())
	}
	path, err := deformerCheckpoint(*model, *ckpt)
	if err != nil {
		return err
	}
	started := time.Now()
	m, err := models.LoadDeFormer(path, d)
	if err != nil {
		return err
	}
	names := m.Cfg.Sources
	if *stems != "" {
		names = strings.Split(*stems, ",")
		for _, n := range names {
			if !slices.Contains(m.Cfg.Sources, n) {
				return fmt.Errorf("separate: unknown stem %q (have %s)", n, strings.Join(m.Cfg.Sources, ", "))
			}
		}
	}
	fmt.Fprintf(os.Stderr, "loaded %s in %.1f s\n", filepath.Base(path), time.Since(started).Seconds())
	for _, in := range fs.Args() {
		chans, rate, err := audio.ReadWAVChannels(in)
		if err != nil {
			return fmt.Errorf("%s: %w", in, err)
		}
		t0 := time.Now()
		res, err := m.Separate(chans, rate, *overlap, func(done, total int) {
			fmt.Fprintf(os.Stderr, "\r%s: window %d / %d", filepath.Base(in), done, total)
		})
		fmt.Fprintln(os.Stderr)
		if err != nil {
			return fmt.Errorf("%s: %w", in, err)
		}
		dir := filepath.Join(*out, strings.TrimSuffix(filepath.Base(in), filepath.Ext(in)))
		if err := os.MkdirAll(dir, 0o755); err != nil {
			return err
		}
		for _, n := range names {
			if err := writeFloatWAV(filepath.Join(dir, n+".wav"), res[slices.Index(m.Cfg.Sources, n)], rate); err != nil {
				return err
			}
		}
		fmt.Printf("%s -> %s (%.1f s)\n", in, dir, time.Since(t0).Seconds())
	}
	return nil
}

// separateStemFission is cmdSeparate with a Stem Fission model.
func separateStemFission(model, variant, quality string, stems []string, out string, d device.Device, songs []string) error {
	rel, ok := models.StemFissionModels[variant]
	if !ok {
		return fmt.Errorf("separate: unknown Stem Fission variant %q (v1-Large, v1-Small, dereverb-v1-Large)", variant)
	}
	for _, n := range stems {
		if !slices.Contains(rel.Stems, n) {
			return fmt.Errorf("separate: unknown stem %q (have %s)", n, strings.Join(rel.Stems, ", "))
		}
	}
	dir, err := stemFissionDir(model, rel, stems)
	if err != nil {
		return err
	}
	started := time.Now()
	m, err := models.LoadStemFissionRelease(dir, rel, stems, quality, d)
	if err != nil {
		return err
	}
	fmt.Fprintf(os.Stderr, "loaded stem-fission %s in %.1f s (%d passes, %d chunks per sample)\n", variant, time.Since(started).Seconds(), m.Passes, m.Overlap)
	for _, in := range songs {
		chans, rate, err := audio.ReadWAVChannels(in)
		if err != nil {
			return fmt.Errorf("%s: %w", in, err)
		}
		t0 := time.Now()
		res, err := m.Separate(chans, rate, func(done, total int) {
			fmt.Fprintf(os.Stderr, "\r%s: chunk %d / %d", filepath.Base(in), done, total)
		})
		fmt.Fprintln(os.Stderr)
		if err != nil {
			return fmt.Errorf("%s: %w", in, err)
		}
		dir := filepath.Join(out, strings.TrimSuffix(filepath.Base(in), filepath.Ext(in)))
		if err := os.MkdirAll(dir, 0o755); err != nil {
			return err
		}
		for k, n := range m.Stems {
			if err := writeFloatWAV(filepath.Join(dir, n+".wav"), res[k], rate); err != nil {
				return err
			}
		}
		fmt.Printf("%s -> %s (%.1f s)\n", in, dir, time.Since(t0).Seconds())
	}
	return nil
}

func writeFloatWAV(path string, chans [][]float32, rate int) error {
	f, err := os.Create(path)
	if err != nil {
		return err
	}
	w := bufio.NewWriter(f)
	if err := audio.WriteWAVFloatChannels(w, chans, rate); err != nil {
		f.Close()
		return err
	}
	if err := w.Flush(); err != nil {
		f.Close()
		return err
	}
	return f.Close()
}
