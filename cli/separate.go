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
	"github.com/sushvibez/light/engine"
	"github.com/sushvibez/light/hub"
	"github.com/sushvibez/light/models"
)

const deformerRepo = "facebook/DeFormer"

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

// cmdSeparate splits songs into instrument stems with DeFormer: 12 stems
// (drums, bass, vocals, piano, ac_guitar, e_guitar, wind, pitched_perc,
// keys, sitar, sfx, strings), written as 32-bit float WAVs to
// <out>/<song>/<stem>.wav at the input's rate and length.
func cmdSeparate(args []string) error {
	fs := flag.NewFlagSet("separate", flag.ContinueOnError)
	model := fs.String("model", deformerRepo, "the release on the Hub, a local copy of it, or a checkpoint file")
	ckpt := fs.String("ckpt", "deformer_paper_adv.pt", "checkpoint in the release: deformer_paper.pt, deformer_paper_adv.pt, deformer_s.pt or deformer_m.pt")
	out := fs.String("o", "separated", "output folder (one subfolder per input)")
	stems := fs.String("stems", "", "comma-separated subset of stems to write (default: all 12)")
	overlap := fs.Float64("overlap", 0.5, "fraction of a 4 s window shared with the next one, in [0, 1)")
	dev := fs.String("device", "", "cpu or gpu (default: CUDA when present, else cpu)")
	if err := parseFlags(fs, args); err != nil {
		return err
	}
	if fs.NArg() == 0 {
		return errors.New("usage: light separate [-model facebook/DeFormer] [-o folder] <song.wav> [...]")
	}
	d, err := engine.PickDevice(*dev)
	if err != nil {
		return err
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
