package cli

import (
	"flag"
	"fmt"
	"os"
	"strings"
	"time"

	"github.com/sushvibez/light/audio"
	"github.com/sushvibez/light/models"
)

type neuttsReq struct {
	voice, lang, refAudio, refText string
	seed                           uint64
}

// cmdTTSNeuTTS speaks one text with NeuTTS Mini 1 (24 kHz): a stock voice,
// an .mtv voice file, or a voice cloned from -ref-audio and -ref-text.
func cmdTTSNeuTTS(fs *flag.FlagSet, repo, out string, r neuttsReq) error {
	text, interactive, err := ttsText(fs)
	if err != nil {
		return err
	}
	if interactive {
		return fmt.Errorf("NeuTTS Mini 1 has no interactive session yet: give the text")
	}
	t0 := time.Now()
	e, err := models.LoadNeuTTSMiniRepo(repo)
	if err != nil {
		return err
	}
	fmt.Fprintf(os.Stderr, "loaded NeuTTS Mini 1 (cpu) in %.1f s\n", time.Since(t0).Seconds())

	var voice *models.NeuTTSMiniVoice
	var transcript, lang string
	switch {
	case r.refAudio != "":
		lang = r.lang
		if lang == "" || lang == "auto" {
			lang = "en"
		}
		samples, rate, err := audio.ReadWAV(r.refAudio)
		if err != nil {
			return err
		}
		enc, err := models.LoadNeuTTSMiniRepoEncoder(repo)
		if err != nil {
			return err
		}
		transcript = models.NeuTTSMiniNormalise(r.refText, lang)
		t := time.Now()
		var warn uint32
		if voice, warn, err = e.MakeVoice(enc, samples, rate, transcript, lang); err != nil {
			return err
		}
		fmt.Fprintf(os.Stderr, "cloned the voice of %s (%d frames) in %.1f s%s\n", r.refAudio, voice.Frames, time.Since(t).Seconds(), neuttsWarnings(warn))
	case strings.HasSuffix(strings.ToLower(r.voice), ".mtv"):
		if r.refText == "" {
			return fmt.Errorf("a .mtv voice needs -ref-text: what its recording says")
		}
		if voice, err = models.ReadNeuTTSMiniVoice(r.voice); err != nil {
			return err
		}
		lang = r.lang
		if lang == "" || lang == "auto" {
			lang = "en"
		}
		transcript = models.NeuTTSMiniNormalise(r.refText, lang)
	default:
		name := r.voice
		if name == "" {
			name = "amelia"
		}
		p, sv, err := models.NeuTTSMiniStockVoiceFile(name)
		if err != nil {
			return err
		}
		if voice, err = models.ReadNeuTTSMiniVoice(p); err != nil {
			return err
		}
		lang = r.lang
		if lang == "" || lang == "auto" {
			lang = sv.Language
		}
		transcript = models.NeuTTSMiniNormalise(sv.Transcript, sv.Language)
	}
	lang = strings.ToLower(lang)
	if i := strings.IndexAny(lang, "-_"); i > 0 {
		lang = lang[:i]
	}
	ov, err := e.OpenVoice(voice, transcript)
	if err != nil {
		return err
	}
	t1 := time.Now()
	res, err := e.Synthesize(ov, models.NeuTTSMiniNormalise(text, lang), lang, r.seed)
	if err != nil {
		return err
	}
	if err := writeWAVAt(out, res.Samples, res.SampleRate); err != nil {
		return err
	}
	for _, w := range res.Words {
		fmt.Fprintf(os.Stderr, "  %6.2f %6.2f  %s\n", w.Start, w.End, w.Text)
	}
	if res.CutShort {
		fmt.Fprintln(os.Stderr, "note: the frame budget ran out before the end: split the text")
	}
	sec := float64(len(res.Samples)) / float64(res.SampleRate)
	el := time.Since(t1).Seconds()
	fmt.Fprintf(os.Stderr, "wrote %s: %.2f s of audio in %.2f s (%.2fx real time)\n", out, sec, el, sec/max(el, 1e-9))
	return nil
}

func neuttsWarnings(w uint32) string {
	names := []string{"short", "long", "noise at an edge", "timing", "transcript doesn't match", "noisy", "phone line", "echo"}
	var out []string
	for i, n := range names {
		if w&(1<<i) != 0 {
			out = append(out, n)
		}
	}
	if len(out) == 0 {
		return ""
	}
	return " (warnings: " + strings.Join(out, ", ") + ")"
}

func neuttsListVoices() error {
	vs, err := models.NeuTTSMiniStockVoices()
	if err != nil {
		return err
	}
	for _, v := range vs {
		fmt.Printf("%-10s %s  %s\n", v.Name, v.Language, v.Transcript)
	}
	return nil
}
