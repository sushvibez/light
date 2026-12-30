package cli

import (
	"flag"
	"fmt"
	"os"
	"strings"
	"time"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/models"
)

// cmdTTSPhonon speaks one text with Phonon (gradium/phonon-31m-en, English,
// 24 kHz) into a WAV: voice is "" (the checkpoint's default voice), a name
// or id from gradium/phonon-voices, or a .safetensors voice file.
func cmdTTSPhonon(fs *flag.FlagSet, repo, out, voice string, seed uint64, greedy bool) error {
	text, interactive, err := ttsText(fs)
	if err != nil {
		return err
	}
	if interactive {
		return fmt.Errorf("Phonon has no interactive session yet: give the text")
	}
	t0 := time.Now()
	m, err := models.LoadPhonon(repo, device.CPU())
	if err != nil {
		return err
	}
	v, err := models.LoadPhononVoice(repo, voice)
	if err != nil {
		return err
	}
	fmt.Fprintf(os.Stderr, "loaded Phonon (cpu) in %.1f s\n", time.Since(t0).Seconds())
	t := time.Now()
	samples, err := m.Speak(text, v, models.PhononOptions{Seed: seed, Greedy: greedy})
	if err != nil {
		return err
	}
	el := time.Since(t).Seconds()
	secs := float64(len(samples)) / float64(m.SampleRate())
	if err := writeWAVAt(out, samples, m.SampleRate()); err != nil {
		return err
	}
	fmt.Printf("wrote %s (%.2f s of audio in %.1f s, %.1fx real time)\n", out, secs, el, secs/el)
	return nil
}

// phononListVoices prints gradium/phonon-voices' English voices.
func phononListVoices() error {
	vs, err := models.PhononVoices()
	if err != nil {
		return err
	}
	fmt.Println("default  (the checkpoint's own voice)")
	for _, v := range vs {
		if !strings.HasPrefix(v.Language, "en") && v.Language != "" {
			continue
		}
		fmt.Printf("%-12s %-8s %-6s %s\n", v.Name, v.Locale, v.Gender, v.Description)
	}
	return nil
}
