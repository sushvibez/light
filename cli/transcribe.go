package cli

import (
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"os"

	"light/engine"
	"light/models"
)

const transcribeUsage = `usage: light transcribe [flags] <file.wav> [file.wav ...]

Speech-to-text of WAV files (any rate, mono or mixed down) with:
  nvidia/parakeet-tdt-0.6b-v3   English and 25 European languages, punctuated
                                (also the parakeet-ctc / -rnnt checkpoints)
  IndicConformer                22 Indian languages: a folder converted from
                                ai4bharat/indic-conformer-600m-multilingual
                                with scripts/verify/convert_indicconformer.py;
                                -language is required, -decoder ctc or rnnt
  openai/whisper-*              Whisper (-language optional)
  Qwen/Qwen3-ASR-*-hf           Qwen3-ASR (-language, -prompt optional)

Examples:
  light transcribe clip.wav
  light transcribe -model ./indicconformer -language hi -decoder rnnt clip.wav

flags:`

func cmdTranscribe(args []string) error {
	fs := flag.NewFlagSet("transcribe", flag.ContinueOnError)
	model := fs.String("model", "nvidia/parakeet-tdt-0.6b-v3", "speech-to-text repo or folder (Parakeet, IndicConformer, Whisper, Qwen3-ASR)")
	lang := fs.String("language", "", "spoken language code (IndicConformer: required, e.g. hi, ta, bn; Whisper / Qwen3-ASR: optional)")
	decoder := fs.String("decoder", "ctc", "IndicConformer decoder: ctc or rnnt")
	prompt := fs.String("prompt", "", "Qwen3-ASR context / hotwords")
	dev := fs.String("device", "", "cpu, webgpu or gpu (default: CUDA when present, else cpu)")
	asJSON := fs.Bool("json", false, "write one JSON object per file (text, timings)")
	fs.Usage = func() {
		fmt.Fprintln(os.Stderr, transcribeUsage)
		fs.PrintDefaults()
	}
	if err := parseFlags(fs, args); err != nil {
		return err
	}
	files := fs.Args()
	if len(files) == 0 {
		fs.Usage()
		return errors.New("no WAV file to transcribe")
	}
	tr, err := engine.LoadTranscriber(engine.Spec{ID: *model, Repo: *model, Device: *dev})
	if err != nil {
		return err
	}
	fmt.Fprintf(os.Stderr, "%s loaded in %.1fs\n", tr.Describe(), tr.LoadTime.Seconds())
	opts := models.TranscribeOpts{Language: *lang, Decoder: *decoder, Prompt: *prompt}
	enc := json.NewEncoder(os.Stdout)
	for _, f := range files {
		res, err := tr.TranscribeWAV(f, opts)
		if err != nil {
			return fmt.Errorf("%s: %w", f, err)
		}
		if *asJSON {
			if err := enc.Encode(struct {
				File string `json:"file"`
				*engine.TranscribeResult
			}{f, res}); err != nil {
				return err
			}
			continue
		}
		if len(files) > 1 {
			fmt.Printf("%s: %s\n", f, res.Text)
		} else {
			fmt.Println(res.Text)
		}
		fmt.Fprintf(os.Stderr, "%.1fs of audio, %.1fx real time\n", res.AudioSec, res.RealTimeX)
	}
	return nil
}
