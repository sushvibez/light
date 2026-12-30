package cli

import (
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"os"

	"github.com/sushvibez/light/engine"
	"github.com/sushvibez/light/models"
)

const transcribeUsage = `usage: light transcribe [flags] <file.wav> [file.wav ...]

Speech-to-text of WAV files (any rate, mono or mixed down) with:
  nvidia/parakeet-tdt-0.6b-v3   English and 25 European languages, punctuated
                                (also the parakeet-ctc / -rnnt checkpoints)
  nvidia/canary-qwen-2.5b       English, punctuated: FastConformer encoder and
                                Qwen3-1.7B decoder (-prompt replaces the
                                user turn "Transcribe the following: <audio>")
  IndicConformer                22 Indian languages: a folder converted from
                                ai4bharat/indic-conformer-600m-multilingual
                                with scripts/verify/convert_indicconformer.py;
                                -language is required, -decoder ctc or rnnt
  openai/whisper-*              Whisper (-language optional)
  IndicWhisper                  AI4Bharat's Vistaar Whisper fine-tunes, one
                                per Indian language: an unzipped model folder
                                (pytorch_model.bin, vocab.json, merges.txt) or
                                a Hub mirror; give -language (hi, ta, ...; or
                                for Odia, which Whisper has no token for)
  Qwen/Qwen3-ASR-*-hf           Qwen3-ASR (-language, -prompt optional)
  CohereLabs/cohere-transcribe-2.0 (and -nano)
                                14 languages (ar de el en es fr it ja ko nl pl
                                pt vi zh; -language optional, detected when
                                absent), -mode verbatim or clean, -timestamps
                                for word times, -align "text" to time the
                                words of a given text
  kyutai/stt-1b-en_fr           Kyutai STT: streaming English and French
  kyutai/stt-2.6b-en            (0.5 s delay) or English (2.5 s delay),
                                punctuated, word times always; -stream
                                prints the text as it is decided, feeding
                                the file 80 ms at a time; -dtype f32 or q8
                                for the LM weights (default BF16)
  TelegramMessenger/TinyASR[/<pack>]
                                TinyASR: small Zipformer transducers (CPU),
                                one pack per language group (default
                                en-ru-uk; also en-es-it-pt, pl-cs-sk, fr-de,
                                ar, zh, ...: models/<pack>.tzf.gz, ~35 MB),
                                punctuated and cased, beam 4 (-decoder
                                greedy for greedy), -language picks the
                                pack's language (default its first),
                                -timestamps for word times; a local .tzf /
                                .tzf.gz file or float32 checkpoint folder
                                (checkpoints/float32/<pack>) works too

Examples:
  light transcribe clip.wav
  light transcribe -model ./indicconformer -language hi -decoder rnnt clip.wav
  light transcribe -model nvidia/canary-qwen-2.5b clip.wav
  light transcribe -model ./hindi_models/whisper-medium-hi_alldata_multigpu -language hi clip.wav
  light transcribe -model CohereLabs/cohere-transcribe-2.0-nano -mode clean -timestamps clip.wav
  light transcribe -model kyutai/stt-1b-en_fr -stream clip.wav
  light transcribe -model TelegramMessenger/TinyASR/en-es-it-pt -language es -timestamps clip.wav

flags:`

func cmdTranscribe(args []string) error {
	fs := flag.NewFlagSet("transcribe", flag.ContinueOnError)
	model := fs.String("model", "nvidia/parakeet-tdt-0.6b-v3", "speech-to-text repo or folder (Parakeet, Canary-Qwen, IndicConformer, Whisper, IndicWhisper, Qwen3-ASR, Cohere Transcribe 2, Kyutai STT, TelegramMessenger/TinyASR[/<pack>])")
	lang := fs.String("language", "", "spoken language code (IndicConformer: required, e.g. hi, ta, bn; Whisper / IndicWhisper / Qwen3-ASR: optional, none = no language token)")
	decoder := fs.String("decoder", "ctc", "IndicConformer decoder: ctc or rnnt; TinyASR: greedy (default beam 4)")
	prompt := fs.String("prompt", "", "Qwen3-ASR context / hotwords; Canary-Qwen user turn (holds <|audioplaceholder|>, else appended)")
	mode := fs.String("mode", "", "Cohere Transcribe 2 transcript: verbatim (default, keeps fillers and repetitions) or clean")
	alignText := fs.String("align", "", "Cohere Transcribe 2: time the words of this text (forced alignment, over the whole audio) instead of transcribing")
	maxTokens := fs.Int("max-tokens", 0, "most tokens to decode per chunk (0: the model's default)")
	words := fs.Bool("timestamps", false, "Cohere Transcribe 2, Kyutai STT, TinyASR: word start and end times")
	stream := fs.Bool("stream", false, "Kyutai STT: print the text as it is decided while the file is fed 80 ms at a time (and with -timestamps each word once timed)")
	dt := fs.String("dtype", "", "Cohere Transcribe 2, Canary-Qwen, Qwen3-ASR: f32 for F32 weights (default: the checkpoint's 16 bits); Kyutai STT: f32 or q8")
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
	tr, err := engine.LoadTranscriber(engine.Spec{ID: *model, Repo: *model, Device: *dev, DType: *dt})
	if err != nil {
		return err
	}
	fmt.Fprintf(os.Stderr, "%s loaded in %.1fs\n", tr.Describe(), tr.LoadTime.Seconds())
	opts := models.TranscribeOpts{Language: *lang, Decoder: *decoder, Prompt: *prompt, Mode: *mode, Words: *words, MaxTokens: *maxTokens, AlignText: *alignText}
	enc := json.NewEncoder(os.Stdout)
	for _, f := range files {
		if *stream {
			res, err := tr.StreamWAV(f, opts, func(u models.KyutaiSTTUpdate) {
				if *words {
					for _, w := range u.Words {
						fmt.Printf("\n[%7.2f %7.2f] %s", w.Start, w.End, w.Text)
					}
					return
				}
				fmt.Print(u.Text)
			})
			if err != nil {
				return fmt.Errorf("%s: %w", f, err)
			}
			fmt.Println()
			fmt.Fprintf(os.Stderr, "%.1fs of audio, %.1fx real time\n", res.AudioSec, res.RealTimeX)
			continue
		}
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
		for _, w := range res.Words {
			fmt.Printf("%7.2f %7.2f  %s\n", w.Start, w.End, w.Text)
		}
		fmt.Fprintf(os.Stderr, "%.1fs of audio, %.1fx real time\n", res.AudioSec, res.RealTimeX)
	}
	return nil
}
