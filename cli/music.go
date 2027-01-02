package cli

import (
	"encoding/binary"
	"errors"
	"flag"
	"fmt"
	"hash/fnv"
	"math/rand/v2"
	"os"
	"path/filepath"
	"runtime"
	"time"

	"github.com/sushvibez/light/audio"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/engine"
	"github.com/sushvibez/light/hub"
	"github.com/sushvibez/light/models"
	"github.com/sushvibez/light/tokenizer"
)

const aceMusicRepo = "ACE-Music/ACE-Music-V1-Flash"

// aceMusicFiles are the release files `light music` reads, by folder.
var aceMusicFiles = map[string][]string{
	"lm":      {"config.json", "model.safetensors", "tokenizer.json", "tokenizer_config.json", "loop/config.json", "loop/weights.safetensors"},
	"lm-fp8":  {"config.json", "model.safetensors", "tokenizer.json", "tokenizer_config.json", "loop/config.json", "loop/weights.safetensors"},
	"dit":     {"config.json", "weights.safetensors", "tokenizer/tokenizer.json", "tokenizer/tokenizer_config.json"},
	"decoder": {"config.json", "weights.safetensors"},
	"drafter": {"config.json", "model.safetensors"},
}

// aceMusicFolder returns a release folder (lm, dit or decoder): inside a
// local copy of the release, or downloaded from the Hub.
func aceMusicFolder(model, part string) (string, error) {
	if st, err := os.Stat(model); err == nil && st.IsDir() {
		return filepath.Join(model, part), nil
	}
	var dir string
	for _, f := range aceMusicFiles[part] {
		p, err := hub.Download(model, "main", part+"/"+f)
		if err != nil {
			return "", err
		}
		if f == "config.json" {
			dir = filepath.Dir(p)
		}
	}
	return dir, nil
}

// cmdMusic writes a song with ACE Music V1 Flash: the looped language model
// plans it and writes its music tokens, the DiT turns them into latents in
// the release's streaming windows of up to 30.72 s (or one pass over the
// whole song with -whole), and the decoder renders 48 kHz stereo.
func cmdMusic(args []string) error {
	fs := flag.NewFlagSet("music", flag.ContinueOnError)
	model := fs.String("model", aceMusicRepo, "the release on the Hub, or a local copy of it")
	lyrics := fs.String("lyrics", "", "the lyrics, with [verse] / [chorus] tags; empty for an instrumental")
	lyricsFile := fs.String("lyrics-file", "", "read the lyrics from this file")
	out := fs.String("o", "song.wav", "output WAV (48 kHz stereo)")
	duration := fs.Float64("duration", 0, "length in seconds (0: the model chooses, at least 30)")
	bpm := fs.String("bpm", "", "tempo (the model chooses when empty)")
	key := fs.String("key", "", `key, e.g. "F# minor"`)
	metre := fs.String("time-signature", "", "beats in a bar, e.g. 4")
	language := fs.String("language", "", "vocal language code, e.g. en")
	noScore := fs.Bool("no-score", false, "skip the ABC score the model writes before the music tokens")
	steps := fs.Int("steps", 16, "DiT solver intervals (midpoint: two network calls each)")
	seed := fs.Uint64("seed", 0, "seed (0: random)")
	dev := fs.String("device", "", "cpu or gpu (default: CUDA when present, else cpu)")
	f32 := fs.Bool("f32", false, "run in float32 instead of bfloat16")
	verbose := fs.Bool("v", false, "print the plan and the score")
	whole := fs.Bool("whole", false, "denoise the whole song in one pass instead of streaming windows")
	draft := fs.Bool("draft", false, "decode the plan and the score with the release's DSpark drafter (7 drafts a round)")
	lmVariant := fs.String("lm", "bf16", "language model weights: bf16 (lm/) or fp8 (the release's lm-fp8/: FP8 E4M3 weights with a scale a row, widened inside each matmul; about half the memory)")
	if err := parseFlags(fs, args); err != nil {
		return err
	}
	if fs.NArg() != 1 {
		return errors.New("usage: light music [flags] <caption>")
	}
	if *lyricsFile != "" {
		b, err := os.ReadFile(*lyricsFile)
		if err != nil {
			return err
		}
		*lyrics = string(b)
	}
	if *seed == 0 {
		*seed = rand.Uint64N(1 << 32)
	}
	d, err := engine.PickDevice(*dev)
	if err != nil {
		return err
	}
	act := dtype.BF16
	if *f32 {
		act = dtype.F32
	}
	started := time.Now()
	phase := musicPhaseTimer()

	lmPart := map[string]string{"bf16": "lm", "fp8": "lm-fp8"}[*lmVariant]
	if lmPart == "" {
		return fmt.Errorf("light music: -lm %q (bf16 or fp8)", *lmVariant)
	}
	lmDir, err := aceMusicFolder(*model, lmPart)
	if err != nil {
		return err
	}
	fmt.Fprintf(os.Stderr, "loading the language model …\n")
	lm, err := models.LoadAceMusicLM(lmDir, d, act, 0)
	if err != nil {
		return err
	}
	phase("load the language model")
	lmTok, err := tokenizer.Load(filepath.Join(lmDir, "tokenizer.json"))
	if err != nil {
		return err
	}
	req := models.AceMusicRequest{
		Caption: fs.Arg(0), Lyrics: *lyrics, Score: !*noScore, Duration: *duration,
		BPM: *bpm, KeyScale: *key, TimeSignature: *metre, Language: *language, Seed: *seed,
	}
	if *draft {
		dir, err := aceMusicFolder(*model, "drafter")
		if err != nil {
			return err
		}
		if req.Drafter, err = models.LoadAceMusicDrafter(dir, lm); err != nil {
			return err
		}
		req.Draft = map[string]int{"plan": 7, "abc": 7}
	}
	last := ""
	req.Progress = func(stage string, n int) {
		if stage != last || n%100 == 0 {
			fmt.Fprintf(os.Stderr, "\r%s: %d tokens   ", stage, n)
			last = stage
		}
	}
	song, err := lm.Compose(lmTok, req)
	fmt.Fprintln(os.Stderr)
	if err != nil {
		return err
	}
	phase("language model")
	if *verbose {
		fmt.Fprintln(os.Stderr, song.PlanText)
		if song.Score != "" {
			fmt.Fprintln(os.Stderr, song.Score)
		}
	}
	c := song.Condition
	fmt.Fprintf(os.Stderr, "plan: %.0f s, %s bpm, %s, %s/4, language %s; %d music tokens (%.1f s)\n",
		c.DurationSeconds, orNA(c.BPM), orNA(c.KeyScale), orNA(c.TimeSignature), models.AceMusicDiTLanguage(c.VocalLanguage, c.Lyrics, c.FallbackLanguage),
		len(song.MusicTokens), float64(len(song.MusicTokens))/models.AceMusicFrameRate)
	lm, req.Drafter = nil, nil
	runtime.GC()

	ditDir, err := aceMusicFolder(*model, "dit")
	if err != nil {
		return err
	}
	fmt.Fprintf(os.Stderr, "loading the DiT …\n")
	dit, err := models.LoadAceMusicDiT(ditDir, d, act)
	if err != nil {
		return err
	}
	phase("load the DiT")
	ditTok, err := tokenizer.Load(filepath.Join(ditDir, "tokenizer", "tokenizer.json"))
	if err != nil {
		return err
	}
	prompt, lyric, err := dit.EncodeCondition(ditTok, c)
	if err != nil {
		return err
	}
	phase("DiT text encoders")
	var latent []float32
	var windows []models.AceMusicStreamWindow
	if *whole {
		s := *seed
		if latent, err = dit.Generate(song.MusicTokens, prompt, lyric, models.AceMusicGenerateOptions{Steps: *steps, Seed: &s, FullContext: true}); err != nil {
			return err
		}
	} else {
		windows, _, err = dit.GenerateStream(song.MusicTokens, prompt, lyric, models.AceMusicStreamOptions{Steps: *steps, Seed: *seed},
			func(w models.AceMusicSpan) {
				fmt.Fprintf(os.Stderr, "DiT window %.2f-%.2f s\n", float64(w.Start)/models.AceMusicFrameRate, float64(w.End)/models.AceMusicFrameRate)
				phase(fmt.Sprintf("DiT up to frame %d", w.Start+w.Overlap)) // the window before this one
			})
		if err != nil {
			return err
		}
	}
	phase("DiT")
	dit = nil
	runtime.GC()

	decDir, err := aceMusicFolder(*model, "decoder")
	if err != nil {
		return err
	}
	fmt.Fprintf(os.Stderr, "decoding …\n")
	dec, err := models.LoadAceMusicDecoder(decDir, d)
	if err != nil {
		return err
	}
	phase("load the decoder")
	var pcm []float32
	if *whole {
		pcm, err = dec.Decode(latent, len(song.MusicTokens))
	} else {
		pcm, err = dec.DecodeStream(windows, 0, false)
	}
	if err != nil {
		return err
	}
	phase("decoder")
	if os.Getenv("LIGHT_TIMINGS") != "" {
		lat := latent
		if !*whole {
			lat = windows[len(windows)-1].Latent
		}
		fmt.Fprintf(os.Stderr, "timings: hashes: music tokens %016x, last latents %016x, audio %016x\n",
			musicHash(song.MusicTokens), musicHash(lat), musicHash(pcm))
	}
	left, right := make([]float32, len(pcm)/2), make([]float32, len(pcm)/2)
	for i := range left {
		left[i], right[i] = pcm[2*i], pcm[2*i+1]
	}
	f, err := os.Create(*out)
	if err != nil {
		return err
	}
	if err := audio.WriteWAV16Channels(f, [][]float32{left, right}, models.AceMusicSampleRate); err != nil {
		f.Close()
		return err
	}
	if err := f.Close(); err != nil {
		return err
	}
	fmt.Fprintf(os.Stderr, "wrote %s: %.1f s of audio in %s (seed %d)\n", *out,
		float64(len(left))/models.AceMusicSampleRate, time.Since(started).Round(time.Second), *seed)
	return nil
}

// musicPhaseTimer returns a function that, when LIGHT_TIMINGS is set,
// prints the time since its last call under a name (a profiling aid).
func musicPhaseTimer() func(string) {
	if os.Getenv("LIGHT_TIMINGS") == "" {
		return func(string) {}
	}
	last := time.Now()
	return func(name string) {
		now := time.Now()
		fmt.Fprintf(os.Stderr, "timings: %s: %.2f s\n", name, now.Sub(last).Seconds())
		last = now
	}
}

// musicHash is an FNV-1a hash of a slice's bytes, to tell runs apart.
func musicHash[T int64 | float32](v []T) uint64 {
	h := fnv.New64a()
	_ = binary.Write(h, binary.LittleEndian, v)
	return h.Sum64()
}

func orNA(s string) string {
	if s == "" {
		return "N/A"
	}
	return s
}
