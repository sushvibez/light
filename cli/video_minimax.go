package cli

import (
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"image"
	"io"
	"math"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"time"

	"github.com/sushvibez/light/audio"
	"github.com/sushvibez/light/convert"
	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/diffusion"
	"github.com/sushvibez/light/engine"
	"github.com/sushvibez/light/hub"
	"github.com/sushvibez/light/models"
	"github.com/sushvibez/light/tensor"
	"github.com/sushvibez/light/video"
)

type minimaxH3Flags struct {
	fs                          *flag.FlagSet
	dev, encDev, out, img, last *string
	tok                         *string
	width, height, frames       *int
	steps                       *int
	seed                        *uint64
	bf16, streamEnc             *bool
	tr, te                      *string
	fp8, nvfp4, nativeFP        *bool
	attn8                       *bool
	resident, slots             *int
	hostAdaLN                   *bool
	ffRows                      *int
	loras                       *stringList
	sched                       *string
	vshift, ashift              *float64
	refSize                     *int
	refs                        *stringList
	seconds                     *float64
	batch, batchSep             *string
	upscale, upscaler           *string
	upSteps                     *int
	upHFF                       *float64
}

func newMiniMaxH3Flags() *minimaxH3Flags {
	fs := flag.NewFlagSet("video", flag.ContinueOnError)
	f := &minimaxH3Flags{fs: fs, refs: &stringList{}, loras: &stringList{},
		dev:       fs.String("device", "", "cpu, webgpu or gpu (default: CUDA when present, else cpu)"),
		encDev:    fs.String("encoder-device", "", "Qwen3-VL-32B conditioner device (default: -device)"),
		out:       fs.String("o", "video.mp4", "output .mp4 / .mkv / .mov with the stereo soundtrack (ffmpeg on PATH); .avi or .gif get a .wav beside them"),
		img:       fs.String("image", "", "first keyframe (fl2va; sets the canvas aspect, stretched onto it)"),
		last:      fs.String("last-image", "", "last keyframe (fl2va; cover-cropped onto the canvas)"),
		tok:       fs.String("tokenizer", "", "tokenizer.json to use instead of the pipeline's tokenizer/"),
		width:     fs.Int("width", 0, "width in pixels, a multiple of 32 (default: 768 short edge, at most 768x1344 pixels, the keyframe's aspect or 16:9)"),
		height:    fs.Int("height", 0, "height in pixels, a multiple of 32"),
		frames:    fs.Int("frames", diffusion.MiniMaxH3MaxFrames, "frames at 24 fps, rounded up to 17n + 5; MiniMax-H3 makes 5 to 15 s: 124 (5.2 s) to 345 (14.4 s, the default: the longest clip). A longer clip takes proportionally more time and memory"),
		steps:     fs.Int("steps", 50, "sigma grid points, the terminal 0 included (steps - 1 transformer forwards); a few-step -lora sets its own count unless this is given"),
		seed:      fs.Uint64("seed", 0, "noise seed"),
		bf16:      fs.Bool("bf16", false, "BF16 weights (on CUDA: BF16 compute on tensor cores)"),
		streamEnc: fs.Bool("stream-encoder", false, "stream the conditioner's layers through the device (about two on it at a time; on CUDA it is chosen when they do not fit)"),
		tr:        fs.String("transformer", "", "folder, or org/repo/folder on the Hub, replacing the pipeline's transformer/ (e.g. an FP8 folder from scripts/verify/make_minimax_h3_fp8_real.py, kept at 8 bits)"),
		te:        fs.String("text-encoder", "", "folder, or org/repo/folder on the Hub, replacing the pipeline's text_encoder/, whose 66.7 GB are then not downloaded: an FP8 folder (light convert -component text-encoder MiniMaxAI/MiniMax-H3, about 27 GB) stays at 8 bits, with -stream-encoder too"),
		nvfp4:     fs.Bool("nvfp4", false, "use this pipeline's transformer converted to NVFP4 (light convert -format nvfp4), about half the FP8 one, and its FP8 text encoder; the 4-bit weights are widened to BF16 unless -native-fp"),
		nativeFP:  nativeFPFlag(fs),
		attn8:     fs.Bool("attn8", false, "CUDA with -bf16: the DiT's self-attention in 8 bits, SageAttention-style (INT8 q·kᵀ, F32 softmax, P·V in FP8 on RTX 40, Hopper and Blackwell, F16 on older GPUs) instead of BF16; not yet compared with BF16 attention on a real clip"),
		fp8:       fs.Bool("fp8", false, "use this pipeline's converted FP8 text encoder and transformer where the converted folders have them (light convert -list); -text-encoder and -transformer still win"),
		resident:  fs.Int("stream", -1, "stream the DiT blocks per step, keeping this many resident (-1: on CUDA as many as fit, all of them if they do; elsewhere all)"),
		slots:     fs.Int("stream-slots", 2, "with -stream: blocks in flight (one running, the next uploading)"),
		hostAdaLN: fs.Bool("host-adaln", false, "keep the blocks' AdaLN projections (~13B parameters) off the device: their rows for the whole schedule are computed once on the CPU and kept on disk for later runs (on CUDA without -stream it is chosen when the DiT does not fit)"),
		ffRows:    fs.Int("ff-rows", 0, "rows of the sequence the DiT's feed-forward runs at a time: less working memory, the same result up to rounding (0: sliced when the buffers would take over 1/8 of the GPU's memory; -1: never)"),
	}
	f.sched = fs.String("schedule", "", "sigma schedule: uniform (the model's), simple (ComfyUI's) or pi (pi-H3's) (default: the few-step -lora's, else uniform)")
	f.vshift = fs.Float64("video-shift", 0, "video sigma shift (0: the few-step -lora's, else 12)")
	f.ashift = fs.Float64("audio-shift", 0, "audio sigma shift (0: the few-step -lora's, else 3)")
	fs.Var(f.loras, "lora", "LoRA adapter for the DiT, <file.safetensors or Hub org/repo/file>[:strength] (default strength 1; repeatable); applied as a side path, whatever the weight format. A few-step adapter sets steps, schedule and shifts: larryvrh/MiniMax-H3-Turbo-Lora (4 or 6 steps), Pika-Labs/Pika-H3-Flex-Turbo-LoRA (2, 4, 8), Lakonik/pi-H3/pi_h3_1_5_4step_adapter/diffusion_pytorch_model.safetensors (2, 4; not the dwd ones), NVIDIA's AnyFlow 2.0 (Apache-2.0) as sfumato-ai/AnyFlow2-H3-safetensors/anyflow2_h3_t2va_33b_4step_bf16.safetensors or ..._ref2va_... with -ref (4 steps, no guidance). Pika and pi-H3 are under the MiniMax H3 Community License")
	fs.Var(f.refs, "ref", "ref2va reference, in the order the model reads them (repeatable): an image (subject / style / scene; up to 9) or a .wav (voice / music; up to 3, with at least one image); runs transformer_ref. With -batch, for every row without a ref of its own")
	f.upscale = fs.String("upscale", "", "upscale the latents before decoding with Steppe-H3-Video (H3 community licence): 2x (twice the width and height), fps (twice the frame rate, at least 22 frames) or 2x-fps; make the clip small and let this enlarge it")
	f.upscaler = fs.String("upscaler", "TensorForger/Steppe-H3-Video/steppe_h3_video_259M_4step.safetensors", "Steppe-H3-Video file, or Hub org/repo/file: the 4-step model, or ..._259M_base.safetensors (30 steps)")
	f.upSteps = fs.Int("upscale-steps", 0, "upscaler steps (0: 4 for the 4-step model, 30 for the base)")
	f.upHFF = fs.Float64("upscale-hff", -1, "upscaler sharpness target in [0, 1]; -1 lets the model decide")
	f.refSize = fs.Int("ref-size", 0, "short edge in pixels that -ref images are resized to, a multiple of 32 (0: 768 with AnyFlow's ref2va adapter, which it was trained at, else the checkpoint's 2048): smaller is faster and takes less memory, with less detail to follow. A 16:9 image adds about 14600 rows to the sequence at 2048, 3600 at 1024 and 2000 at 768; a 5 s clip at 1344x768 is 37700")
	f.seconds = fs.Float64("seconds", 0, "clip length in seconds, 5 to 15, in place of -frames: the nearest frame count the model takes (5 gives 124 frames, 10 gives 243, 15 gives 345)")
	f.batch = fs.String("batch", "", "make a clip for every row of this CSV file with one command (give the pipeline only). With a header row, the columns o (the clip's file), seed, width, height, frames, seconds, image, last-image and ref set those (left out or empty: the flags' values) and every other column is a part of the prompt, joined in column order with -batch-sep. Without a header row all columns are parts of the prompt. Clips without an o are numbered from -o: video_001.mp4, .... A row's ref holds its reference files separated by ; in the order the model reads them, in place of the -ref flags; every row of a file has references or none does")
	f.batchSep = fs.String("batch-sep", ", ", "with -batch: what joins a row's prompt columns")
	fs.Usage = func() {
		fmt.Fprintln(os.Stderr, "usage: light video [flags] <MiniMaxAI/MiniMax-H3 or folder> [prompt]\n       light video -batch clips.csv [flags] <MiniMaxAI/MiniMax-H3 or folder>\n\nText (and first / last keyframe) to video with a stereo soundtrack with\nMiniMax-H3 (t2va / fl2va; ref2va from image and audio references with\n-ref; video references and the hosted Context-IR / Regenerate-2K stages\nare not supported). Without a prompt, loads the pipeline once and reads\nprompts from stdin (an interactive session; /help lists its commands).\nMiniMax H3 Community\nLicense: not licensed for use in the EU, UK, South Korea or the US.\n\nflags:")
		fs.PrintDefaults()
	}
	return f
}

// isMiniMaxH3Video reports whether `light video` args name a MiniMax-H3
// pipeline (model_index.json's MiniMaxH3 class).
func isMiniMaxH3Video(args []string) bool {
	if describing != nil {
		return false
	}
	f := newMiniMaxH3Flags()
	f.fs.SetOutput(io.Discard)
	f.fs.Usage = func() {} // a probe: the usage text writes to os.Stderr itself
	if err := f.fs.Parse(args); err != nil || f.fs.NArg() < 1 {
		return false
	}
	return strings.HasPrefix(pipelineClassOf(f.fs.Arg(0)), "MiniMaxH3")
}

// pipelineClassOf is the class in repo's model_index.json ("" when there is
// none to read).
func pipelineClassOf(repo string) string {
	var raw []byte
	for _, name := range []string{"model_index.json", "modular_model_index.json"} { // modular pipelines (PAN 2) ship the second
		idx := filepath.Join(repo, name)
		if st, err := os.Stat(repo); err != nil || !st.IsDir() {
			if !strings.Contains(repo, "/") {
				return ""
			}
			p, err := hub.Download(repo, "main", name)
			if err != nil {
				continue
			}
			idx = p
		}
		if b, err := os.ReadFile(idx); err == nil {
			raw = b
			break
		}
	}
	if raw == nil {
		return ""
	}
	var m struct {
		Class string `json:"_class_name"`
	}
	if json.Unmarshal(raw, &m) != nil {
		return ""
	}
	return m.Class
}

const minimaxH3License = "MiniMax H3 Community License: not licensed for use in the EU, UK, South Korea or the US."

// cmdVideoMiniMaxH3 is `light video` for MiniMax-H3.
func cmdVideoMiniMaxH3(args []string) error {
	f := newMiniMaxH3Flags()
	if err := parseFlags(f.fs, args); err != nil {
		return err
	}
	if *f.batch != "" && f.fs.NArg() != 1 {
		return errors.New("with -batch: the pipeline repo only (the prompts are in the file)")
	}
	if *f.batch == "" && (f.fs.NArg() < 1 || f.fs.NArg() > 2) {
		f.fs.Usage()
		if f.fs.NArg() > 2 {
			return fmt.Errorf("got %d arguments: the pipeline and one prompt (quote the prompt with plain \" or ', not curly quotes)", f.fs.NArg())
		}
		return errors.New("need a pipeline repo (and a prompt, or none for an interactive session)")
	}
	repo, prompt := f.fs.Arg(0), f.fs.Arg(1) // "" with -batch and in a session
	interactive := *f.batch == "" && f.fs.NArg() == 1
	frames, err := h3Frames(*f.frames, *f.seconds)
	if err != nil {
		return err
	}
	var rows []h3Clip
	if *f.batch != "" {
		if rows, err = readH3Batch(*f.batch, *f.batchSep, frames, *f.seconds); err != nil {
			return fmt.Errorf("-batch: %w", err)
		}
	}
	d, err := engine.PickDevice(*f.dev)
	if err != nil {
		return err
	}
	ed := d
	if *f.encDev != "" {
		if ed, err = engine.PickDevice(*f.encDev); err != nil {
			return err
		}
	}
	var first, last image.Image
	if *f.img != "" {
		if first, err = engine.LoadImage(*f.img); err != nil {
			return err
		}
	}
	if *f.last != "" {
		if last, err = engine.LoadImage(*f.last); err != nil {
			return err
		}
	}
	withRefs := len(*f.refs) > 0
	if rows != nil {
		if withRefs, err = checkH3BatchRefs(rows, *f.refs, first != nil || last != nil); err != nil {
			return fmt.Errorf("-batch: %s: %w", *f.batch, err)
		}
		if withRefs && f.refShortEdge() < 32 {
			return fmt.Errorf("-ref-size %d: at least 32", *f.refSize)
		}
	}
	var refs []diffusion.MiniMaxH3Reference // the flags', for a single run and a session
	if rows == nil && withRefs {
		if refs, err = loadH3Refs(*f.refs); err != nil {
			return err
		}
		if first != nil || last != nil {
			return errors.New("-ref (ref2va) does not mix with -image / -last-image (fl2va)")
		}
		if err := printMiniMaxH3RefCost(refs, f.refShortEdge(), *f.width, *f.height, frames); err != nil {
			return err
		}
	}
	if *f.sched != "" && !slices.Contains(diffusion.MiniMaxH3Schedules, *f.sched) {
		return fmt.Errorf("-schedule %q: one of %s", *f.sched, strings.Join(diffusion.MiniMaxH3Schedules, ", "))
	}
	if *f.vshift < 0 || *f.ashift < 0 {
		return errors.New("-video-shift / -audio-shift: want a positive shift")
	}
	stepsSet := false
	f.fs.Visit(func(g *flag.Flag) { stepsSet = stepsSet || g.Name == "steps" })
	if stepsSet && *f.steps < 2 {
		return fmt.Errorf("-steps %d: at least 2 (one transformer forward)", *f.steps)
	}
	if pipelineClassOf(repo) == diffusion.MiniMaxH3ImageClass {
		return fmt.Errorf("%s makes images: use light image", repo)
	}
	for _, c := range []struct {
		flag string
		dst  *string
	}{{"-text-encoder", f.te}, {"-transformer", f.tr}} {
		if *c.dst == "" {
			continue
		}
		var err error
		if *c.dst, err = resolveFolder(*c.dst); err != nil {
			return fmt.Errorf("%s: %w", c.flag, err)
		}
	}
	if *f.fp8 || *f.nvfp4 {
		f.pickConverted(repo, withRefs)
	}
	useNativeFP(*f.nativeFP, d)
	if *f.attn8 || isFlagSet(f.fs, "attn8") { // else LIGHT_H3_ATTN8 decides
		models.SetMiniMaxH3Attention8(*f.attn8)
	}
	if models.MiniMaxH3Attention8() && !device.IsCUDA(d) {
		fmt.Fprintln(os.Stderr, "note: -attn8 is for CUDA; elsewhere the attention stays as it is")
	}
	// Without -bf16 the activations and the ops between the GEMMs run in F32:
	// several times slower, which hides what -native-fp gains.
	if device.IsCUDA(d) && !*f.bf16 && !isFlagSet(f.fs, "bf16") {
		switch {
		case *f.nativeFP:
			*f.bf16 = true
			fmt.Fprintln(os.Stderr, "-native-fp: BF16 compute (-bf16) as well; -bf16=false keeps F32")
		case *f.fp8 || *f.nvfp4:
			fmt.Fprintln(os.Stderr, "hint: add -bf16 for BF16 compute on the tensor cores; without it the activations stay F32 (several times slower)")
		}
	}
	fmt.Fprintln(os.Stderr, minimaxH3License)
	loras, err := parseLoRAs(*f.loras)
	if err != nil {
		return err
	}
	var up *models.SteppeH3
	var upOpt models.SteppeH3Options
	if *f.upscale != "" {
		switch *f.upscale {
		case "2x":
			upOpt.Spatial = true
		case "fps":
			upOpt.Temporal = true
		case "2x-fps", "fps-2x":
			upOpt.Spatial, upOpt.Temporal = true, true
		default:
			return fmt.Errorf("-upscale %q: want 2x, fps or 2x-fps", *f.upscale)
		}
		file, err := resolveLoRA(*f.upscaler)
		if err != nil {
			return fmt.Errorf("-upscaler: %w", err)
		}
		if up, err = models.LoadSteppeH3(file, d); err != nil {
			return err
		}
		if device.IsCUDA(d) { // Steppe's own default precision, on the tensor cores
			if err := up.Use16(); err != nil {
				return err
			}
		}
		upOpt.Steps, upOpt.HFF, upOpt.NegativeHFF, upOpt.Seed = *f.upSteps, *f.upHFF, -1, int64(*f.seed)
	}
	t0 := time.Now()
	p, err := diffusion.LoadMiniMaxH3(repo, d, diffusion.MiniMaxH3LoadOptions{Storage16: *f.bf16, Mixed16: *f.bf16,
		EncoderDevice: ed, StreamEncoder: *f.streamEnc, TokenizerJSON: *f.tok, Transformer: *f.tr, TextEncoder: *f.te, KeepFP8: true,
		StreamBlocks: *f.resident >= 0, Resident: max(*f.resident, 0), Slots: *f.slots, HostAdaLN: *f.hostAdaLN,
		FFRows: *f.ffRows, Loras: loras, Sequential: true, KeepTextEncoder: interactive || rows != nil, Ref: withRefs, FitDevice: true, // -stream still places the DiT; the text encoder is fitted either way
		AdaLNCache: diffusion.H3AdaLNCacheDir(), Notes: func(s string) { fmt.Fprintln(os.Stderr, s) }})
	if err != nil {
		return err
	}
	fmt.Fprintf(os.Stderr, "loaded in %s\n", time.Since(t0).Round(time.Millisecond))
	smp, err := f.sampling(p, stepsSet)
	if err != nil {
		return err
	}
	one := func(c h3Clip) error {
		t1 := time.Now()
		last := t1
		// One line per step with its time, so that a log read line by line
		// (light-remote, a file) shows the progress as it happens.
		onStep := func(i, n int) {
			now := time.Now()
			fmt.Fprintf(os.Stderr, "step %d/%d  %.1f s\n", i+1, n, now.Sub(last).Seconds())
			last = now
		}
		r, err := p.Generate(diffusion.MiniMaxH3Options{Prompt: c.prompt, Image: c.first, LastImage: c.last, Width: c.width,
			Height: c.height, Frames: c.frames, Sampling: smp, Seed: c.seed, References: c.refs, RefShortEdge: *f.refSize,
			OnStep: onStep, Upscaler: up, Upscale: upOpt})
		if err != nil {
			return err
		}
		fmt.Fprintf(os.Stderr, "generated %v frames + %.2f s of stereo audio in %s\n", r.Video.Dim(2),
			float64(r.Audio.Dim(1))/float64(r.SampleRate), time.Since(t1).Round(time.Millisecond))
		return writeMiniMaxH3(c.out, r)
	}
	flags := h3Clip{prompt: prompt, out: *f.out, first: first, last: last, width: *f.width, height: *f.height, frames: frames, seed: *f.seed, refs: refs}
	if interactive {
		// as light image's session: clips are numbered from -o, and without
		// -seed each one draws a new seed (printed)
		ses := &h3Session{clip: flags, base: *f.out, gen: one, msg: os.Stderr, randomSeed: !isFlagSet(f.fs, "seed")}
		ses.clip.image, ses.clip.lastImage = *f.img, *f.last
		return ses.run(videoStdin, true)
	}
	if rows == nil {
		return one(flags)
	}
	failed, n := 0, 0
	var shown string // the references and size the cost was last printed for
	for i, c := range rows {
		fmt.Fprintf(os.Stderr, "[%d/%d] %s\n", i+1, len(rows), c.prompt)
		err := func() (err error) {
			defer func() { // a clip that panics (out of memory in a kernel) does not end the batch
				if v := recover(); v != nil {
					err = fmt.Errorf("%v", v)
				}
			}()
			if c, err = c.over(flags, &n); err != nil {
				return err
			}
			if len(c.refFiles) > 0 {
				if c.refs, err = loadH3Refs(c.refFiles); err != nil {
					return err
				}
				if key := fmt.Sprintf("%q %dx%d %d", c.refFiles, c.width, c.height, c.frames); key != shown {
					if err := printMiniMaxH3RefCost(c.refs, f.refShortEdge(), c.width, c.height, c.frames); err != nil {
						return err
					}
					shown = key
				}
			}
			return one(c)
		}()
		diffusion.ReleaseMemory()
		if err != nil {
			failed++
			fmt.Fprintln(os.Stderr, "error:", err)
		}
	}
	if failed > 0 {
		return fmt.Errorf("%d of %d clips failed", failed, len(rows))
	}
	return nil
}

// splitH3Refs splits a row's ref cell at its semicolons.
func splitH3Refs(cell string) []string {
	var out []string
	for _, p := range strings.Split(cell, ";") {
		if p = strings.TrimSpace(p); p != "" {
			out = append(out, p)
		}
	}
	return out
}

func isWAV(path string) bool { return strings.EqualFold(filepath.Ext(path), ".wav") }

// checkH3BatchRefs gives the rows without references the -ref flags' and
// checks what can be checked before a model loads: that the files exist,
// their number (ref2va takes 1 to 9 images and up to 3 .wav), that no row
// has keyframes too (keyframes: the flags give one), and that every row has
// references or none does, since ref2va runs a transformer of its own. It
// reports whether the batch is ref2va.
func checkH3BatchRefs(rows []h3Clip, flagRefs []string, keyframes bool) (bool, error) {
	with, without := 0, 0 // the first row of each kind, from 1
	for i := range rows {
		c := &rows[i]
		if len(c.refFiles) == 0 {
			c.refFiles = flagRefs
		}
		if len(c.refFiles) == 0 {
			if without == 0 {
				without = i + 1
			}
			continue
		}
		if with == 0 {
			with = i + 1
		}
		bad := func(format string, args ...any) (bool, error) {
			return false, fmt.Errorf("row %d (prompt %q): %s", i+1, c.prompt, fmt.Sprintf(format, args...))
		}
		if keyframes || c.image != "" || c.lastImage != "" {
			return bad("references (ref2va) do not mix with first / last keyframes (fl2va)")
		}
		images, wavs := 0, 0
		for _, p := range c.refFiles {
			if !isFile(p) {
				return bad("no reference file %s", p)
			}
			if isWAV(p) {
				wavs++
			} else {
				images++
			}
		}
		if images < 1 || images > 9 || wavs > 3 {
			return bad("%d image and %d audio references: the model takes 1 to 9 images and up to 3 .wav files", images, wavs)
		}
	}
	if with > 0 && without > 0 {
		return false, fmt.Errorf("row %d (prompt %q) has no references and row %d has: they run different transformers, so split the file in two, or give -ref for the rows without", without, rows[without-1].prompt, with)
	}
	return with > 0, nil
}

// loadH3Refs reads reference files: a .wav is a voice or music (its first
// two channels, at the model's rate), anything else an image.
func loadH3Refs(paths []string) ([]diffusion.MiniMaxH3Reference, error) {
	var refs []diffusion.MiniMaxH3Reference
	for _, path := range paths {
		if isWAV(path) {
			ch, rate, err := audio.ReadWAVChannels(path)
			if err != nil {
				return nil, fmt.Errorf("-ref %s: %w", path, err)
			}
			if len(ch) > 2 {
				ch = ch[:2]
			}
			if rate != diffusion.MiniMaxH3SampleRate {
				for i := range ch {
					if ch[i], err = audio.Resample(ch[i], rate, diffusion.MiniMaxH3SampleRate); err != nil {
						return nil, err
					}
				}
				fmt.Fprintf(os.Stderr, "-ref %s: resampled %d -> %d Hz (Light's resampler, not torchaudio's)\n", path, rate, diffusion.MiniMaxH3SampleRate)
			}
			refs = append(refs, diffusion.MiniMaxH3Reference{Audio: ch, SampleRate: diffusion.MiniMaxH3SampleRate})
			continue
		}
		img, err := engine.LoadImage(path)
		if err != nil {
			return nil, fmt.Errorf("-ref %s: %w", path, err)
		}
		refs = append(refs, diffusion.MiniMaxH3Reference{Image: img})
	}
	return refs, nil
}

// refShortEdge is the size the reference images are resized to: -ref-size,
// or the one the adapter was trained at, or the checkpoint's.
func (f *minimaxH3Flags) refShortEdge() int {
	if *f.refSize != 0 {
		return *f.refSize
	}
	for _, l := range *f.loras {
		if low := strings.ToLower(l); strings.Contains(low, "anyflow") && strings.Contains(low, "ref2va") {
			return 768
		}
	}
	return diffusion.MiniMaxH3RefShortEdge
}

// h3Clip is one clip's settings: the flags' for a single run, a row's in a
// batch (zero values and "" there: the flags').
type h3Clip struct {
	prompt, out        string
	image, lastImage   string // a row's keyframe files
	first, last        image.Image
	refFiles           []string // a row's reference files
	refs               []diffusion.MiniMaxH3Reference
	width, height      int
	frames             int
	seed               uint64
	seedSet, framesSet bool
}

// over fills what the row leaves out from the flags, loads the row's
// keyframes and picks its output file (numbered from the flags' -o).
func (c h3Clip) over(flags h3Clip, n *int) (h3Clip, error) {
	if c.out == "" {
		c.out = numbered(flags.out, ".mp4", n)
	}
	if !c.seedSet {
		c.seed = flags.seed
	}
	if !c.framesSet {
		c.frames = flags.frames
	}
	if c.width == 0 {
		c.width = flags.width
	}
	if c.height == 0 {
		c.height = flags.height
	}
	c.first, c.last = flags.first, flags.last
	var err error
	if c.image != "" {
		if c.first, err = engine.LoadImage(c.image); err != nil {
			return c, err
		}
	}
	if c.lastImage != "" {
		if c.last, err = engine.LoadImage(c.lastImage); err != nil {
			return c, err
		}
	}
	return c, nil
}

// h3Frames is the clip's frame count from -frames or, when given, -seconds:
// on the model's 17n + 5 grid and within its 5 to 15 s.
func h3Frames(frames int, seconds float64) (int, error) {
	if seconds != 0 {
		if seconds < 5 || seconds > 15 {
			return 0, fmt.Errorf("-seconds %g: MiniMax-H3 generates 5 to 15 s", seconds)
		}
		return min(diffusion.MiniMaxH3AlignFrames(int(math.Round(seconds*diffusion.MiniMaxH3FPS))), diffusion.MiniMaxH3MaxFrames), nil
	}
	n := diffusion.MiniMaxH3AlignFrames(frames)
	if s := float64(n) / diffusion.MiniMaxH3FPS; s < 5 || s > 15 {
		return 0, fmt.Errorf("-frames %d (%d after rounding to 17n + 5) is %.2f s; MiniMax-H3 generates 5 to 15 s (124 to %d frames)", frames, n, s, diffusion.MiniMaxH3MaxFrames)
	}
	return n, nil
}

var h3BatchSettings = []string{"o", "seed", "width", "height", "frames", "seconds", "image", "last-image", "ref"}

// readH3Batch reads light video -batch's rows for MiniMax-H3, every number
// checked before a model loads.
func readH3Batch(path, sep string, frames int, seconds float64) ([]h3Clip, error) {
	raw, parts, err := readCSVRows(path, sep, h3BatchSettings, map[string]string{"last_image": "last-image", "first-image": "image", "first_image": "image"})
	if err != nil {
		return nil, err
	}
	if len(parts) > 1 {
		fmt.Fprintf(os.Stderr, "-batch: %d rows; the prompt is the columns %s joined with %q\n", len(raw), strings.Join(parts, " + "), sep)
	}
	rows := make([]h3Clip, len(raw))
	for i, r := range raw {
		c := h3Clip{prompt: r.prompt, out: r.set["o"], image: r.set["image"], lastImage: r.set["last-image"], refFiles: splitH3Refs(r.set["ref"])}
		seed, e0 := csvNum[uint64](path, r, "seed")
		w, e1 := csvNum[int](path, r, "width")
		h, e2 := csvNum[int](path, r, "height")
		fr, e3 := csvNum[int](path, r, "frames")
		sec, e4 := csvNum[float64](path, r, "seconds")
		if err := errors.Join(e0, e1, e2, e3, e4); err != nil {
			return nil, err
		}
		if seed != nil {
			c.seed, c.seedSet = *seed, true
		}
		if w != nil {
			c.width = *w
		}
		if h != nil {
			c.height = *h
		}
		if fr != nil || sec != nil {
			a, b := 0, 0.0
			if fr != nil {
				a = *fr
			}
			if sec != nil {
				b = *sec
			}
			if c.frames, err = h3Frames(a, b); err != nil {
				return nil, fmt.Errorf("%s: prompt %q: %w", path, r.prompt, err)
			}
			c.framesSet = true
		}
		for _, p := range []string{c.image, c.lastImage} {
			if p != "" && !isFile(p) {
				return nil, fmt.Errorf("%s: prompt %q: no image file %s", path, r.prompt, p)
			}
		}
		rows[i] = c
	}
	return rows, nil
}

// pickConverted fills -text-encoder and -transformer from the converted
// folders (-fp8). ref2va has its own transformer; a folder whose manifest
// does not say which one it was cast from is not picked.
func (f *minimaxH3Flags) pickConverted(repo string, ref bool) {
	found := convert.Find(nil)
	tr := convert.Transformer
	if ref {
		tr = convert.TransformerRef
	}
	for _, c := range []struct {
		component string
		dst       *string
	}{{convert.TextEncoder, f.te}, {tr, f.tr}} {
		if *c.dst != "" {
			continue
		}
		var have []convert.Found
		unsure := ""
		for _, x := range found {
			if c.component == convert.TextEncoder || x.Recorded {
				have = append(have, x)
			} else if x.Class == "MiniMaxH3Transformer3DModel" {
				unsure = x.Path
			}
		}
		name := strings.ReplaceAll(c.component, "_", "-")
		fm, flagName := convert.FormatFP8, "-fp8"
		if *f.nvfp4 && c.component != convert.TextEncoder {
			fm, flagName = convert.FormatNVFP4, "-nvfp4"
		}
		m, how, ok := convert.MatchFormat(repo, c.component, fm, have)
		switch {
		case ok:
			fmt.Fprintf(os.Stderr, "%s: %s from %s (matched by %s)\n", flagName, name, m.Path, how)
			*c.dst = m.Path
		case unsure != "":
			fmt.Fprintf(os.Stderr, "%s: %s does not record whether it was converted from transformer/ or from transformer_ref/ (ref2va), which have the same shape but different weights: pass it with -transformer if it is the %s, or convert again (light convert writes a %s that records it)\n", flagName, unsure, name, convert.ManifestName)
			if ref {
				fmt.Fprintf(os.Stderr, "%s: -ref runs transformer_ref/ (64 GB in BF16): without a converted one it is downloaded and used in BF16; light convert -format %s -component transformer-ref %s converts it once\n", flagName, strings.TrimPrefix(flagName, "-"), repo)
			}
		case ref:
			fmt.Fprintf(os.Stderr, "%s: -ref runs a separate checkpoint, transformer_ref/ (64 GB in BF16), and none is converted: it is downloaded and used in BF16. light convert -format %s -component transformer-ref %s converts it once\n", flagName, strings.TrimPrefix(flagName, "-"), repo)
		default:
			fmt.Fprintf(os.Stderr, "%s: no converted %s for %s (light convert -format %s -component %s %s makes one)\n", flagName, name, repo, strings.TrimPrefix(flagName, "-"), name, repo)
		}
	}
}

// h3OnlyFlags are the flags of MiniMax-H3 the other video models do not
// have; a clear error for them.
func h3OnlyFlags(args []string) error {
	for _, a := range args {
		n, _, _ := strings.Cut(strings.TrimLeft(a, "-"), "=")
		if strings.HasPrefix(a, "-") && (n == "fp8" || n == "nvfp4" || n == "text-encoder") {
			return fmt.Errorf("-%s: light video has it for MiniMax-H3 only; Wan and LTX-2 take an FP8 DiT with -transformer", n)
		}
	}
	return nil
}

// printMiniMaxH3RefCost shows what the reference images add to the
// sequence at their short edge, and at half of it: the attention's work
// grows with the square of the rows, the memory with the rows.
func printMiniMaxH3RefCost(refs []diffusion.MiniMaxH3Reference, short, w, h, frames int) error {
	if short < 32 {
		return fmt.Errorf("-ref-size %d: at least 32", short)
	}
	clip, err := diffusion.MiniMaxH3ClipRows(w, h, frames)
	if err != nil {
		return err
	}
	total := func(short int, show bool) (int, error) {
		sum := 0
		for i, r := range refs {
			if r.Image == nil {
				continue
			}
			b := r.Image.Bounds()
			tw, th, n, err := diffusion.MiniMaxH3RefRows(b.Dx(), b.Dy(), short)
			if err != nil {
				return 0, fmt.Errorf("-ref %d: %w", i+1, err)
			}
			if show {
				fmt.Fprintf(os.Stderr, "reference %d: %dx%d -> %dx%d, %d rows\n", i+1, b.Dx(), b.Dy(), tw, th, n)
			}
			sum += n
		}
		return sum, nil
	}
	n, err := total(short, true)
	if err != nil {
		return err
	}
	work := func(n int) float64 { return float64(clip+n) * float64(clip+n) / (float64(clip) * float64(clip)) }
	fmt.Fprintf(os.Stderr, "sequence: %d rows for the clip + %d for the image references (attention work x%.1f)", clip, n, work(n))
	if half := short / 64 * 32; half >= 256 {
		m, err := total(half, false)
		if err != nil {
			return err
		}
		fmt.Fprintf(os.Stderr, "; with -ref-size %d: + %d (x%.1f)", half, m, work(m))
	}
	fmt.Fprintln(os.Stderr)
	return nil
}

// sampling is the schedule of the run, p's few-step adapter's or the base
// model's with the flags given on top, printed with its sigmas when an
// adapter or a flag is involved.
func (f *minimaxH3Flags) sampling(p *diffusion.MiniMaxH3, stepsSet bool) (*diffusion.MiniMaxH3Sampling, error) {
	s := diffusion.MiniMaxH3Sampling{Schedule: "uniform", Forwards: *f.steps - 1, VideoShift: p.VideoShift, AudioShift: p.AudioShift}
	from := "the base model's"
	if p.Sampling != nil {
		s = *p.Sampling
		from = s.Name
	} else if len(*f.loras) > 0 && !stepsSet {
		fmt.Fprintln(os.Stderr, "-lora: no sampling preset is known for it; -steps, -schedule and -video-shift set one")
	}
	preset := s
	if stepsSet {
		s.Forwards = *f.steps - 1
	}
	if *f.sched != "" && *f.sched != s.Schedule {
		if *f.sched == "pi" {
			s.MaxT, s.FinalStep = 1, 0.5 // pi-H3 1.5's
		}
		s.Schedule = *f.sched
	}
	if *f.vshift > 0 {
		s.VideoShift = *f.vshift
	}
	if *f.ashift > 0 {
		s.AudioShift = *f.ashift
	}
	if s != preset {
		from += ", changed by flags"
	}
	v, err := s.Sigmas(s.VideoShift)
	if err != nil {
		return nil, err
	}
	if _, err := s.Sigmas(s.AudioShift); err != nil {
		return nil, err
	}
	if p.Sampling != nil || s != preset {
		fmt.Fprintf(os.Stderr, "sampling (%s): %d transformer forwards (-steps %d), %s schedule, video shift %g, audio shift %g", from,
			s.Forwards, s.Forwards+1, s.Schedule, s.VideoShift, s.AudioShift)
		if len(v) <= 10 {
			fmt.Fprintf(os.Stderr, ", video sigmas %.4f", v)
		}
		fmt.Fprintln(os.Stderr)
	}
	return &s, nil
}

// writeMiniMaxH3 writes the clip; .mp4 / .mkv / .mov carry the soundtrack
// (muxed with ffmpeg), other formats get it as <name>.wav beside them.
func writeMiniMaxH3(path string, r *diffusion.MiniMaxH3Result) error {
	ext := strings.ToLower(filepath.Ext(path))
	mux := (ext == ".mp4" || ext == ".mkv" || ext == ".mov") && video.HaveFFmpeg()
	if !mux && (ext == ".mp4" || ext == ".mkv" || ext == ".mov") {
		path = strings.TrimSuffix(path, filepath.Ext(path)) + ".avi"
		fmt.Fprintf(os.Stderr, "ffmpeg not found: writing %s and a .wav instead\n", path)
	}
	wavPath := strings.TrimSuffix(path, filepath.Ext(path)) + ".wav"
	vidPath := path
	if mux {
		tmp, err := os.MkdirTemp("", "light-minimax-h3")
		if err != nil {
			return err
		}
		defer os.RemoveAll(tmp)
		wavPath, vidPath = filepath.Join(tmp, "audio.wav"), filepath.Join(tmp, "video"+ext)
	}
	if err := diffusion.SaveWanVideo(vidPath, r.Video, r.FPS); err != nil {
		return err
	}
	if err := writeStereoWAV(wavPath, r.Audio, r.SampleRate); err != nil {
		return err
	}
	if mux {
		if err := video.MuxAudio(vidPath, wavPath, path); err != nil {
			return err
		}
		fmt.Fprintf(os.Stderr, "wrote %s\n", path)
		return nil
	}
	fmt.Fprintf(os.Stderr, "wrote %s and %s\n", path, wavPath)
	return nil
}

func writeStereoWAV(path string, a *tensor.Tensor, rate int) error {
	c, err := a.Contiguous()
	if err != nil {
		return err
	}
	v := tensor.MustSlice[float32](c)
	n := a.Dim(1)
	chans := make([][]float32, a.Dim(0))
	for i := range chans {
		chans[i] = v[i*n : (i+1)*n]
	}
	f, err := os.Create(path)
	if err != nil {
		return err
	}
	if err := audio.WriteWAV16Channels(f, chans, rate); err != nil {
		f.Close()
		return err
	}
	return f.Close()
}
