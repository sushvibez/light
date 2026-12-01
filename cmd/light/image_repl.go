package main

import (
	"bufio"
	"errors"
	"fmt"
	"io"
	"os"
	"os/signal"
	"path/filepath"
	"strconv"
	"strings"
	"sync/atomic"
	"time"

	"light/device"
	"light/diffusion"
	"light/safetensors"
	"light/tensor"
)

// imageReq is one image's settings: the prompt and what the session's
// commands change between prompts.
type imageReq struct {
	prompt               string
	width, height, steps int // 0: the pipeline's default
	guidance             float64
	seed                 uint64
}

type stepFunc = func(int, *tensor.Tensor, *tensor.Tensor)

// imageGen makes one image with a loaded pipeline.
type imageGen func(r imageReq, onStep stepFunc) (diffusion.Image, error)

var (
	// imageStdin is what the interactive mode reads (tests script it).
	imageStdin io.Reader = os.Stdin
	// imageLoads counts pipeline loads (tests check a session loads once).
	imageLoads int
)

// oomHint is printed with an out-of-memory error in the interactive mode.
const oomHint = "out of memory with the text encoder and transformer both loaded: try an FP8 -transformer folder (half the transformer's memory) and an FP8 -text-encoder folder (half the encoder's), " +
	"-stream-encoder (FLUX.2 / FLUX 3 / Z-Image: the transformer loaded, the encoder run layer by layer), -encoder-device cpu (the encoder in system memory), -host-cache (both in host memory, each moved to the device for its phase), " +
	"or -keep-loaded=false (load them in turn for each prompt, as a one-shot run does)"

func isOOM(err error) bool {
	return err != nil && strings.Contains(strings.ToLower(err.Error()), "out of memory")
}

// loadErr adds the memory hint to an interactive load that ran out of memory.
func loadErr(err error, interactive bool) error {
	if interactive && isOOM(err) {
		return fmt.Errorf("%w\n%s", err, oomHint)
	}
	return err
}

func devName(d device.Device) string {
	switch d.Kind() {
	case device.KindCUDA:
		return "gpu"
	case device.KindWebGPU:
		return "webgpu"
	}
	return "cpu"
}

// folderHasFP8 reports whether a -transformer / -text-encoder folder (or file) holds FP8
// weights, from the first safetensors header.
func folderHasFP8(path string) bool {
	files := []string{path}
	if st, err := os.Stat(path); err == nil && st.IsDir() {
		files, _ = filepath.Glob(filepath.Join(path, "*.safetensors"))
	}
	for _, f := range files {
		r, err := os.Open(f)
		if err != nil {
			continue
		}
		infos, _, err := safetensors.Header(r)
		r.Close()
		if err != nil {
			continue
		}
		for _, in := range infos {
			if strings.HasPrefix(in.DType, "F8") {
				return true
			}
		}
		return false
	}
	return false
}

// imageSession is light image's interactive mode: the pipeline stays
// loaded and each line is a prompt or a command.
type imageSession struct {
	gen          imageGen
	req          imageReq // the next image's settings (prompt aside)
	base         string   // -o or /o: outputs are <stem>_001<ext>, …
	exact        bool     // /o: write the next image to base itself if free
	n            int      // the last number tried
	usesGuidance bool
	msg          io.Writer
	busy         atomic.Bool
	// fallback, when set, moves the pipeline to a lighter residency after
	// an out-of-memory error and returns the notice ("" when there is none
	// left); the image is then retried.
	fallback func() string
}

const imageHelp = `Type a prompt to generate an image. Commands:
  /seed N      the next image's seed (then N+1, N+2, …)
  /steps N     denoising steps (0: the pipeline's default)
  /size WxH    image size in pixels (0x0: the default)
  /guidance G  guidance scale (0: the pipeline's default)
  /o NAME.png  the next image's path (later ones are NAME_001.png, …)
  /help        this list
  /q           quit (also /quit, /exit, Ctrl-D, Ctrl-C at the prompt)`

// output picks the next path that does not exist yet.
func (s *imageSession) output() string {
	if s.exact {
		s.exact = false
		if _, err := os.Stat(s.base); errors.Is(err, os.ErrNotExist) {
			return s.base
		}
	}
	ext := filepath.Ext(s.base)
	stem := strings.TrimSuffix(s.base, ext)
	if ext == "" {
		ext = ".png"
	}
	for {
		s.n++
		p := fmt.Sprintf("%s_%03d%s", stem, s.n, ext)
		if _, err := os.Stat(p); errors.Is(err, os.ErrNotExist) {
			return p
		}
	}
}

// run reads lines from in until /q or end of input. With signals, Ctrl-C at
// the prompt quits and Ctrl-C while generating stops the program.
func (s *imageSession) run(in io.Reader, signals bool) error {
	if signals {
		sig := make(chan os.Signal, 1)
		signal.Notify(sig, os.Interrupt)
		defer signal.Stop(sig)
		go func() {
			for range sig {
				if s.busy.Load() {
					fmt.Fprintln(s.msg, "\ninterrupted")
					os.Exit(130)
				}
				fmt.Fprintln(s.msg)
				os.Exit(0)
			}
		}()
	}
	fmt.Fprintln(s.msg, "type a prompt, /help for commands, /q to quit")
	r := bufio.NewReader(in)
	for {
		fmt.Fprint(s.msg, "image> ")
		line, err := r.ReadString('\n')
		if err != nil && (err != io.EOF || line == "") {
			fmt.Fprintln(s.msg)
			if err == io.EOF {
				return nil
			}
			return err
		}
		text := strings.TrimSpace(line)
		switch {
		case text == "":
		case strings.HasPrefix(text, "/"):
			if s.command(text) {
				return nil
			}
		default:
			s.generate(text)
		}
	}
}

// command runs one /command; it reports whether to quit.
func (s *imageSession) command(line string) bool {
	f := strings.Fields(line)
	name, arg := f[0], strings.TrimSpace(strings.TrimPrefix(line, f[0]))
	bad := func(usage string) { fmt.Fprintf(s.msg, "usage: %s\n", usage) }
	switch name {
	case "/q", "/quit", "/exit":
		return true
	case "/help", "/?":
		fmt.Fprintln(s.msg, imageHelp)
	case "/seed":
		v, err := strconv.ParseUint(arg, 10, 64)
		if err != nil {
			bad("/seed N")
			break
		}
		s.req.seed = v
		fmt.Fprintf(s.msg, "next seed %d\n", v)
	case "/steps":
		v, err := strconv.Atoi(arg)
		if err != nil || v < 0 {
			bad("/steps N")
			break
		}
		s.req.steps = v
	case "/size":
		w, h, ok := strings.Cut(strings.ToLower(arg), "x")
		wi, err1 := strconv.Atoi(strings.TrimSpace(w))
		hi, err2 := strconv.Atoi(strings.TrimSpace(h))
		if !ok || err1 != nil || err2 != nil || wi < 0 || hi < 0 {
			bad("/size WxH")
			break
		}
		s.req.width, s.req.height = wi, hi
	case "/guidance":
		if !s.usesGuidance {
			fmt.Fprintln(s.msg, "this pipeline takes no guidance setting")
			break
		}
		v, err := strconv.ParseFloat(arg, 64)
		if err != nil || v < 0 {
			bad("/guidance G")
			break
		}
		s.req.guidance = v
	case "/o":
		if arg == "" {
			bad("/o NAME.png")
			break
		}
		s.base, s.exact, s.n = arg, true, 0
	default:
		fmt.Fprintf(s.msg, "unknown command %s (/help lists them)\n", name)
	}
	return false
}

// generate makes and writes one image; errors are reported, not returned,
// so the session (and the loaded pipeline) survives them.
func (s *imageSession) generate(prompt string) {
	r := s.req
	r.prompt = prompt
	s.req.seed++ // the next image is a variation
	fmt.Fprintf(s.msg, "seed %d\n", r.seed)
	s.busy.Store(true)
	defer s.busy.Store(false)
	err := func() (err error) {
		defer func() {
			if v := recover(); v != nil {
				err = fmt.Errorf("%v", v)
			}
		}()
		t1 := time.Now()
		img, err := s.gen(r, stepLog(t1))
		for try := 0; isOOM(err) && s.fallback != nil && try < 3; try++ {
			note := s.fallback() // "" once there is nothing lighter to switch to
			diffusion.ReleaseMemory()
			if note == "" {
				break
			}
			fmt.Fprintln(s.msg, note)
			t1 = time.Now()
			img, err = s.gen(r, stepLog(t1))
		}
		if err != nil {
			return err
		}
		fmt.Fprintf(s.msg, "generated in %.1f s\n", time.Since(t1).Seconds())
		out := s.output()
		if err := img.SavePNG(out); err != nil {
			return err
		}
		abs, _ := filepath.Abs(out)
		fmt.Fprintln(s.msg, "wrote", abs)
		return nil
	}()
	diffusion.ReleaseMemory() // this image's intermediates; the models stay
	if err != nil {
		fmt.Fprintln(s.msg, "error:", err)
		if isOOM(err) {
			fmt.Fprintln(s.msg, oomHint)
		}
	}
}
