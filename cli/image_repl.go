package cli

import (
	"bufio"
	"errors"
	"fmt"
	"image"
	"io"
	"math/rand/v2"
	"os"
	"os/signal"
	"path/filepath"
	"strconv"
	"strings"
	"sync/atomic"
	"time"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/diffusion"
	"github.com/sushvibez/light/engine"
	"github.com/sushvibez/light/safetensors"
	"github.com/sushvibez/light/tensor"
)

// imageReq is one image's settings: the prompt and what the session's
// commands change between prompts.
type imageReq struct {
	prompt               string
	width, height, steps int // 0: the pipeline's default
	guidance             float64
	seed                 uint64
	// images are the reference images (FLUX.2, FLUX 3, Qwen-Image 2.1, MiniMax-H3-Image) or, for the
	// image-to-image pipelines, the init image (images[0]) at strength.
	images   []image.Image
	strength float64
	// mask is a -batch row's inpainting mask in place of -mask (nil: the
	// flag's, if any).
	mask image.Image
	// initMode: FLUX.2 and Qwen-Image 2.1 use images[0] as the init image at strength (a
	// -strength / /strength was given), not as a reference.
	initMode bool
}

// imageCaps is what a loaded pipeline does with a session's settings.
type imageCaps struct {
	refs bool // reference images (FLUX.2, FLUX 3, Qwen-Image 2.1, MiniMax-H3-Image)
	init bool // an init image at a strength (image-to-image; FLUX.2 and Qwen-Image 2.1 with /strength)
	// maskStrength is the strength an inpainting mask defaults to (SD 1.5 /
	// SDXL, FLUX.1); 0: the pipeline takes no mask.
	maskStrength float64
	// setLoras swaps the transformer's LoRAs in place (FLUX.1 / FLUX.2 /
	// FLUX 3 / Z-Image / Qwen-Image 2.1;
	// nil: the pipeline takes none).
	setLoras func([]diffusion.FluxLoRA) error
}

type stepFunc = func(int, *tensor.Tensor, *tensor.Tensor)

// imageGen makes one image with a loaded pipeline.
type imageGen func(r imageReq, onStep stepFunc) (diffusion.Image, error)

var (
	// imageStdin is what the interactive mode reads (tests script it).
	imageStdin io.Reader = os.Stdin
	// imageMsg is where the interactive mode talks (nil: os.Stderr; tests
	// read it).
	imageMsg io.Writer
	// imageLoads counts pipeline loads (tests check a session loads once).
	imageLoads int
)

// oomHint is printed with an out-of-memory error in the interactive mode.
const oomHint = "out of memory with the text encoder and transformer both loaded: try an FP8 -transformer folder (half the transformer's memory) and an FP8 -text-encoder folder (half the encoder's), " +
	"-stream-encoder (FLUX.2 / FLUX 3 / Z-Image / Qwen-Image 2.1 / Krea 2: the transformer loaded, the encoder run layer by layer), -encoder-device cpu (the encoder in system memory), -host-cache (both in host memory, each moved to the device for its phase), " +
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
	caps         imageCaps
	// randomSeed: each image draws a new seed (printed); else req.seed is
	// used for every image until /seed changes it.
	randomSeed bool
	// strengthSet: -strength was given (a -batch row's mask then keeps it).
	strengthSet bool
	loras       []sessionLoRA // the active LoRAs, in order
	imageSrc    []string      // where req.images came from (/show)
	last        string        // the last image written ("" none yet)
	// memory describes how the models are held (/show); nil: not known.
	memory func() string
	msg    io.Writer
	busy   atomic.Bool
	// fallback, when set, moves the pipeline to a lighter residency after
	// an out-of-memory error and returns the notice ("" when there is none
	// left); the image is then retried.
	fallback func() string
	// rewriter expands prompts with a chat model (/rewrite); nil: none.
	rewriter *promptRewriter
}

// sessionLoRA is an active LoRA: the spec as typed and the resolved file
// at its strength.
type sessionLoRA struct {
	src  string
	lora diffusion.FluxLoRA
}

func (l sessionLoRA) name() string {
	return strings.TrimSuffix(filepath.Base(l.lora.Path), ".safetensors")
}

// help lists the commands that apply to the loaded pipeline.
func (s *imageSession) help() string {
	var b strings.Builder
	b.WriteString(`Type a prompt to generate an image. A line ending in \ continues on the
next line, and """ starts a block that runs to the next """ (the lines
join with spaces). Commands:
  /seed N      every next image uses seed N
  /seed random a new seed for each image (printed: -seed N reproduces it)
  /steps N     denoising steps (0: the pipeline's default)
  /size WxH    image size in pixels (0x0: the default)
`)
	if s.usesGuidance {
		b.WriteString("  /guidance G  guidance scale (0: the pipeline's default)\n")
	}
	switch {
	case s.caps.refs && s.caps.init:
		b.WriteString("  /image last  use the last image as the reference image (or /image FILE)\n")
		b.WriteString("  /strength S  use the image as the init image instead (image-to-image at S; /strength off: a reference again)\n")
		b.WriteString("  /noimage     no image: text-to-image\n")
	case s.caps.refs:
		b.WriteString("  /image last  use the last image as the reference image (or /image FILE)\n")
		b.WriteString("  /noimage     no reference image\n")
	case s.caps.init:
		b.WriteString("  /image last  use the last image as the init image (image-to-image; or /image FILE)\n")
		b.WriteString("  /strength S  the init image's strength (the fraction of the schedule that runs)\n")
		b.WriteString("  /noimage     no init image: text-to-image\n")
	}
	if s.caps.setLoras != nil {
		b.WriteString("  /lora FILE[:S]  add a LoRA (a file or org/repo[/file]) at strength S (default 1;\n")
		b.WriteString("               the same file again changes its strength); /lora alone lists them\n")
		b.WriteString("  /nolora [NAME]  remove a LoRA (by name or number), or all of them\n")
	}
	if s.rewriter != nil {
		b.WriteString("  /rewrite MODEL  expand prompts with a chat model first (/rewrite on|off; off by default)\n")
	}
	b.WriteString(`  /o NAME.png  the next image's path (later ones are NAME_001.png, …)
  /show        the current settings
  /help        this list
  /q           quit (also /quit, /exit, Ctrl-D, Ctrl-C at the prompt)`)
	return b.String()
}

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
		if _, err := os.Stat(p); err != nil { // missing, or unusable: saving says why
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
		line, err := readPrompt(r, func() { fmt.Fprint(s.msg, "  ...> ") })
		if err != nil {
			fmt.Fprintln(s.msg)
			if err == io.EOF {
				return nil
			}
			return err
		}
		switch {
		case line.text == "":
		case line.command:
			if s.command(line.text) {
				return nil
			}
		default:
			s.generate(line.text)
		}
	}
}

// sessionInput is one input: a /command or a prompt (joined from its lines).
type sessionInput struct {
	text    string
	command bool
}

const promptBlock = `"""`

// readPrompt reads one input: a line, or a prompt over several lines when
// a line ends in \ (the next line continues it) or starts with """ (a
// block up to the next """). The lines join with single spaces, so a
// prompt split over lines is the prompt typed on one. more prints the
// continuation prompt. It returns io.EOF when the input ends before
// anything was read.
func readPrompt(r *bufio.Reader, more func()) (sessionInput, error) {
	eof := false
	readLine := func() (string, error) {
		line, err := r.ReadString('\n')
		if err != nil && (err != io.EOF || line == "") {
			return "", err
		}
		eof = err == io.EOF
		return strings.TrimSpace(line), nil
	}
	line, err := readLine()
	if err != nil {
		return sessionInput{}, err
	}
	var parts []string
	add := func(s string) {
		if s = strings.TrimSpace(s); s != "" {
			parts = append(parts, s)
		}
	}
	switch {
	case strings.HasPrefix(line, promptBlock):
		rest := strings.TrimPrefix(line, promptBlock)
		for {
			if i := strings.Index(rest, promptBlock); i >= 0 {
				add(rest[:i])
				break
			}
			add(rest)
			if eof {
				break // an unclosed block ends with the input
			}
			more()
			if rest, err = readLine(); err != nil {
				break
			}
		}
		return sessionInput{text: strings.Join(parts, " ")}, nil
	case strings.HasPrefix(line, "/") && !isFile(line):
		// An absolute path (Linux, macOS) to a prompt file is a prompt.
		return sessionInput{text: line, command: true}, nil
	}
	for strings.HasSuffix(line, `\`) && !eof {
		add(strings.TrimSuffix(line, `\`))
		more()
		if line, err = readLine(); err != nil {
			line = ""
			break
		}
	}
	add(strings.TrimSuffix(line, `\`))
	return sessionInput{text: strings.Join(parts, " ")}, nil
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
		fmt.Fprintln(s.msg, s.help())
	case "/rewrite":
		if s.rewriter == nil {
			bad("/rewrite needs light image's session")
		} else if err := s.rewriter.command(arg); err != nil {
			fmt.Fprintln(s.msg, "error:", err)
		}
	case "/show":
		fmt.Fprintln(s.msg, s.show())
	case "/seed":
		switch arg {
		case "":
			fmt.Fprintln(s.msg, s.seedText())
		case "random", "rand":
			s.randomSeed = true
			fmt.Fprintln(s.msg, "a new random seed for each image")
		default:
			v, err := strconv.ParseUint(arg, 10, 64)
			if err != nil {
				bad("/seed N | /seed random")
				break
			}
			s.req.seed, s.randomSeed = v, false
			fmt.Fprintf(s.msg, "seed %d for every next image\n", v)
		}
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
	case "/image":
		s.setImage(arg)
	case "/noimage":
		if !s.caps.refs && !s.caps.init {
			fmt.Fprintln(s.msg, "this pipeline takes no reference or init image")
			break
		}
		s.req.images, s.imageSrc = nil, nil
		fmt.Fprintln(s.msg, "no image: text-to-image")
	case "/strength":
		s.setStrength(arg)
	case "/lora":
		s.addLoRA(arg)
	case "/nolora":
		s.removeLoRA(arg)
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

func (s *imageSession) seedText() string {
	if s.randomSeed {
		return "seed: a new random one for each image"
	}
	return fmt.Sprintf("seed: %d for every image", s.req.seed)
}

// imageUse says what the session's image is to the pipeline.
func (s *imageSession) imageUse() string {
	if s.caps.refs && !s.req.initMode {
		return "reference image"
	}
	return fmt.Sprintf("init image at strength %g", s.req.strength)
}

// setImage is /image last | /image FILE.
func (s *imageSession) setImage(arg string) {
	if !s.caps.refs && !s.caps.init {
		fmt.Fprintln(s.msg, "this pipeline takes no reference or init image")
		return
	}
	path := arg
	switch arg {
	case "":
		fmt.Fprintln(s.msg, "usage: /image last | /image FILE")
		return
	case "last":
		if s.last == "" {
			fmt.Fprintln(s.msg, "no image yet: /image last needs a generated image")
			return
		}
		path = s.last
	}
	im, err := engine.LoadImageUpright(path)
	if err != nil {
		fmt.Fprintln(s.msg, "error:", err)
		return
	}
	s.req.images, s.imageSrc = []image.Image{im}, []string{path}
	fmt.Fprintf(s.msg, "%s: %s\n", s.imageUse(), path)
}

// setStrength is /strength S (FLUX.2, Qwen-Image 2.1: /strength off).
func (s *imageSession) setStrength(arg string) {
	if !s.caps.init {
		fmt.Fprintln(s.msg, "this pipeline takes no init image strength")
		return
	}
	if arg == "off" && s.caps.refs {
		s.req.initMode = false
		fmt.Fprintln(s.msg, "the image is a reference image again")
		return
	}
	v, err := strconv.ParseFloat(arg, 64)
	if err != nil || v <= 0 || v > 1 {
		fmt.Fprintln(s.msg, "usage: /strength S (0 < S <= 1)")
		return
	}
	s.req.strength, s.req.initMode = v, s.caps.refs
	fmt.Fprintf(s.msg, "init image strength %g\n", v)
}

// addLoRA is /lora (a list) and /lora SPEC[:S].
func (s *imageSession) addLoRA(arg string) {
	if s.caps.setLoras == nil {
		fmt.Fprintln(s.msg, "this pipeline takes no LoRA (FLUX.1, FLUX.2, FLUX 3, Z-Image, Qwen-Image 2.1 and Krea 2)")
		return
	}
	if arg == "" {
		fmt.Fprintln(s.msg, s.loraText())
		return
	}
	ls, err := parseLoRAs([]string{arg})
	if err != nil {
		fmt.Fprintln(s.msg, "error:", err)
		return
	}
	add := sessionLoRA{src: arg, lora: ls[0]}
	next := append([]sessionLoRA(nil), s.loras...)
	replaced := false
	for i, l := range next {
		if l.lora.Path == add.lora.Path {
			next[i], replaced = add, true
		}
	}
	if !replaced {
		next = append(next, add)
	}
	if !s.applyLoRAs(next) {
		return
	}
	verb := "added"
	if replaced {
		verb = "now"
	}
	fmt.Fprintf(s.msg, "LoRA %s %s at strength %g (%d active)\n", add.name(), verb, add.lora.Scale, len(s.loras))
}

// removeLoRA is /nolora [NAME | N].
func (s *imageSession) removeLoRA(arg string) {
	if s.caps.setLoras == nil {
		fmt.Fprintln(s.msg, "this pipeline takes no LoRA (FLUX.1, FLUX.2, FLUX 3, Z-Image, Qwen-Image 2.1 and Krea 2)")
		return
	}
	if len(s.loras) == 0 {
		fmt.Fprintln(s.msg, "no LoRA is active")
		return
	}
	var next []sessionLoRA
	if arg != "" {
		n, _ := strconv.Atoi(arg)
		found := false
		for i, l := range s.loras {
			if !found && (n == i+1 || arg == l.src || arg == l.name() || arg == filepath.Base(l.lora.Path) || arg == l.lora.Path) {
				found = true
				continue
			}
			next = append(next, l)
		}
		if !found {
			fmt.Fprintf(s.msg, "no active LoRA %q; %s\n", arg, s.loraText())
			return
		}
	}
	if s.applyLoRAs(next) {
		fmt.Fprintln(s.msg, s.loraText())
	}
}

// applyLoRAs puts ls on the transformer; on an error the previous ones stay.
func (s *imageSession) applyLoRAs(ls []sessionLoRA) bool {
	fl := make([]diffusion.FluxLoRA, len(ls))
	for i, l := range ls {
		fl[i] = l.lora
	}
	if err := s.caps.setLoras(fl); err != nil {
		fmt.Fprintln(s.msg, "error:", err)
		return false
	}
	s.loras = ls
	return true
}

func (s *imageSession) loraText() string {
	if len(s.loras) == 0 {
		return "LoRAs: none"
	}
	var b strings.Builder
	b.WriteString("LoRAs:")
	for i, l := range s.loras {
		fmt.Fprintf(&b, "\n  %d. %s at strength %g (%s)", i+1, l.name(), l.lora.Scale, l.lora.Path)
	}
	return b.String()
}

// show is /show: the next image's settings.
func (s *imageSession) show() string {
	var b strings.Builder
	fmt.Fprintln(&b, s.seedText())
	if s.req.steps == 0 {
		fmt.Fprintln(&b, "steps: the pipeline's default")
	} else {
		fmt.Fprintf(&b, "steps: %d\n", s.req.steps)
	}
	if s.req.width == 0 && s.req.height == 0 {
		fmt.Fprintln(&b, "size: the default")
	} else {
		fmt.Fprintf(&b, "size: %dx%d\n", s.req.width, s.req.height)
	}
	if s.usesGuidance {
		if s.req.guidance == 0 {
			fmt.Fprintln(&b, "guidance: the pipeline's default")
		} else {
			fmt.Fprintf(&b, "guidance: %g\n", s.req.guidance)
		}
	}
	if s.caps.refs || s.caps.init {
		if len(s.imageSrc) == 0 {
			fmt.Fprintln(&b, "image: none (text-to-image)")
		} else {
			fmt.Fprintf(&b, "image: %s (%s)\n", strings.Join(s.imageSrc, ", "), s.imageUse())
		}
	}
	if s.caps.setLoras != nil {
		fmt.Fprintln(&b, s.loraText())
	}
	next := s.base
	if !s.exact {
		ext := filepath.Ext(s.base)
		next = strings.TrimSuffix(s.base, ext) + "_NNN" + ext
	}
	fmt.Fprintf(&b, "output: %s\n", next)
	if s.memory != nil {
		fmt.Fprintf(&b, "memory: %s\n", s.memory())
	}
	return strings.TrimRight(b.String(), "\n")
}

// generate makes and writes one image; errors are reported, not returned,
// so the session (and the loaded pipeline) survives them.
func (s *imageSession) generate(prompt string) {
	r := s.req
	r.prompt = prompt
	if s.randomSeed {
		r.seed = uint64(rand.Uint32())
	}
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
		s.last = out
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

// isFile reports whether path names a regular file.
func isFile(path string) bool {
	st, err := os.Stat(path)
	return err == nil && st.Mode().IsRegular()
}
