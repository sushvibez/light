package cli

import (
	"bufio"
	"flag"
	"fmt"
	"io"
	"math/rand/v2"
	"os"
	"os/signal"
	"path/filepath"
	"strconv"
	"strings"
	"sync/atomic"

	"github.com/sushvibez/light/diffusion"
	"github.com/sushvibez/light/engine"
)

// videoStdin is what light video's interactive mode reads (tests script it).
var videoStdin io.Reader = os.Stdin

// isFlagSet reports whether the command line gave flag name.
func isFlagSet(fs *flag.FlagSet, name string) bool {
	set := false
	fs.Visit(func(g *flag.Flag) { set = set || g.Name == name })
	return set
}

// h3Session is light video's interactive mode for MiniMax-H3: the pipeline
// stays loaded and each line is a prompt or a command. The prompt syntax
// (\ continuation, """ blocks) is light image's.
type h3Session struct {
	clip       h3Clip // the next clip's settings (prompt and out aside)
	base       string // -o or /o: clips are <stem>_001<ext>, …
	exact      bool   // /o: write the next clip to base itself if free
	n          int
	randomSeed bool
	last       string // the last clip written
	gen        func(c h3Clip) error
	msg        io.Writer
	busy       atomic.Bool
}

func (s *h3Session) help() string {
	return `Type a prompt to generate a clip. A line ending in \ continues on the
next line, and """ starts a block that runs to the next """ (the lines
join with spaces). Commands:
  /seed N        every next clip uses seed N
  /seed random   a new seed for each clip (printed: -seed N reproduces it)
  /seconds S     clip length, 5 to 15 s (or /frames N)
  /size WxH      size in pixels, multiples of 32 (0x0: the default)
  /image FILE    first keyframe (fl2va); /lastimage FILE the last one
  /noimage       no keyframes: text to video
  /o NAME.mp4    the next clip's path (later ones are NAME_001.mp4, …)
  /show          the current settings
  /help          this list
  /q             quit (also /quit, /exit, Ctrl-D, Ctrl-C at the prompt)`
}

func (s *h3Session) output() string {
	if s.exact {
		s.exact = false
		if _, err := os.Stat(s.base); err != nil {
			return s.base
		}
	}
	return numbered(s.base, ".mp4", &s.n)
}

func (s *h3Session) show() string {
	var b strings.Builder
	if s.randomSeed {
		b.WriteString("seed: a new random one for each clip\n")
	} else {
		fmt.Fprintf(&b, "seed: %d for every clip\n", s.clip.seed)
	}
	fmt.Fprintf(&b, "length: %d frames (%.2f s)\n", s.clip.frames, float64(s.clip.frames)/diffusion.MiniMaxH3FPS)
	if s.clip.width == 0 && s.clip.height == 0 {
		b.WriteString("size: the default\n")
	} else {
		fmt.Fprintf(&b, "size: %dx%d\n", s.clip.width, s.clip.height)
	}
	if s.clip.image != "" || s.clip.lastImage != "" {
		fmt.Fprintf(&b, "keyframes: first %q, last %q\n", s.clip.image, s.clip.lastImage)
	}
	next := s.base
	if !s.exact {
		ext := filepath.Ext(s.base)
		next = strings.TrimSuffix(s.base, ext) + "_NNN" + ext
	}
	fmt.Fprintf(&b, "output: %s", next)
	if s.last != "" {
		fmt.Fprintf(&b, "\nlast clip: %s", s.last)
	}
	return b.String()
}

// command runs one /command; it reports whether to quit.
func (s *h3Session) command(line string) bool {
	f := strings.Fields(line)
	name, arg := f[0], strings.TrimSpace(strings.TrimPrefix(line, f[0]))
	bad := func(usage string) { fmt.Fprintf(s.msg, "usage: %s\n", usage) }
	switch name {
	case "/q", "/quit", "/exit":
		return true
	case "/help", "/?":
		fmt.Fprintln(s.msg, s.help())
	case "/show":
		fmt.Fprintln(s.msg, s.show())
	case "/seed":
		switch arg {
		case "":
			fmt.Fprintln(s.msg, strings.SplitN(s.show(), "\n", 2)[0])
		case "random", "rand":
			s.randomSeed = true
			fmt.Fprintln(s.msg, "a new random seed for each clip")
		default:
			v, err := strconv.ParseUint(arg, 10, 64)
			if err != nil {
				bad("/seed N | /seed random")
				break
			}
			s.clip.seed, s.randomSeed = v, false
			fmt.Fprintf(s.msg, "seed %d for every next clip\n", v)
		}
	case "/seconds", "/frames":
		v, err := strconv.ParseFloat(arg, 64)
		if err != nil {
			bad(name + " N")
			break
		}
		var n int
		if name == "/seconds" {
			n, err = h3Frames(0, v)
		} else {
			n, err = h3Frames(int(v), 0)
		}
		if err != nil {
			fmt.Fprintln(s.msg, "error:", strings.Replace(err.Error(), "-", "/", 1))
			break
		}
		s.clip.frames = n
		fmt.Fprintf(s.msg, "%d frames (%.2f s)\n", n, float64(n)/diffusion.MiniMaxH3FPS)
	case "/size":
		w, h, ok := strings.Cut(strings.ToLower(arg), "x")
		wi, err1 := strconv.Atoi(strings.TrimSpace(w))
		hi, err2 := strconv.Atoi(strings.TrimSpace(h))
		if !ok || err1 != nil || err2 != nil || wi < 0 || hi < 0 || wi%32 != 0 || hi%32 != 0 {
			bad("/size WxH (multiples of 32)")
			break
		}
		s.clip.width, s.clip.height = wi, hi
	case "/image", "/lastimage":
		if arg == "" {
			bad(name + " FILE")
			break
		}
		img, err := engine.LoadImage(arg)
		if err != nil {
			fmt.Fprintln(s.msg, "error:", err)
			break
		}
		if name == "/image" {
			s.clip.image, s.clip.first = arg, img
		} else {
			s.clip.lastImage, s.clip.last = arg, img
		}
	case "/noimage":
		s.clip.image, s.clip.lastImage, s.clip.first, s.clip.last = "", "", nil, nil
		fmt.Fprintln(s.msg, "no keyframes: text to video")
	case "/o":
		if arg == "" {
			bad("/o NAME.mp4")
			break
		}
		s.base, s.exact, s.n = arg, true, 0
	default:
		fmt.Fprintf(s.msg, "unknown command %s (/help lists them)\n", name)
	}
	return false
}

// generate makes and writes one clip; errors are reported, not returned, so
// the session (and the loaded pipeline) survives them.
func (s *h3Session) generate(prompt string) {
	c := s.clip
	c.prompt = prompt
	if s.randomSeed {
		c.seed = uint64(rand.Uint32())
	}
	c.out = s.output()
	fmt.Fprintf(s.msg, "seed %d\n", c.seed)
	s.busy.Store(true)
	defer s.busy.Store(false)
	err := func() (err error) {
		defer func() { // out of memory in a kernel ends the clip, not the session
			if v := recover(); v != nil {
				err = fmt.Errorf("%v", v)
			}
		}()
		return s.gen(c)
	}()
	diffusion.ReleaseMemory() // this clip's intermediates; the models stay
	if err != nil {
		fmt.Fprintln(s.msg, "error:", err)
		return
	}
	s.last = c.out // the writer printed where it went
}

// run reads inputs from in until /q or end of input. With signals, Ctrl-C at
// the prompt quits and Ctrl-C while generating stops the program.
func (s *h3Session) run(in io.Reader, signals bool) error {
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
		fmt.Fprint(s.msg, "video> ")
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
