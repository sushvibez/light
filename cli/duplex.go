package cli

import (
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"time"

	"github.com/sushvibez/light/audio"
	"github.com/sushvibez/light/hub"
	"github.com/sushvibez/light/models"
)

const duplexRepo = "RightNowAI/duplex-v0"

// duplexFolder is model itself when it is a folder, else the folder the
// release's checkpoints download into.
func duplexFolder(model string) (string, error) {
	if st, err := os.Stat(model); err == nil && st.IsDir() {
		return model, nil
	}
	var dir string
	for _, f := range []string{"encoder.json", "encoder.safetensors", "controller.json", "controller.safetensors"} {
		p, err := hub.Download(model, "main", "checkpoints/"+f)
		if err != nil {
			return "", err
		}
		dir = filepath.Dir(p)
	}
	return dir, nil
}

// duplexRead reads a WAV as 16 kHz mono channels.
func duplexRead(path string) ([][]float32, error) {
	ch, rate, err := audio.ReadWAVChannels(path)
	if err != nil {
		return nil, fmt.Errorf("%s: %w", path, err)
	}
	for i := range ch {
		if ch[i], err = audio.Resample(ch[i], rate, 16000); err != nil {
			return nil, err
		}
	}
	return ch, nil
}

// cmdDuplex runs RightNow Duplex v0's turn controller over a conversation:
// the caller's audio and the agent's own output audio, per 80 ms frame one
// of WAIT, START, STOP, BACKCHANNEL (what the release's endpoint acts on:
// START begins a reply, STOP cuts it off, BACKCHANNEL lets it play on).
func cmdDuplex(args []string) error {
	fs := flag.NewFlagSet("duplex", flag.ContinueOnError)
	model := fs.String("model", duplexRepo, "the release on the Hub or a local copy (its checkpoints/ folder)")
	own := fs.String("own", "", "the agent's own output audio (WAV); default: the input's second channel when it has one, else silence")
	stream := fs.Bool("stream", false, "run frame by frame as a live session does (the same numbers; prints each non-WAIT frame as it is decided)")
	probs := fs.String("probs", "", "write every frame's probabilities to this CSV file")
	asJSON := fs.Bool("json", false, "print the label runs as JSON")
	if err := parseFlags(fs, args); err != nil {
		return err
	}
	if fs.NArg() != 1 {
		return errors.New("usage: light duplex [-own agent.wav] [-stream] [-probs out.csv] <caller.wav | dialogue.wav (caller, agent channels)>")
	}
	dir, err := duplexFolder(*model)
	if err != nil {
		return err
	}
	t0 := time.Now()
	m, err := models.LoadDuplexV0(dir)
	if err != nil {
		return err
	}
	fmt.Fprintf(os.Stderr, "loaded duplex-v0 in %.1f s\n", time.Since(t0).Seconds())
	in, err := duplexRead(fs.Arg(0))
	if err != nil {
		return err
	}
	caller := in[0]
	var agent []float32
	switch {
	case *own != "":
		o, err := duplexRead(*own)
		if err != nil {
			return err
		}
		agent = o[0]
	case len(in) > 1:
		agent = in[1]
	}
	n := (max(len(caller), len(agent)) + models.DuplexFrame - 1) / models.DuplexFrame * models.DuplexFrame
	caller = append(caller, make([]float32, n-len(caller))...)
	agent = append(agent, make([]float32, n-len(agent))...)
	nf := n / models.DuplexFrame
	t0 = time.Now()
	var logits []float32
	if *stream {
		s := m.NewSession()
		for f := 0; f < nf; f++ {
			l := s.Step(caller[f*models.DuplexFrame:(f+1)*models.DuplexFrame], agent[f*models.DuplexFrame:(f+1)*models.DuplexFrame])
			logits = append(logits, l[:]...)
			p := models.DuplexSoftmax(l)
			if b := dxBest(p); b != 0 && !*asJSON {
				fmt.Printf("%7.2f s  %-11s  %.3f %.3f %.3f %.3f\n", float64(f)*0.08, models.DuplexLabels[b], p[0], p[1], p[2], p[3])
			}
		}
	} else {
		logits, _, _ = m.Logits(caller, agent)
	}
	el := time.Since(t0).Seconds()
	fmt.Fprintf(os.Stderr, "%d frames (%.1f s of audio) in %.2f s (%.1f ms a frame)\n", nf, float64(nf)*0.08, el, 1000*el/float64(nf))
	if *probs != "" {
		var b strings.Builder
		b.WriteString("time_s,label,wait,start,stop,backchannel\n")
		for f := 0; f < nf; f++ {
			p := models.DuplexSoftmax([4]float32(logits[4*f : 4*f+4]))
			fmt.Fprintf(&b, "%.2f,%s,%.5f,%.5f,%.5f,%.5f\n", float64(f)*0.08, models.DuplexLabels[dxBest(p)], p[0], p[1], p[2], p[3])
		}
		if err := os.WriteFile(*probs, []byte(b.String()), 0o644); err != nil {
			return err
		}
	}
	ev := models.DuplexTimeline(logits)
	if *asJSON {
		enc := json.NewEncoder(os.Stdout)
		enc.SetIndent("", " ")
		return enc.Encode(ev)
	}
	if *stream {
		fmt.Println()
	}
	for _, e := range ev {
		fmt.Printf("%7.2f - %7.2f s  %s\n", e.Start, e.End, e.Label)
	}
	return nil
}

func dxBest(p [4]float32) int {
	b := 0
	for i := 1; i < 4; i++ {
		if p[i] > p[b] {
			b = i
		}
	}
	return b
}
