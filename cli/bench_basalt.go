package cli

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"math"
	"math/rand/v2"
	"os"
	"path/filepath"
	"runtime"
	"strconv"
	"strings"
	"time"

	"github.com/sushvibez/light/engine"
	"github.com/sushvibez/light/models"
)

// Basalt's community preset ("community-1" of basalt-bench --community),
// for comparing Light with Basalt on the same machine and prompts. The
// fixtures are Basalt's data/bench: conv.ids, struct.ids and prose.ids
// (one line each, the comma-separated ids of a chat-templated prompt) and
// prefill.ids (the ids before the body, the body, the ids after it).
//
//   - decode: conv (1200 tokens at most, temperature 0.6), struct (8192,
//     greedy) and prose (1200, temperature 0.6), top-p 0.95 and top-k 20,
//     in that order on one loaded model, ending at end-of-sequence;
//     decode tok/s per fixture and overall (all tokens over all decode time);
//   - prefill at 16384 and 65536 tokens: the first line, 4 random ids so no
//     cache can match, the body repeated or cut to len(body)·depth/16384 ids,
//     the last line; 32 tokens decoded after the 16K one, 1 after the 64K one;
//     prompt tokens over prefill time.
//
// Basalt runs each prefill in a fresh process and no warm-up; Light runs all
// on one load after one 2-token request, which pays the one-off kernel
// compilation (PTX to the card) that a Basalt binary does not have.
var basaltDecode = []struct {
	name   string
	maxNew int
	temp   float32
}{{"conv", 1200, 0.6}, {"struct", 8192, 0}, {"prose", 1200, 0.6}}

const basaltPrefillBase = 16384

// basaltRun is one request's figures.
type basaltRun struct {
	Fixture   string  `json:"fixture"`
	Drafter   string  `json:"drafter"`
	Prompt    int     `json:"prompt_tokens"`
	Tokens    int     `json:"tokens"`
	PrefillMS float64 `json:"prefill_ms"`
	DecodeMS  float64 `json:"decode_ms"`
	TPS       float64 `json:"decode_tps,omitempty"`
	PrefillTP float64 `json:"prefill_tps,omitempty"`
	Drafted   int     `json:"drafted,omitempty"`
	Accepted  int     `json:"accepted,omitempty"`
	Stop      string  `json:"stop"`
}

// basaltReport is what -json writes.
type basaltReport struct {
	Engine     string             `json:"engine"`
	Model      string             `json:"model"`
	Device     string             `json:"device"`
	GPU        string             `json:"gpu,omitempty"`
	LoadS      float64            `json:"load_s"`
	Runs       []basaltRun        `json:"runs"`
	DecodeTPS  map[string]float64 `json:"decode_tps"` // drafter -> overall
	Prefill    map[string]float64 `json:"prefill_tps"`
	PeakGPUMB  uint64             `json:"peak_gpu_mb"`
	HostMB     uint64             `json:"host_mb"`
	NVFP4HostB int64              `json:"nvfp4_host_bytes,omitempty"`
}

func readIDLines(path string) ([][]int32, error) {
	raw, err := os.ReadFile(path)
	if err != nil {
		return nil, err
	}
	var lines [][]int32
	for _, l := range strings.Split(strings.ReplaceAll(string(raw), "\r", ""), "\n") {
		if strings.TrimSpace(l) == "" {
			continue
		}
		var ids []int32
		for _, f := range strings.Split(l, ",") {
			v, err := strconv.ParseInt(strings.TrimSpace(f), 10, 32)
			if err != nil {
				return nil, fmt.Errorf("%s: %w", path, err)
			}
			ids = append(ids, int32(v))
		}
		lines = append(lines, ids)
	}
	return lines, nil
}

// basaltPrefillIDs builds a prefill prompt of about depth tokens.
func basaltPrefillIDs(parts [][]int32, depth int, rng *rand.Rand) []int32 {
	pre, body, post := parts[0], parts[1], parts[2]
	n := max(1, int(math.Round(float64(len(body))*float64(depth)/basaltPrefillBase)))
	ids := append([]int32{}, pre...)
	for range 4 {
		ids = append(ids, int32(1000+rng.IntN(150000-1000+1)))
	}
	for k := range n {
		ids = append(ids, body[k%len(body)])
	}
	return append(ids, post...)
}

// benchBasalt runs the preset on e (one device) with each drafter setting
// (off, auto, 1 to 3) and the given prefill depths.
func benchBasalt(w io.Writer, e engine.Entry, mf modelFlags, fixtures string, drafters []string, depths []int, jsonOut string) error {
	if fixtures == "" {
		return errors.New("bench -preset basalt needs -fixtures: Basalt's data/bench folder (conv.ids, struct.ids, prose.ids, prefill.ids)")
	}
	decodeIDs := map[string][]int32{}
	for _, d := range basaltDecode {
		lines, err := readIDLines(filepath.Join(fixtures, d.name+".ids"))
		if err != nil {
			return err
		}
		for _, l := range lines {
			decodeIDs[d.name] = append(decodeIDs[d.name], l...)
		}
	}
	var prefill [][]int32
	if len(depths) > 0 {
		var err error
		if prefill, err = readIDLines(filepath.Join(fixtures, "prefill.ids")); err != nil {
			return err
		}
		if len(prefill) != 3 {
			return fmt.Errorf("prefill.ids: %d lines, want 3 (before, body, after)", len(prefill))
		}
	}
	for _, d := range drafters {
		if d != "off" {
			if err := engine.NewRuntime().SetSpeculate(d); err != nil {
				return err
			}
		}
	}

	rt := engine.NewRuntime()
	spec := mf.spec(e)
	m, err := rt.Load(spec)
	if err != nil {
		return err
	}
	defer func() { _ = rt.Unload() }()
	rep := basaltReport{Engine: "light", Model: m.Spec.ID, Device: devLabel(m.Dev), GPU: gpuName(devLabel(m.Dev)),
		LoadS: m.LoadTime.Seconds(), DecodeTPS: map[string]float64{}, Prefill: map[string]float64{}}
	peak := func() {
		s := rt.Status()
		rep.PeakGPUMB = max(rep.PeakGPUMB, s.GPUUsed)
		rep.HostMB = max(rep.HostMB, s.HostMB)
	}
	peak()
	fmt.Fprintf(w, "%s on %s (%s), loaded in %.1f s, GPU memory %d MB\n", m.Spec.ID, rep.Device, orAuto(m.Spec.DType), rep.LoadS, rep.PeakGPUMB)
	ctx := context.Background()
	if _, _, err := m.GenerateTokens(ctx, decodeIDs["conv"], engine.GenOpts{MaxTokens: 2, Speculate: "off"}, nil); err != nil {
		return fmt.Errorf("warm-up: %w", err)
	}
	run := func(fixture, drafter string, ids []int32, opts engine.GenOpts) (basaltRun, error) {
		opts.Speculate = drafter
		_, st, err := m.GenerateTokens(ctx, ids, opts, nil)
		peak()
		r := basaltRun{Fixture: fixture, Drafter: drafter, Prompt: st.PromptTokens, Tokens: st.Tokens, PrefillMS: st.PrefillMS,
			DecodeMS: st.DecodeMS, TPS: st.TokPerSec, Drafted: st.Drafted, Accepted: st.Accepted, Stop: st.Stop}
		if st.PrefillMS > 0 {
			r.PrefillTP = float64(st.PromptTokens) / (st.PrefillMS / 1000)
		}
		runtime.GC()
		return r, err
	}
	fmt.Fprintf(w, "%-8s %-7s %7s %8s %10s %16s %6s\n", "fixture", "drafter", "tokens", "tok/s", "prefill/s", "drafts accepted", "stop")
	line := func(r basaltRun) {
		acc := ""
		if r.Drafted > 0 {
			acc = fmt.Sprintf("%d / %d", r.Accepted, r.Drafted)
		}
		fmt.Fprintf(w, "%-8s %-7s %7d %8.1f %10.0f %16s %6s\n", r.Fixture, r.Drafter, r.Tokens, r.TPS, r.PrefillTP, acc, r.Stop)
	}
	for _, dr := range drafters {
		var toks int
		var ms float64
		for _, d := range basaltDecode {
			r, err := run(d.name, dr, decodeIDs[d.name], engine.GenOpts{MaxTokens: d.maxNew, Temperature: d.temp, TopP: 0.95, TopK: 20})
			if err != nil {
				return fmt.Errorf("%s (drafter %s): %w", d.name, dr, err)
			}
			line(r)
			rep.Runs = append(rep.Runs, r)
			toks += r.Tokens
			ms += r.DecodeMS
		}
		if ms > 0 {
			rep.DecodeTPS[dr] = float64(toks) / (ms / 1000)
		}
		fmt.Fprintf(w, "%-8s %-7s %7d %8.1f\n", "overall", dr, toks, rep.DecodeTPS[dr])
	}
	rng := rand.New(rand.NewPCG(uint64(time.Now().UnixNano()), 1))
	for _, depth := range depths {
		n := 1
		if depth == basaltPrefillBase {
			n = 32
		}
		name := fmt.Sprintf("pp%d", depth)
		r, err := run(name, "off", basaltPrefillIDs(prefill, depth, rng), engine.GenOpts{MaxTokens: n, TopP: 0.95, TopK: 20})
		if err != nil {
			return fmt.Errorf("%s: %w", name, err)
		}
		line(r)
		rep.Runs = append(rep.Runs, r)
		rep.Prefill[strconv.Itoa(depth)] = r.PrefillTP
	}
	rep.NVFP4HostB = models.NVFP4HostBytes.Load()
	fmt.Fprintf(w, "peak GPU memory %d MB (driver), host %d MB\n", rep.PeakGPUMB, rep.HostMB)
	if jsonOut != "" {
		b, err := json.MarshalIndent(rep, "", "  ")
		if err != nil {
			return err
		}
		return os.WriteFile(jsonOut, b, 0o644)
	}
	return nil
}

func parseDepths(s string) ([]int, error) {
	var out []int
	for _, f := range strings.Split(s, ",") {
		f = strings.TrimSpace(strings.ToLower(f))
		if f == "" || f == "none" {
			continue
		}
		mul := 1
		if strings.HasSuffix(f, "k") {
			f, mul = strings.TrimSuffix(f, "k"), 1024
		}
		v, err := strconv.Atoi(f)
		if err != nil || v <= 0 {
			return nil, fmt.Errorf("bad prefill depth %q", f)
		}
		out = append(out, v*mul)
	}
	return out, nil
}
