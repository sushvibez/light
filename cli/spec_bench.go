package cli

import (
	"context"
	"errors"
	"fmt"
	"io"
	"os"
	"slices"
	"strings"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/engine"
	"github.com/sushvibez/light/models"
	"github.com/sushvibez/light/tensor"
)

// specPrompts are `light bench -spec`'s prompts: how often a draft is right
// depends on what is written.
var specPrompts = []struct{ name, text string }{
	{"code", "Write a Python class for a binary search tree with insert, delete, search and in-order traversal, with docstrings and type hints."},
	{"prose", benchPrompt},
	{"JSON", "Produce a JSON array of 12 fictional employees. Each has the fields id, name, email, department, salary, start_date and skills (a list of three). Output only the JSON."},
	{"reasoning", "A train leaves town A at 9:00 at 80 km/h. A second one leaves town B, 420 km away, at 9:45 towards A at 100 km/h. When and where do they meet? Reason step by step and check the result."},
	{"translation", "Translate into French, then into German: The committee met on Tuesday to discuss the new library. Several members worried about the cost, but everyone agreed that the old building was too small, that its roof leaked, and that the town's children deserved a better place to read."},
	{"list", "List 30 countries with their capital, their currency and one sentence about each."},
}

// specRun is one timed reply. Seconds run from the end of the prefill to the
// last token, the capture of the decode graphs included.
type specRun struct {
	ids               []int32
	seconds           float64
	drafted, accepted int
	gaveUp            bool
}

func (r specRun) tps() float64 {
	if r.seconds <= 0 {
		return 0
	}
	return float64(len(r.ids)-1) / r.seconds // the prefill gave the first token
}

// benchSpec times greedy decoding of e with each of the settings (engine's
// GenOpts.Speculate) against plain decoding on device dv, and checks that
// the tokens agree. It fails when they differ by more than rounding.
func benchSpec(w io.Writer, e engine.Entry, dv string, settings []string, tokens int, mf modelFlags) error {
	mf.device = dv
	rt := engine.NewRuntime()
	m, err := loadMeasured(rt, mf.spec(e))
	if err != nil {
		return err
	}
	defer func() { _ = rt.Unload() }()
	run := func(ids []int32, setting string, n int) (specRun, error) {
		_, st, err := m.GenerateTokens(context.Background(), ids, engine.GenOpts{MaxTokens: n, IgnoreEOS: true, Speculate: setting}, nil)
		return specRun{st.IDs, (st.TotalMS - st.PrefillMS) / 1000, st.Drafted, st.Accepted, st.DraftsOff}, err
	}
	fmt.Fprintf(w, "%s on %s (%s), greedy, %d tokens per prompt\n", m.Spec.ID, devLabel(m.Dev), orAuto(m.Spec.DType), tokens)
	fmt.Fprintf(w, "%-12s %-5s %9s %8s %18s  %s\n", "prompt", "spec", "tok/s", "speedup", "drafts accepted", "tokens")
	all := append([]string{"off"}, settings...)
	total := make([]specRun, len(all))
	bad := 0
	for i, p := range specPrompts {
		ids, err := m.PromptIDs([]engine.Message{{Role: "user", Content: p.text}}, engine.GenOpts{})
		if err != nil {
			return err
		}
		if i == 0 { // one-off costs: kernels, the head's weights
			for _, s := range all {
				r, err := run(ids, s, min(tokens, 24))
				if err != nil {
					return err
				}
				if s != "off" && s != "auto" && r.drafted == 0 {
					return fmt.Errorf("%s does not decode speculatively here (no MTP head, or not on this device)", m.Spec.ID)
				}
			}
		}
		var plain specRun
		for j, s := range all {
			r, err := run(ids, s, tokens)
			if err != nil {
				return err
			}
			if j == 0 {
				plain = r
			}
			verdict := ""
			if j > 0 {
				ok := false
				if verdict, ok, err = compareTokens(m, ids, plain.ids, r.ids); err != nil {
					return err
				}
				if !ok {
					bad++
				}
			}
			specLine(w, p.name, s, r, plain, verdict)
			t := &total[j]
			t.ids = append(t.ids, r.ids[1:]...)
			t.seconds += r.seconds
			t.drafted += r.drafted
			t.accepted += r.accepted
		}
	}
	for j := range total { // tps leaves out one token per run, which total never held
		total[j].ids = append(total[j].ids, 0)
	}
	for j, s := range all {
		specLine(w, "all", s, total[j], total[0], "")
	}
	if bad > 0 {
		return fmt.Errorf("%d speculative replies differ from plain decoding by more than rounding", bad)
	}
	return nil
}

func specLine(w io.Writer, name, setting string, r, plain specRun, verdict string) {
	speedup, accepted := "", ""
	if setting != "off" {
		if plain.tps() > 0 {
			speedup = fmt.Sprintf("%.2fx", r.tps()/plain.tps())
		}
		accepted = fmt.Sprintf("%d / %d", r.accepted, r.drafted)
		if r.drafted > 0 {
			accepted += fmt.Sprintf(" (%.0f%%)", 100*float64(r.accepted)/float64(r.drafted))
		}
		if r.gaveUp {
			verdict += "; stopped drafting"
		}
	}
	fmt.Fprintln(w, strings.TrimRight(fmt.Sprintf("%-12s %-5s %9.1f %8s %18s  %s", name, setting, r.tps(), speedup, accepted, verdict), " "))
}

// compareTokens says where got leaves plain. At BF16 a forward over several
// tokens may round differently from one over a single token, so a near-tie
// can fall the other way: a difference is accepted when the model's logits
// of the two tokens at that point are within a few roundings.
func compareTokens(m *engine.Model, prompt, plain, got []int32) (verdict string, ok bool, err error) {
	if slices.Equal(plain, got) {
		return "same", true, nil
	}
	i := 0
	for i < len(plain) && i < len(got) && plain[i] == got[i] {
		i++
	}
	if i == len(plain) || i == len(got) {
		return fmt.Sprintf("DIFFERENT LENGTH: %d, plain %d", len(got), len(plain)), false, nil
	}
	var in []int64
	for _, t := range slices.Concat(prompt, plain[:i]) {
		in = append(in, int64(t))
	}
	row, err := models.Prefill(m.LM, in, models.NewKVCache(m.LM.NumLayers()), m.Dev)
	if err != nil {
		return "", false, err
	}
	if row, err = row.To(device.CPU()); err != nil {
		return "", false, err
	}
	l, err := tensor.ToSlice[float32](row)
	if err != nil {
		return "", false, err
	}
	a, b := float64(l[plain[i]]), float64(l[got[i]])
	gap, limit := max(a-b, b-a), 0.001
	if m.Spec.DType == "bf16" {
		limit = max(a, b, 1) / 32 // 4 to 8 BF16 steps at the logit's size
	}
	if gap <= limit {
		return fmt.Sprintf("same to %d, then a near-tie (logits %.3f apart)", i, gap), true, nil
	}
	return fmt.Sprintf("DIFFERENT from token %d (logits %.3f apart)", i, gap), false, nil
}

// benchSpecDevices runs benchSpec on each device.
func benchSpecDevices(e engine.Entry, devices, settings []string, tokens int, mf modelFlags) error {
	if tokens < 2 {
		return errors.New("bench -spec wants at least 2 tokens")
	}
	for _, s := range settings {
		if s == "off" || s == "" {
			return errors.New("bench -spec compares with plain decoding: give auto, 1, 2 or 3, comma separated")
		}
		if err := engine.NewRuntime().SetSpeculate(s); err != nil {
			return err
		}
	}
	var errs []error
	for _, dv := range devices {
		if dv == "webgpu" {
			fmt.Fprintln(os.Stderr, "webgpu: no speculative decoding there")
			continue
		}
		if err := benchSpec(os.Stdout, e, dv, settings, tokens, mf); err != nil {
			errs = append(errs, fmt.Errorf("%s: %w", dv, err))
		}
	}
	return errors.Join(errs...)
}
