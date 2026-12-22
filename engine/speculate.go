package engine

import (
	"context"
	"errors"
	"fmt"
	"log"
	"strings"
	"time"

	"github.com/sushvibez/light/models"
	"github.com/sushvibez/light/tensor"
)

// parseSpeculate reads a GenOpts.Speculate: whether to draft, and the drafts
// per round (0: adaptive).
func parseSpeculate(s string) (drafts int, on bool, err error) {
	switch s {
	case "", "off":
		return 0, false, nil
	case "auto":
		return 0, true, nil
	case "1", "2", "3":
		return int(s[0] - '0'), true, nil
	}
	return 0, false, fmt.Errorf("engine: speculative decoding %q: off, auto, or 1 to %d drafts", s, models.MaxSpecDrafts)
}

// SetSpeculate sets GenOpts.Speculate for the requests that leave it empty.
func (r *Runtime) SetSpeculate(s string) error {
	if _, _, err := parseSpeculate(s); err != nil {
		return err
	}
	r.mu.Lock()
	r.speculate = s
	r.mu.Unlock()
	return nil
}

// Speculate is what SetSpeculate set.
func (r *Runtime) Speculate() string {
	r.mu.Lock()
	defer r.mu.Unlock()
	return r.speculate
}

// specModel is the model to decode speculatively with, its MTP head loaded
// (on the first call), or nil: the model has no head, or it cannot be used
// here, which is logged once and not tried again.
func (m *Model) specModel() *models.Qwen35 {
	if m.specOff {
		return nil
	}
	lm, ok := m.LM.(*models.Qwen35)
	err := models.ErrNoMTP
	if ok && m.Spec.GGUF == "" {
		if err = m.loadTower(func() error { return lm.LoadMTP(m.Spec.Repo) }); err == nil {
			err = lm.SpecOK()
		}
	}
	if err != nil {
		m.specOff = true
		if _, mimo := m.LM.(*models.Llama); !mimo || !errors.Is(err, models.ErrNoMTP) {
			log.Printf("engine: no speculative decoding: %v", err)
		}
		return nil
	}
	return lm
}

// generateMTP is generate through Qwen35.Speculate: the same sampler on the
// same model's logits, fewer forwards when drafts are accepted.
func (m *Model) generateMTP(ctx context.Context, lm *models.Qwen35, prompt []int64, drafts int, opts GenOpts, sample models.SampleOpts, onToken func(string), st Stats) (string, Stats, error) {
	var gen []int32
	var out strings.Builder
	flush := m.flusher(&gen, &out, onToken)
	t0 := time.Now()
	t1 := t0
	ms := func(from time.Time) float64 { return float64(time.Since(from).Microseconds()) / 1000 }
	st.Stop = "length"
	o := models.SpecOptions{MaxNew: opts.MaxTokens, Drafts: drafts,
		Prefilled: func() { st.PrefillMS, t1 = ms(t0), time.Now() },
		Emit: func(tok int64) bool {
			if ctx.Err() != nil {
				st.Stop = "cancel"
				return false
			}
			st.TotalMS = ms(t0)
			if st.FirstTokenMS == 0 {
				st.FirstTokenMS = st.TotalMS
			}
			if m.eos[tok] && !opts.IgnoreEOS {
				st.Stop = "eos"
				return false
			}
			gen = append(gen, int32(tok))
			st.Tokens++
			flush(false)
			return true
		}}
	if sample.Temperature != 0 {
		o.Sample = func(row *tensor.Tensor) (int64, error) {
			t, err := m.sampleDevice(row, sample)
			return int64(t), err
		}
	}
	ss, err := lm.Speculate(prompt, o)
	flush(true)
	st.Drafted, st.Accepted, st.DraftsOff, st.IDs = ss.Drafted, ss.Accepted, ss.Off, gen
	if err != nil {
		return out.String(), st, fmt.Errorf("speculative decode: %w", err)
	}
	if st.DecodeMS = ms(t1); st.DecodeMS > 0 {
		st.TokPerSec = float64(st.Tokens) / (st.DecodeMS / 1000)
	}
	return out.String(), st, nil
}
