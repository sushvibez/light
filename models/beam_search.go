package models

import (
	"math"
	"sort"
)

// seq2seqBeam is transformers' _beam_search (generation/utils.py) for one
// sequence of an encoder-decoder: num_beams running hypotheses scored by
// summed log-probabilities, the top 2·num_beams continuations kept each
// step, those that hit </s> or max_length finished with the length
// penalty, the early-stopping heuristic of early_stopping False, True or
// "never". C is the model's decoder cache, branched with Clone when a beam
// splits (the caches must not share mutable state).
type seq2seqBeam[C any] struct {
	Start         int32 // the decoder start token
	EOS           int   // </s>: a continuation ending in it finishes
	MaxLen        int   // max_length: the whole sequence, start token included
	NumBeams      int   // ≥ 2
	LengthPenalty float64
	EarlyStopping string // "false", "true" or "never"

	NewCache func() C
	Clone    func(C) C
	// Scores decodes seq's last token with c (which holds the tokens before
	// it and is advanced) and returns the processed next-token
	// log-probabilities: log_softmax, then the logits processors.
	Scores func(c C, seq []int32) ([]float64, error)
}

type beamCand struct {
	score float64
	seq   []int32
	beam  int // parent running beam
	hit   bool
}

// run returns the best finished sequence, start token included.
func (d *seq2seqBeam[C]) run() ([]int32, error) {
	const neg = -1.0e9
	nb, maxLen, lp := d.NumBeams, d.MaxLen, d.LengthPenalty
	start := []int32{d.Start}
	run := make([][]int32, nb)
	runScore := make([]float64, nb)
	caches := make([]C, nb)
	for b := range nb {
		run[b] = start
		if b > 0 {
			runScore[b] = neg
		}
	}
	caches[0] = d.NewCache()
	fin := make([][]int32, nb)
	finScore := make([]float64, nb)
	finDone := make([]bool, nb)
	for b := range nb {
		finScore[b] = neg
		fin[b] = start
	}
	unsat := true
	keep := 2 * nb
	curLen := 1
	var rows [][]float64
	for {
		// Next-token log-probabilities of every running beam. The first
		// step's beams are all the start token: decode it once.
		rows = rows[:0]
		for b := range nb {
			if curLen == 1 && b > 0 {
				caches[b] = d.Clone(caches[0])
				rows = append(rows, append([]float64(nil), rows[0]...))
				continue
			}
			s, err := d.Scores(caches[b], run[b])
			if err != nil {
				return nil, err
			}
			rows = append(rows, s)
		}
		// The top 2·nb continuations over all beams.
		V := len(rows[0])
		type idx struct {
			v float64
			i int
		}
		all := make([]idx, 0, nb*V)
		for b, s := range rows {
			for t, v := range s {
				all = append(all, idx{v + runScore[b], b*V + t})
			}
		}
		sort.SliceStable(all, func(i, j int) bool { return all[i].v > all[j].v })
		cands := make([]beamCand, keep)
		allHit := true
		for k := range keep {
			b, t := all[k].i/V, all[k].i%V
			seq := append(append([]int32(nil), run[b]...), int32(t))
			hit := t == d.EOS || curLen+1 >= maxLen
			cands[k] = beamCand{score: all[k].v, seq: seq, beam: b, hit: hit}
			allHit = allHit && hit
		}
		// Running beams for the next step: the best that did not finish.
		order := make([]int, keep)
		for i := range order {
			order[i] = i
		}
		adj := func(i int) float64 {
			if cands[i].hit {
				return cands[i].score + neg
			}
			return cands[i].score
		}
		sort.SliceStable(order, func(i, j int) bool { return adj(order[i]) > adj(order[j]) })
		newRun := make([][]int32, nb)
		newCaches := make([]C, nb)
		for j := range nb {
			c := cands[order[j]]
			newRun[j], runScore[j] = c.seq, adj(order[j])
			newCaches[j] = d.Clone(caches[c.beam])
		}
		// Finished hypotheses: the top nb candidates that hit a stop,
		// length-penalised, merged with the kept ones.
		type hyp struct {
			score float64
			seq   []int32
			done  bool
		}
		merged := make([]hyp, 0, nb+keep)
		for b := range nb {
			merged = append(merged, hyp{finScore[b], fin[b], finDone[b]})
		}
		allDone := true
		for _, dn := range finDone {
			allDone = allDone && dn
		}
		for k, c := range cands {
			s := c.score / math.Pow(float64(curLen+1-1), lp)
			justDone := c.hit && k < nb
			if allDone && d.EarlyStopping == "true" {
				s += neg
			}
			if !unsat {
				s += neg
			}
			if !justDone {
				s += neg
			}
			merged = append(merged, hyp{s, c.seq, justDone})
		}
		sort.SliceStable(merged, func(i, j int) bool { return merged[i].score > merged[j].score })
		for b := range nb {
			fin[b], finScore[b], finDone[b] = merged[b].seq, merged[b].score, merged[b].done
		}
		run, caches = newRun, newCaches
		curLen++
		// Early-stop heuristic (early_stopping False / "never").
		best := float64(curLen - 1)
		if d.EarlyStopping == "never" && lp > 0 {
			best = float64(maxLen - 1)
		}
		bestRunning := runScore[0] / math.Pow(best, lp)
		worst := math.Inf(1)
		for b := range nb {
			worst = min(worst, finScore[b])
		}
		improvable := false
		for b := range nb {
			w := neg
			if finDone[b] {
				w = worst
			}
			improvable = improvable || bestRunning > w
		}
		unsat = unsat && improvable
		allDone = true
		for _, dn := range finDone {
			allDone = allDone && dn
		}
		if !unsat || allHit || (allDone && d.EarlyStopping == "true") {
			break
		}
	}
	return fin[0], nil
}
