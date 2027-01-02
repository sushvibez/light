package models

import (
	"fmt"
	"math"
	"math/rand/v2"
	"regexp"
	"runtime"
	"slices"
	"sort"
	"strconv"
	"strings"
	"sync"
)

// ACE Music's language-model stages (acemusic/lm/contract.py, lm/stages.py,
// backend/pytorch/lm_transformers.py): a YAML plan inside <think>…</think>,
// an optional ABC score inside <abc>…</abc>, then the music tokens
// <|00000|>…<|32767|> at 25 a second.

const (
	aceSystemPrompt        = "# Instruction\nGenerate audio semantic tokens based on the given conditions:\n\n"
	AceMusicTokenVocab     = 32768
	AceMusicMaxSeconds     = 600
	aceMinAutoSeconds      = 30
	acePromptCharLimit     = 4096
	aceRepeatLimit         = 16
	aceRepeatUnpenalized   = 10 * AceMusicFrameRate
	aceRepeatRecoveries    = 3
	aceCotRetrySeedStride  = 1_000_003
	aceStageLimitPlan      = 1024
	aceStageLimitScore     = 8192
	aceBidiAndBOMCharacter = "\ufeff\u200b\u200c\u200d\u200e\u200f\u061c\u202a\u202b\u202c\u202d\u202e\u2066\u2067\u2068\u2069"
)

// AceMusicSampling is one stage's sampling recipe (options.SAMPLING_DEFAULTS).
type AceMusicSampling struct {
	Temperature float64
	TopK        int
	TopP        float64
	Penalty     float64 // window repetition penalty
	Window      int
}

// AceMusicSamplingDefaults are the release's recipes for the plan, the ABC
// score and the music tokens.
var AceMusicSamplingDefaults = map[string]AceMusicSampling{
	"plan":  {Temperature: 1.0, TopK: 30, TopP: 0.9, Penalty: 1.0, Window: 0},
	"abc":   {Temperature: 0.7, TopK: 30, TopP: 0.9, Penalty: 1.005, Window: 100},
	"music": {Temperature: 1.0, TopK: 100, TopP: 0.95, Penalty: 1.2, Window: 50},
}

func aceStripLineMarks(s string) string {
	return strings.TrimSpace(strings.Trim(strings.TrimSpace(s), aceBidiAndBOMCharacter))
}

var (
	aceStarTag  = regexp.MustCompile(`^\[\s*\*\s*\]$`)
	aceTagsOnly = regexp.MustCompile(`^(?:\[\d{1,2}:\d{2}\]\s*)*(?:\[[^]]+\]\s*)+$`)
)

// aceInstrumentalLyric reports lyrics with no sung line: empty, or only
// [section] tags and timestamps.
func aceInstrumentalLyric(text string) bool {
	if aceStripLineMarks(text) == "" {
		return true
	}
	for _, line := range strings.Split(text, "\n") {
		s := aceStripLineMarks(line)
		if s == "" || aceStarTag.MatchString(s) || aceTagsOnly.MatchString(s) {
			continue
		}
		return false
	}
	return true
}

// aceUserPrompt is contract.prepare_user_prompt: the caption and lyrics with
// their headings, cut at 4096 characters.
func aceUserPrompt(caption, lyrics string) (string, error) {
	caption = strings.TrimSpace(strings.TrimLeft(caption, "\ufeff"))
	if caption == "" {
		return "", fmt.Errorf("ace music: the caption is empty")
	}
	l := strings.TrimLeft(lyrics, "\ufeff")
	l = strings.ReplaceAll(strings.ReplaceAll(l, "\r\n", "\n"), "\r", "\n")
	lines := strings.Split(l, "\n")
	if strings.HasSuffix(l, "\n") { // Python's splitlines drops the empty last piece
		lines = lines[:len(lines)-1]
	}
	for i := range lines {
		lines[i] = strings.TrimSpace(lines[i])
	}
	l = strings.Join(lines, "\n")
	if aceInstrumentalLyric(l) {
		l = "[Instrumental]"
	}
	p := "# Caption\n" + caption + "\n\n# Lyric\n" + l + "\n"
	if r := []rune(p); len(r) > acePromptCharLimit {
		p = string(r[:acePromptCharLimit])
	}
	return p, nil
}

// AceMusicChatPrompt is the prompt every stage continues: the system and
// user turns of the trained template, with the score switch.
func AceMusicChatPrompt(caption, lyrics string, abc bool) (string, error) {
	user, err := aceUserPrompt(caption, lyrics)
	if err != nil {
		return "", err
	}
	user += "\n\n# Reference\nnone\nuse_abc: " + strconv.FormatBool(abc)
	return "<|im_start|>system\n" + strings.TrimRight(aceSystemPrompt, " \t\n") + "<|im_end|>\n" +
		"<|im_start|>user\n" + user + "<|im_end|>\n" +
		"<|im_start|>assistant\n", nil
}

// acePenalize is the window repetition penalty: a token's logit is divided
// by penalty^n (multiplied when negative), n its count among the last
// `window` tokens of the stage.
func acePenalize(logits []float32, history []int32, penalty float64, window int) {
	if window == 0 || penalty == 1 || len(history) == 0 {
		return
	}
	counts := map[int32]int{}
	for _, t := range history[max(0, len(history)-window):] {
		counts[t]++
	}
	for t, n := range counts {
		f := float32(math.Pow(penalty, float64(n)))
		if v := logits[t]; v < 0 {
			logits[t] = v * f
		} else {
			logits[t] = v / f
		}
	}
}

// aceSortedPositive returns the positive values of probs in ascending
// order, by an LSD radix sort of their bits (a positive float32 orders as
// its bits do): about 20x faster than slices.Sort on a 280k vocabulary.
// ok is false when a value is negative or NaN (the caller sorts instead).
func aceSortedPositive(probs []float32) (vals []float32, ok bool) {
	keys := make([]uint32, 0, len(probs))
	for _, p := range probs {
		switch {
		case p > 0:
			keys = append(keys, math.Float32bits(p))
		case !(p == 0): // negative or NaN
			return nil, false
		}
	}
	if len(keys) == 0 {
		return nil, true
	}
	tmp := make([]uint32, len(keys))
	for shift := 0; shift < 32; shift += 8 {
		var count [257]int
		for _, k := range keys {
			count[(k>>shift&0xff)+1]++
		}
		if count[(keys[0]>>shift&0xff)+1] == len(keys) {
			continue // one bucket: the pass would not move anything
		}
		for i := 1; i < 257; i++ {
			count[i] += count[i-1]
		}
		for _, k := range keys {
			b := k >> shift & 0xff
			tmp[count[b]] = k
			count[b]++
		}
		keys, tmp = tmp, keys
	}
	vals = make([]float32, len(keys))
	for i, k := range keys {
		vals[i] = math.Float32frombits(k)
	}
	return vals, true
}

// aceTruncate is top-k (ties by lowest id), renormalized, then top-p
// (keeping the token that crosses the threshold and always the first), in
// place on probabilities.
func aceTruncate(probs []float32, topP float64, topK int) {
	n := len(probs)
	limit := n
	if topK > 0 {
		limit = min(topK, n)
	}
	if limit == n && topP >= 1 {
		return
	}
	var order []int
	var total float32
	if limit < n {
		// Only the top limit tokens can be kept: select them (ties by lowest
		// id) instead of sorting the whole vocabulary. The total is the same
		// sum over the values in descending order.
		var thr float32
		if vals, ok := aceSortedPositive(probs); ok {
			// Zeros add nothing to the sum and sort below every positive value:
			// the same total and cut as sorting the whole vocabulary.
			for i := len(vals) - 1; i >= 0; i-- {
				total += vals[i]
			}
			if len(vals) >= limit {
				thr = vals[len(vals)-limit]
			}
		} else {
			vals := slices.Clone(probs)
			slices.Sort(vals)
			for i := n - 1; i >= 0; i-- {
				total += vals[i]
			}
			thr = vals[n-limit]
		}
		order = make([]int, 0, limit)
		for i, p := range probs {
			if p > thr {
				order = append(order, i)
			}
		}
		for i, p := range probs {
			if len(order) == limit {
				break
			}
			if p == thr {
				order = append(order, i)
			}
		}
		sort.Slice(order, func(a, b int) bool {
			pa, pb := probs[order[a]], probs[order[b]]
			return pa > pb || pa == pb && order[a] < order[b]
		})
	} else {
		order = make([]int, n)
		for i := range order {
			order[i] = i
		}
		sort.SliceStable(order, func(a, b int) bool { return probs[order[a]] > probs[order[b]] })
		for _, i := range order {
			total += probs[i]
		}
	}
	keep := make([]bool, len(order))
	var before float32
	for r, i := range order {
		k := r < limit
		if topP < 1 {
			k = k && (before < float32(topP)*total || r == 0)
		}
		keep[r] = k
		before += probs[i]
	}
	var kept float32
	for r, i := range order {
		if keep[r] {
			kept += probs[i]
		}
	}
	out := make([]float32, n)
	for r, i := range order {
		if keep[r] {
			out[i] = probs[i] / kept
		}
	}
	copy(probs, out)
}

// aceStageProbs is the distribution a stage samples from (pick before the
// multinomial draw): mask, penalty, temperature, softmax, truncation.
func aceStageProbs(logits []float32, allowed func(int) bool, s AceMusicSampling, history []int32) []float32 {
	return aceStageProbsMask(logits, aceAllowedMask(allowed, len(logits)), s, history)
}

// aceAllowedMask is allowed over a vocabulary of n tokens, looked up once a
// stage instead of once a token.
func aceAllowedMask(allowed func(int) bool, n int) []bool {
	mask := make([]bool, n)
	for i := range mask {
		mask[i] = allowed(i)
	}
	return mask
}

// aceStageProbsMask is aceStageProbs with the allowed tokens as a mask. The
// exponentials are computed in parallel chunks; every value and the sum
// (in index order) are the same as computed one by one.
func aceStageProbsMask(logits []float32, allowed []bool, s AceMusicSampling, history []int32) []float32 {
	l := slices.Clone(logits)
	for i := range l {
		if !allowed[i] {
			l[i] = float32(math.Inf(-1))
		}
	}
	acePenalize(l, history, s.Penalty, s.Window)
	t := float32(max(s.Temperature, 1e-5))
	peak := float32(math.Inf(-1))
	for i := range l {
		l[i] /= t
		peak = max(peak, l[i])
	}
	p := make([]float32, len(l))
	e := make([]float64, len(l))
	aceParallel(len(l), func(lo, hi int) {
		for i := lo; i < hi; i++ {
			v := math.Exp(float64(l[i] - peak))
			e[i], p[i] = v, float32(v)
		}
	})
	var sum float64
	for _, v := range e {
		sum += v
	}
	aceParallel(len(p), func(lo, hi int) {
		for i := lo; i < hi; i++ {
			p[i] = float32(float64(p[i]) / sum)
		}
	})
	aceTruncate(p, s.TopP, s.TopK)
	return p
}

// aceWorkers is how many goroutines aceParallel may use (tests raise it).
var aceWorkers = func() int { return runtime.GOMAXPROCS(0) }

// aceParallel runs f over [0, n) in chunks on up to aceWorkers goroutines
// (inline for small n).
func aceParallel(n int, f func(lo, hi int)) {
	const chunk = 1 << 15
	workers := min(aceWorkers(), (n+chunk-1)/chunk)
	if workers <= 1 {
		f(0, n)
		return
	}
	var wg sync.WaitGroup
	per := (n + workers - 1) / workers
	for lo := 0; lo < n; lo += per {
		wg.Add(1)
		go func(lo, hi int) {
			defer wg.Done()
			f(lo, hi)
		}(lo, min(n, lo+per))
	}
	wg.Wait()
}

// acePick draws one token from a stage distribution.
func acePick(probs []float32, rng *rand.Rand) int32 {
	var total float64
	for _, p := range probs {
		total += float64(p)
	}
	u := rng.Float64() * total
	last := int32(-1)
	for i, p := range probs {
		if p <= 0 {
			continue
		}
		last = int32(i)
		if u -= float64(p); u < 0 {
			return int32(i)
		}
	}
	return last
}

// AceMusicPlan is the plan's fields as parse_cot_metadata reads them; ""
// means not written.
type AceMusicPlan struct {
	Caption, BPM, KeyScale, TimeSignature, Duration, Language string
}

var acePlanField = regexp.MustCompile(`(?m)^([a-z][a-z_]*):(.*)$`)

// aceYAMLScalar reads a flow scalar the way PyYAML's safe_load does for the
// values a plan holds: quoted strings, or plain text folded over indented
// continuation lines.
func aceYAMLScalar(first string, more []string) string {
	v := strings.TrimSpace(first)
	for _, m := range more {
		if t := strings.TrimSpace(m); t != "" {
			v += " " + t
		}
	}
	if len(v) >= 2 && v[0] == '\'' && v[len(v)-1] == '\'' {
		return strings.ReplaceAll(v[1:len(v)-1], "''", "'")
	}
	if len(v) >= 2 && v[0] == '"' && v[len(v)-1] == '"' {
		if u, err := strconv.Unquote(v); err == nil {
			return u
		}
		return v[1 : len(v)-1]
	}
	return v
}

// ParseAceMusicPlan reads the fields of a plan (with or without its
// <think> tags). Values PyYAML would read as null ("", "~", "null") or "N/A"
// are left empty; captions "n/a" / "none" / "null" too.
func ParseAceMusicPlan(text string) (AceMusicPlan, error) {
	body := strings.TrimSpace(strings.ReplaceAll(strings.ReplaceAll(text, "<think>", ""), "</think>", ""))
	lines := strings.Split(body, "\n")
	vals := map[string]string{}
	for i := 0; i < len(lines); i++ {
		m := acePlanField.FindStringSubmatch(lines[i])
		if m == nil {
			if strings.TrimSpace(lines[i]) == "" {
				continue
			}
			return AceMusicPlan{}, fmt.Errorf("ace music: the plan is not a YAML mapping at %q", lines[i])
		}
		j := i + 1
		for j < len(lines) && (strings.HasPrefix(lines[j], " ") || strings.HasPrefix(lines[j], "\t")) {
			j++
		}
		if _, dup := vals[m[1]]; dup {
			return AceMusicPlan{}, fmt.Errorf("ace music: the plan has two %s fields", m[1])
		}
		vals[m[1]] = aceYAMLScalar(m[2], lines[i+1:j])
		i = j - 1
	}
	get := func(k string) string {
		switch v := vals[k]; v {
		case "", "~", "null", "Null", "NULL", "N/A":
			return ""
		default:
			return v
		}
	}
	p := AceMusicPlan{
		Caption: get("caption"), BPM: get("bpm"), KeyScale: get("keyscale"),
		TimeSignature: get("timesignature"), Duration: get("duration"), Language: get("language"),
	}
	switch strings.ToLower(p.Caption) {
	case "n/a", "none", "null":
		p.Caption = ""
	}
	return p, nil
}

// aceDurationSeconds is the plan's duration as the music stage uses it:
// clamped to [30 s, the ceiling] when the model chose it.
func aceDurationSeconds(p AceMusicPlan, ceiling float64, given bool) (float64, error) {
	d, err := strconv.ParseFloat(p.Duration, 64)
	if err != nil || math.IsNaN(d) || math.IsInf(d, 0) {
		return 0, fmt.Errorf("ace music: the plan's duration %q is not a number", p.Duration)
	}
	if !given {
		d = max(aceMinAutoSeconds, min(d, ceiling))
	}
	return min(d, ceiling), nil
}

// aceMusicBudget is the music stage's token ceiling for a duration.
func aceMusicBudget(seconds float64) (int, error) {
	if !(seconds > 0 && seconds <= AceMusicMaxSeconds) {
		return 0, fmt.Errorf("ace music: duration %g s (0 to %d)", seconds, AceMusicMaxSeconds)
	}
	n := int(math.Floor(seconds * AceMusicFrameRate))
	if n < 2 {
		return 0, fmt.Errorf("ace music: duration %g s is too short", seconds)
	}
	return n, nil
}

var acePlanPrefixFields = []string{"bpm", "caption", "duration", "keyscale", "language", "timesignature"}

// aceGivenPlanPrefix is stages.given_plan_prefix: the plan cut where it
// departs from a given field, with that field written as given, or "" when
// every given field reads as given.
func aceGivenPlanPrefix(text string, given map[string]string) string {
	type field struct {
		at         int
		key, value string
	}
	var fields []field
	for _, m := range acePlanField.FindAllStringSubmatchIndex(text, -1) {
		fields = append(fields, field{m[0], text[m[2]:m[3]], strings.TrimSpace(text[m[4]:m[5]])})
	}
	rank := func(k string) int { return slices.Index(acePlanPrefixFields, k) }
	for _, key := range acePlanPrefixFields {
		want, ok := given[key]
		if !ok {
			continue
		}
		cut := -1
		for _, f := range fields {
			if f.key == key {
				if f.value == want {
					cut = -2
				} else {
					cut = f.at
				}
				break
			}
		}
		if cut == -2 {
			continue
		}
		if cut == -1 {
			cut = strings.Index(text, "</think>")
			for _, f := range fields {
				if r := rank(f.key); r > rank(key) && (cut < 0 || f.at < cut) {
					cut = f.at
				}
			}
			if cut < 0 {
				cut = len(text)
			}
		}
		return text[:cut] + key + ": " + want + "\n"
	}
	return ""
}

var (
	aceABCKey   = regexp.MustCompile(`(?m)^K:\s*([A-G])([#b]?)(m|min|minor|maj|major)?\s*$`)
	aceABCMetre = regexp.MustCompile(`(?m)^M:\s*(\d+)/(\d+)\s*$`)
	aceABCTempo = regexp.MustCompile(`(?m)^Q:\s*(\d+)/(\d+)\s*=\s*(\d+(?:\.\d+)?)\s*$`)
)

// aceScoreMetas is options.score_metas: key, metre and tempo of an ABC
// score, spelled as the plan spells them.
func aceScoreMetas(abc string) map[string]string {
	out := map[string]string{}
	if k := aceABCKey.FindStringSubmatch(abc); k != nil {
		mode := "major"
		if k[3] == "m" || k[3] == "min" || k[3] == "minor" {
			mode = "minor"
		}
		out["keyscale"] = k[1] + strings.ReplaceAll(k[2], "b", "♭") + " " + mode
	}
	if m := aceABCMetre.FindStringSubmatch(abc); m != nil {
		out["timesignature"] = m[1]
	}
	if q := aceABCTempo.FindStringSubmatch(abc); q != nil {
		num, _ := strconv.Atoi(q[1])
		den, _ := strconv.Atoi(q[2])
		v, _ := strconv.ParseFloat(q[3], 64)
		bpm := v * 4 * float64(num) / float64(den)
		if bpm == math.Trunc(bpm) {
			out["bpm"] = strconv.FormatInt(int64(bpm), 10)
		} else {
			out["bpm"] = strconv.FormatFloat(math.Round(bpm*10)/10, 'f', -1, 64)
		}
	}
	return out
}
