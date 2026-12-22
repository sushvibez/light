package models

import (
	"fmt"
	"math/rand/v2"
	"regexp"
	"strconv"
	"strings"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/tensor"
	"github.com/sushvibez/light/tokenizer"
)

// AceMusicRequest is what a song starts from (options.validate_options).
type AceMusicRequest struct {
	Caption, Lyrics string
	// Score writes an ABC score before the music tokens (the release's
	// default).
	Score bool
	// Duration in seconds, 0 for the plan's choice; MaxDuration caps it
	// (0: 600 s).
	Duration, MaxDuration float64
	// Given plan values ("" lets the model choose).
	BPM, KeyScale, TimeSignature, Language string
	Seed                                   uint64
	// Sampling per stage ("plan", "abc", "music"); missing stages use the
	// release's defaults.
	Sampling map[string]AceMusicSampling
	// Progress, when set, hears each stage's progress.
	Progress func(stage string, tokens int)
}

// AceMusicSong is the language model's part of a song.
type AceMusicSong struct {
	PlanText    string // <think>…</think>
	Plan        AceMusicPlan
	Score       string // the ABC score, without its tags ("" when none)
	MusicTokens []int64
	Condition   AceMusicCondition
}

// aceVocab holds the ids the stages need.
type aceVocab struct {
	tok          tokenizer.Tokenizer
	first, last  int32 // music tokens <|00000|>, <|32767|>
	think        int32 // </think>
	textLimit    int32 // <|endoftext|>: the score stage writes text below it
	stops        map[int32]bool
	vocab        int
	musicAllowed func(int) bool
}

type aceIDer interface{ TokenToID(string) int32 }

func newAceVocab(tok tokenizer.Tokenizer, vocab int) (*aceVocab, error) {
	ider, ok := tok.(aceIDer)
	if !ok {
		return nil, fmt.Errorf("ace music: the tokenizer cannot look up tokens")
	}
	id := func(s string) int32 { return ider.TokenToID(s) }
	v := &aceVocab{tok: tok, first: id("<|00000|>"), last: id("<|32767|>"), think: id("</think>"), textLimit: id("<|endoftext|>"), vocab: vocab}
	if v.first < 0 || v.last-v.first+1 != AceMusicTokenVocab {
		return nil, fmt.Errorf("ace music: the tokenizer's music tokens are not 32768 contiguous ids (%d-%d)", v.first, v.last)
	}
	for _, r := range []int32{1, 17, 1024} {
		if id(fmt.Sprintf("<|%05d|>", r)) != v.first+r {
			return nil, fmt.Errorf("ace music: music token %d is out of place", r)
		}
	}
	if v.think < 0 || v.textLimit < 0 {
		return nil, fmt.Errorf("ace music: the tokenizer lacks </think> or <|endoftext|>")
	}
	if ids := tok.Encode("</think>"); len(ids) != 1 || ids[0] != v.think {
		return nil, fmt.Errorf("ace music: </think> does not encode as one token")
	}
	v.stops = map[int32]bool{}
	for _, s := range []string{"<|im_end|>", "<|endoftext|>"} {
		if i := id(s); i >= 0 {
			v.stops[i] = true
		}
	}
	v.musicAllowed = func(i int) bool { return (int32(i) >= v.first && int32(i) <= v.last) || v.stops[int32(i)] }
	return v, nil
}

func (v *aceVocab) encode(s string) []int64 {
	ids := v.tok.Encode(s)
	out := make([]int64, len(ids))
	for i, x := range ids {
		out[i] = int64(x)
	}
	return out
}

func (v *aceVocab) decode(ids []int32) string { return v.tok.Decode(ids) }

// Compose runs the stages for a request: the plan, the ABC score when
// asked, then the music tokens, with the release's retries (five plan
// attempts, three restarts of a music stage stuck on one token).
func (lm *AceMusicLM) Compose(tok tokenizer.Tokenizer, r AceMusicRequest) (*AceMusicSong, error) {
	v, err := newAceVocab(tok, lm.Cfg.VocabSize)
	if err != nil {
		return nil, err
	}
	sampling := map[string]AceMusicSampling{}
	for k, d := range AceMusicSamplingDefaults {
		sampling[k] = d
		if s, ok := r.Sampling[k]; ok {
			sampling[k] = s
		}
	}
	chat, err := AceMusicChatPrompt(r.Caption, r.Lyrics, r.Score)
	if err != nil {
		return nil, err
	}
	maximum := float64(AceMusicMaxSeconds)
	if r.MaxDuration > 0 {
		maximum = min(r.MaxDuration, AceMusicMaxSeconds)
	}
	given := map[string]string{}
	if r.BPM != "" {
		if f, err := strconv.ParseFloat(r.BPM, 64); err == nil && f == float64(int64(f)) {
			given["bpm"] = strconv.FormatInt(int64(f), 10)
		} else {
			given["bpm"] = r.BPM
		}
	}
	for k, s := range map[string]string{"keyscale": r.KeyScale, "timesignature": r.TimeSignature, "language": r.Language} {
		if s != "" {
			given[k] = s
		}
	}
	if r.Duration > 0 {
		given["duration"] = strconv.FormatFloat(min(r.Duration, maximum), 'g', 15, 64)
	}
	musicLimit, err := aceMusicBudget(map[bool]float64{true: min(r.Duration, maximum), false: maximum}[r.Duration > 0])
	if err != nil {
		return nil, err
	}

	// The plan: up to five attempts, each forcing the given fields.
	song := &AceMusicSong{}
	planPrefix := v.encode(chat)
	allText := func(i int) bool { return int32(i) < v.first || int32(i) > v.last }
	var plan AceMusicPlan
	for attempt := 0; ; attempt++ {
		if attempt >= 5 {
			return nil, fmt.Errorf("ace music: no usable plan after 5 attempts: %w", err)
		}
		var ids []int32
		if b, ok := given["bpm"]; ok {
			ids = aceIDs32(v.encode("<think>\nbpm: " + b + "\n"))
		}
		seed := r.Seed + uint64(attempt)*aceCotRetrySeedStride
		var text string
		for corrections := 0; ; corrections++ {
			stop, err := lm.sampleStage(v, "plan", planPrefix, &ids, sampling["plan"], seed, aceStageLimitPlan, allText, r.Progress)
			if err != nil {
				return nil, err
			}
			if stop == v.think && (len(ids) == 0 || ids[len(ids)-1] != v.think) {
				ids = append(ids, v.think)
			}
			text = v.decode(ids)
			if i := strings.Index(text, "</think>"); i >= 0 {
				text = text[:i+len("</think>")]
			} else {
				text = ""
				break
			}
			forced := aceGivenPlanPrefix(text, given)
			if forced == "" {
				break
			}
			if corrections >= len(given) {
				return nil, fmt.Errorf("ace music: the model did not keep the given plan fields")
			}
			ids = aceIDs32(v.encode(forced))
		}
		if text == "" {
			err = fmt.Errorf("the plan was not closed")
			continue
		}
		if plan, err = ParseAceMusicPlan(text); err != nil {
			continue
		}
		var dur float64
		if dur, err = aceDurationSeconds(plan, maximum, r.Duration > 0); err != nil {
			continue
		}
		song.PlanText = text
		song.Condition = AceMusicCondition{
			Caption: plan.Caption, Lyrics: r.Lyrics, DurationSeconds: dur,
			BPM: plan.BPM, TimeSignature: plan.TimeSignature, KeyScale: plan.KeyScale, VocalLanguage: plan.Language,
		}
		if song.Condition.Caption == "" {
			song.Condition.Caption = r.Caption
		}
		break
	}
	song.Plan = plan

	// The score, then the music tokens.
	musicPrefix := v.encode(chat + song.PlanText + "\n\n")
	if r.Score {
		prefix := v.encode(chat + song.PlanText + "\n<abc>\n")
		var ids []int32
		below := func(i int) bool { return int32(i) < v.textLimit }
		if _, err := lm.sampleStage(v, "abc", prefix, &ids, sampling["abc"], r.Seed, aceStageLimitScore, below, r.Progress); err != nil {
			return nil, err
		}
		score := v.decode(ids)
		if i := strings.Index(score, "</abc>"); i >= 0 {
			score = score[:i+len("</abc>")]
		} else if c := aceCompletedScorePrefix(score); c != "" {
			score = c + "\n</abc>"
		} else {
			score = ""
		}
		if score != "" {
			song.Score = strings.TrimSuffix(score, "</abc>")
			for k, val := range aceScoreMetas(song.Score) {
				if _, ok := given[k]; ok {
					continue
				}
				switch k {
				case "bpm":
					song.Condition.BPM = val
				case "keyscale":
					song.Condition.KeyScale = val
				case "timesignature":
					song.Condition.TimeSignature = val
				}
			}
			musicPrefix = append(prefix, v.encode(score+"\n\n")...)
		} else {
			chatNo, _ := AceMusicChatPrompt(r.Caption, r.Lyrics, false)
			musicPrefix = v.encode(chatNo + song.PlanText + "\n\n")
		}
	}
	limit := musicLimit
	for recovery := 0; ; recovery++ {
		var ids []int32
		_, err := lm.sampleStage(v, "music", musicPrefix, &ids, sampling["music"], r.Seed+1+uint64(recovery), limit, v.musicAllowed, r.Progress)
		if err != nil {
			return nil, err
		}
		codes := make([]int64, 0, len(ids))
		run, prev := 0, int32(-1)
		stuck := false
		repeat := aceRepeatLimit
		if !(sampling["music"].Penalty > 1 && sampling["music"].Window > 0) {
			repeat = aceRepeatUnpenalized
		}
		for _, t := range ids {
			if t == prev {
				run++
			} else {
				run, prev = 1, t
			}
			if run >= repeat {
				stuck = true
				break
			}
			if t >= v.first && t <= v.last {
				codes = append(codes, int64(t-v.first))
			}
		}
		if stuck && recovery < aceRepeatRecoveries {
			continue
		}
		if len(codes) == 0 {
			return nil, fmt.Errorf("ace music: the language model wrote no music tokens")
		}
		song.MusicTokens = codes
		break
	}
	return song, nil
}

// sampleStage prefills prefix + ids, then samples up to limit − len(ids)
// tokens of one stage into ids, and returns the stop token (−1 at the
// limit).
func (lm *AceMusicLM) sampleStage(v *aceVocab, stage string, prefix []int64, ids *[]int32, s AceMusicSampling, seed uint64, limit int, allowed func(int) bool, progress func(string, int)) (int32, error) {
	all := append(append([]int64(nil), prefix...), aceIDs64(*ids)...)
	remaining := min(limit-len(*ids), aceLoopContext-len(all))
	if remaining <= 0 {
		return -1, nil
	}
	rng := rand.New(rand.NewPCG(seed, map[string]uint64{"plan": 1, "abc": 2, "music": 3}[stage]))
	cache := NewKVCache(lm.NumLayers())
	history := append([]int32(nil), *ids...)
	logits, err := lm.lastLogits(all, cache)
	if err != nil {
		return -1, err
	}
	for n := 0; n < remaining; n++ {
		t := acePick(aceStageProbs(logits, allowed, s, history), rng)
		history = append(history, t)
		*ids = append(*ids, t)
		if progress != nil {
			progress(stage, len(*ids))
		}
		switch stage {
		case "music":
			if v.stops[t] {
				return t, nil
			}
		case "abc":
			if strings.Contains(v.decode((*ids)[max(0, len(*ids)-8):]), "</abc>") {
				return t, nil
			}
			if v.stops[t] || t == v.think {
				return t, nil
			}
		default:
			if v.stops[t] || t == v.think {
				return t, nil
			}
		}
		if n+1 < remaining {
			if logits, err = lm.lastLogits([]int64{int64(t)}, cache); err != nil {
				return -1, err
			}
		}
	}
	return -1, nil
}

// lastLogits runs ids on the cache and returns the last position's logits.
func (lm *AceMusicLM) lastLogits(ids []int64, cache *KVCache) ([]float32, error) {
	x, err := tensor.New(ids, []int{1, len(ids)}, device.CPU())
	if err != nil {
		return nil, err
	}
	if x, err = x.To(lm.TokenEmb.Weight.Device()); err != nil {
		return nil, err
	}
	lm.lastOnly = true
	out, err := lm.ForwardWithCache(x, cache)
	lm.lastOnly = false
	if err != nil {
		return nil, err
	}
	if out, err = out.To(device.CPU()); err != nil {
		return nil, err
	}
	all := tensor.MustSlice[float32](out)
	V := out.Dim(out.Rank() - 1)
	return append([]float32(nil), all[len(all)-V:]...), nil
}

var aceScoreHeader = regexp.MustCompile(`(?m)^K:[^\n]*\n`)

// aceCompletedScorePrefix is stages.completed_abc_prefix: an unclosed score
// up to its last bar line, or "" when it has no complete bar.
func aceCompletedScorePrefix(text string) string {
	h := aceScoreHeader.FindStringIndex(text)
	if h == nil {
		return ""
	}
	body := text[h[1]:]
	notation := aceScoreExcluded.ReplaceAllStringFunc(body, func(m string) string { return strings.Repeat(" ", len(m)) })
	end := -1
	for _, m := range aceScoreBar.FindAllStringIndex(notation, -1) {
		end = m[1]
	}
	if end < 0 || !aceScoreNote.MatchString(notation[:end]) {
		return ""
	}
	return text[:h[1]+end]
}

var (
	aceScoreExcluded = regexp.MustCompile(`(?m)^\s*(?:%|[A-Za-z]:).*?$|"[^"\n]*"|%[^\n]*`)
	aceScoreBar      = regexp.MustCompile(`\|(?:\||\]|:)?|:\|`)
	aceScoreNote     = regexp.MustCompile(`[A-Ga-gzZ]`)
)

func aceIDs32(v []int64) []int32 {
	out := make([]int32, len(v))
	for i, x := range v {
		out[i] = int32(x)
	}
	return out
}

func aceIDs64(v []int32) []int64 {
	out := make([]int64, len(v))
	for i, x := range v {
		out[i] = int64(x)
	}
	return out
}
