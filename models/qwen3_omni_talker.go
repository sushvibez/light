package models

import (
	"fmt"
	"math"
	"sort"
	"strconv"
	"strings"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/nn"
	"github.com/sushvibez/light/ops"
	"github.com/sushvibez/light/tensor"
)

// Qwen3OmniTalkerConfig holds the talker's codec ids and how it reads the
// thinker.
type Qwen3OmniTalkerConfig struct {
	NumCodeGroups     int
	AcceptHiddenLayer int // the thinker hidden_states index the talker reads for media positions
	CodecEOS          int64
	CodecNothink      int64
	CodecThinkBos     int64
	CodecThinkEos     int64
	CodecPad          int64
	CodecBos          int64
	Speakers          map[string]int64
	// Token ids its MRoPE positions use (the talker's own config).
	AudioStart, Audio, Image, Video, VisionStart int64
	PositionPerSecond                            float64
}

// Qwen3OmniTalker is the speech half of Qwen3-Omni: the talker decoder
// (MoE with a gated shared expert, interleaved MRoPE; TokenEmb is its codec
// embedding, LMHead its codec head), the projections from the thinker's
// width, and the code predictor (a dense Qwen3 decoder with one embedding
// and one head per residual code group).
type Qwen3OmniTalker struct {
	Cfg                Qwen3OmniTalkerConfig
	LM                 *Llama
	TextFC1, TextFC2   *nn.Linear // text_projection
	HiddenFC1, HiddFC2 *nn.Linear // hidden_projection
	Predictor          *Llama
	PredEmbed          []*nn.Embedding // NumCodeGroups-1
	PredHead           []*nn.Linear    // NumCodeGroups-1
}

func loadQwen3OmniTalker(hf qwen3OmniHF, t map[string]*tensor.Tensor, dev device.Device, wdt dtype.DType) (*Qwen3OmniTalker, error) {
	tc := hf.TalkerConfig
	k := &Qwen3OmniTalker{Cfg: Qwen3OmniTalkerConfig{
		NumCodeGroups: tc.NumCodeGroups, AcceptHiddenLayer: tc.AcceptHiddenLayer, CodecEOS: tc.CodecEOS,
		CodecNothink: tc.CodecNothink, CodecThinkBos: tc.CodecThinkBos, CodecThinkEos: tc.CodecThinkEos,
		CodecPad: tc.CodecPad, CodecBos: tc.CodecBos, Speakers: tc.Speakers, AudioStart: tc.AudioStart,
		Audio: tc.Audio, Image: tc.Image, Video: tc.Video, VisionStart: tc.VisionStart,
		PositionPerSecond: tc.PositionPerSecond,
	}}
	if k.Cfg.PositionPerSecond == 0 {
		k.Cfg.PositionPerSecond = 25
	}
	if k.Cfg.NumCodeGroups < 2 {
		return nil, fmt.Errorf("qwen3_omni talker: num_code_groups %d", k.Cfg.NumCodeGroups)
	}
	// Every talker layer is MoE with a shared expert (the decoder layer
	// replaces its MLP unconditionally).
	lc := tc.TextConfig.llama(wdt, true)
	lc.DecoderSparseStep, lc.MLPOnlyLayers = 1, nil
	lc.SharedExpertSize = tc.TextConfig.SharedExpertSize
	if len(lc.MRoPESection) != 3 {
		return nil, fmt.Errorf("qwen3_omni talker: no mrope_section")
	}
	var err error
	if k.LM, err = NewLlama(lc, dev); err != nil {
		return nil, err
	}
	const tp = "talker.model."
	if err := renameTensor(t, tp+"codec_embedding.weight", tp+"embed_tokens.weight"); err != nil {
		return nil, err
	}
	if err := renameTensor(t, "talker.codec_head.weight", "lm_head.weight"); err != nil {
		return nil, err
	}
	if err := mapHFToLlamaPrefix(k.LM, t, tp); err != nil {
		return nil, fmt.Errorf("qwen3_omni talker: %w", err)
	}
	for i, b := range k.LM.Blocks {
		if b.Shared == nil {
			return nil, fmt.Errorf("qwen3_omni talker: layer %d has no shared expert (shared_expert_intermediate_size %d)", i, lc.SharedExpertSize)
		}
		p := tp + "layers." + strconv.Itoa(i) + ".mlp."
		for _, l := range []struct {
			l    *nn.Linear
			name string
		}{{b.Shared.GateProj, "shared_expert.gate_proj"}, {b.Shared.UpProj, "shared_expert.up_proj"},
			{b.Shared.DownProj, "shared_expert.down_proj"}, {b.Shared.Gate, "shared_expert_gate"}} {
			if err := copyExactCast(l.l.W, t, p+l.name+".weight"); err != nil {
				return nil, err
			}
		}
	}
	lin := func(name string) (*nn.Linear, error) {
		w, ok := t[name+".weight"]
		if !ok {
			return nil, fmt.Errorf("qwen3_omni talker: missing %s.weight", name)
		}
		_, hasB := t[name+".bias"]
		l, err := nn.NewLinearUninit(w.Dim(1), w.Dim(0), hasB, wdt, dev)
		if err != nil {
			return nil, err
		}
		if err := copyExactCast(l.W, t, name+".weight"); err != nil {
			return nil, err
		}
		if hasB {
			if err := copyExactCast(l.B, t, name+".bias"); err != nil {
				return nil, err
			}
		}
		return l, nil
	}
	for _, x := range []struct {
		dst  **nn.Linear
		name string
	}{{&k.TextFC1, "talker.text_projection.linear_fc1"}, {&k.TextFC2, "talker.text_projection.linear_fc2"},
		{&k.HiddenFC1, "talker.hidden_projection.linear_fc1"}, {&k.HiddFC2, "talker.hidden_projection.linear_fc2"}} {
		if *x.dst, err = lin(x.name); err != nil {
			return nil, err
		}
	}

	// Code predictor: a dense Qwen3 over embeddings; its TokenEmb is unused
	// and its LMHead is swapped per code group.
	pc := tc.CodePredictorConfig.llama(wdt, false)
	if k.Predictor, err = NewLlama(pc, dev); err != nil {
		return nil, err
	}
	const pp = "talker.code_predictor."
	G := k.Cfg.NumCodeGroups
	e0, ok := t[pp+"model.codec_embedding.0.weight"]
	if !ok {
		return nil, fmt.Errorf("qwen3_omni code predictor: missing codec_embedding.0")
	}
	t[pp+"model.embed_tokens.weight"] = e0
	h0, ok := t[pp+"lm_head.0.weight"]
	if !ok {
		return nil, fmt.Errorf("qwen3_omni code predictor: missing lm_head.0")
	}
	t["lm_head.weight"] = h0
	if err := mapHFToLlamaPrefix(k.Predictor, t, pp+"model."); err != nil {
		return nil, fmt.Errorf("qwen3_omni code predictor: %w", err)
	}
	for g := range G - 1 {
		name := pp + "model.codec_embedding." + strconv.Itoa(g) + ".weight"
		w, ok := t[name]
		if !ok {
			return nil, fmt.Errorf("qwen3_omni code predictor: missing %s", name)
		}
		e, err := nn.NewEmbeddingUninit(w.Dim(0), w.Dim(1), wdt, dev)
		if err != nil {
			return nil, err
		}
		if err := copyExactCast(e.Weight, t, name); err != nil {
			return nil, err
		}
		k.PredEmbed = append(k.PredEmbed, e)
		l, err := lin(pp + "lm_head." + strconv.Itoa(g))
		if err != nil {
			return nil, err
		}
		k.PredHead = append(k.PredHead, l)
	}
	k.Predictor.LMHead = k.PredHead[0]
	return k, nil
}

// project is a ResizeMLP: fc2(silu(fc1(x))).
func (k *Qwen3OmniTalker) project(fc1, fc2 *nn.Linear, x *tensor.Tensor) (*tensor.Tensor, error) {
	if x.DType() != fc1.W.DType() {
		var err error
		if x, err = ops.Cast(x, fc1.W.DType()); err != nil {
			return nil, err
		}
	}
	h, err := fc1.Forward(x)
	if err != nil {
		return nil, err
	}
	if h, err = ops.SiLU(h); err != nil {
		return nil, err
	}
	return fc2.Forward(h)
}

// codecEmbed looks up talker codec ids (1, n, D).
func (k *Qwen3OmniTalker) codecEmbed(ids []int64, dev device.Device) (*tensor.Tensor, error) {
	x, err := tensor.New(ids, []int{1, len(ids)}, dev)
	if err != nil {
		return nil, err
	}
	return k.LM.Embed(x)
}

// Qwen3OmniSpeechOptions controls the talker.
type Qwen3OmniSpeechOptions struct {
	Speaker  string // a key of the config's speaker_id ("ethan", "chelsie", "aiden"); default the first
	MaxCodes int    // talker tokens to generate at most (default 4096)
	// Talker sampling (transformers' defaults: temperature 0.9, top-k 50,
	// repetition penalty 1.05; Temperature 0 is greedy). The code predictor
	// samples with top-k 50, top-p 0.8 when the talker samples, else greedy.
	Sample            SampleOpts
	RepetitionPenalty float64
	// OnLogits, when set, sees each talker step's raw logits (V) before
	// the penalty and the suppressed ids.
	OnLogits func(step int, logits []float32)
	// Force, when set (NumCodeGroups rows of frames), teacher-forces the
	// codes: each frame takes these instead of its own picks, and the run
	// stops after the last frame. OnForced then sees, per frame and for the
	// step after the last, the codes the talker and the code predictor would
	// have picked themselves (with Sample, given the forced history; after
	// the last frame only the talker's, which should be the end code).
	Force    [][]int64
	OnForced func(step int, own []int64)
}

// DefaultQwen3OmniSpeechOptions are transformers' generate() defaults.
func DefaultQwen3OmniSpeechOptions() Qwen3OmniSpeechOptions {
	return Qwen3OmniSpeechOptions{MaxCodes: 4096, Sample: SampleOpts{Temperature: 0.9, TopK: 50}, RepetitionPenalty: 1.05}
}

// rowsOf narrows x (1, T, D) to positions [i, j).
func rowsOf(x *tensor.Tensor, i, j int) (*tensor.Tensor, error) {
	r, err := x.Narrow(1, i, j-i)
	if err != nil {
		return nil, err
	}
	return r.Contiguous()
}

// talkerCodes runs the talker and the code predictor (transformers'
// Qwen3OmniMoeForConditionalGeneration.generate after the thinker) and
// returns NumCodeGroups rows of codes.
func (m *Qwen3Omni) talkerCodes(st *Qwen3OmniState, gen []int64, o Qwen3OmniSpeechOptions) ([][]int64, error) {
	k := m.Talker
	tk := m.Cfg.Tokens
	dev := m.dev
	if o.MaxCodes <= 0 {
		o.MaxCodes = 4096
	}
	speaker, ok := k.Cfg.Speakers[strings.ToLower(o.Speaker)]
	if !ok {
		if o.Speaker != "" || len(k.Cfg.Speakers) == 0 {
			return nil, fmt.Errorf("qwen3_omni: unknown speaker %q", o.Speaker)
		}
		names := make([]string, 0, len(k.Cfg.Speakers))
		for n := range k.Cfg.Speakers {
			names = append(names, n)
		}
		sort.Strings(names)
		speaker = k.Cfg.Speakers[names[0]]
	}
	ids := st.IDs
	L := len(ids)
	if len(gen) == 0 {
		return nil, fmt.Errorf("qwen3_omni: no generated thinker tokens")
	}
	if len(st.Fed) < len(gen)-1 {
		return nil, fmt.Errorf("qwen3_omni: %d generated tokens but only %d fed to the thinker", len(gen), len(st.Fed))
	}

	// User turns: every position whose latest <|im_start|> is followed by
	// "user" (the role token). Media positions take hidden_projection of
	// the thinker's accept-layer hidden state, text positions
	// text_projection of its input embedding.
	mm := func(id int64) bool { return id == tk.Audio || id == tk.Image || id == tk.Video }
	user := make([]bool, L)
	prev := -1
	for i, id := range ids {
		if id == tk.IMStart {
			prev = i
		}
		r := min(max(prev, 0)+1, L-1)
		user[i] = ids[r] == tk.User
	}
	var parts []*tensor.Tensor
	var talkerIDs []int64
	for i := 0; i < L; {
		if !user[i] {
			i++
			continue
		}
		j := i
		for j < L && user[j] && mm(ids[j]) == mm(ids[i]) {
			j++
		}
		var x *tensor.Tensor
		var err error
		if mm(ids[i]) {
			if x, err = rowsOf(st.Hidden, i, j); err == nil {
				x, err = k.project(k.HiddenFC1, k.HiddFC2, x)
			}
		} else if x, err = rowsOf(st.Embed, i, j); err == nil {
			x, err = k.project(k.TextFC1, k.TextFC2, x)
		}
		if err != nil {
			return nil, err
		}
		parts = append(parts, x)
		talkerIDs = append(talkerIDs, ids[i:j]...)
		i = j
	}

	// The assistant turn: text_projection of the thinker embeddings from the
	// last "<|im_start|>assistant" on (the prompt's tail, then every fed
	// generated token).
	a := -1
	for i := 0; i+1 < L; i++ {
		if ids[i] == tk.IMStart && ids[i+1] == tk.Assistant {
			a = i
		}
	}
	if a < 0 || L-a+len(gen)-1 < 4 {
		return nil, fmt.Errorf("qwen3_omni: the prompt needs an <|im_start|>assistant turn and the thinker at least one generated token after it")
	}
	tail, err := rowsOf(st.Embed, a, L)
	if err != nil {
		return nil, err
	}
	asst := tail
	if len(gen) > 1 {
		fed, err := tensor.New(gen[:len(gen)-1], []int{1, len(gen) - 1}, dev)
		if err != nil {
			return nil, err
		}
		fedEmb, err := m.Thinker.Embed(fed)
		if err != nil {
			return nil, err
		}
		if fedEmb.DType() != tail.DType() {
			if fedEmb, err = ops.Cast(fedEmb, tail.DType()); err != nil {
				return nil, err
			}
		}
		if asst, err = ops.Concat([]*tensor.Tensor{tail, fedEmb}, 1); err != nil {
			return nil, err
		}
	}
	if asst, err = k.project(k.TextFC1, k.TextFC2, asst); err != nil { // (1, L-a+G-1, D)
		return nil, err
	}
	sp, err := tensor.New([]int64{tk.TTSBos, tk.TTSEos, tk.TTSPad}, []int{1, 3}, dev)
	if err != nil {
		return nil, err
	}
	spe, err := m.Thinker.Embed(sp)
	if err != nil {
		return nil, err
	}
	if spe, err = k.project(k.TextFC1, k.TextFC2, spe); err != nil {
		return nil, err
	}
	ttsBos, err := rowsOf(spe, 0, 1)
	if err != nil {
		return nil, err
	}
	ttsEos, err := rowsOf(spe, 1, 2)
	if err != nil {
		return nil, err
	}
	ttsPad, err := rowsOf(spe, 2, 3)
	if err != nil {
		return nil, err
	}
	head, err := rowsOf(asst, 0, 3)
	if err != nil {
		return nil, err
	}
	first, err := rowsOf(asst, 3, 4)
	if err != nil {
		return nil, err
	}
	textPart := []*tensor.Tensor{head, ttsPad, ttsPad, ttsPad, ttsPad, ttsBos, first}
	text, err := ops.Concat(textPart, 1)
	if err != nil {
		return nil, err
	}
	codec, err := k.codecEmbed([]int64{k.Cfg.CodecNothink, k.Cfg.CodecThinkBos, k.Cfg.CodecThinkEos, speaker, k.Cfg.CodecPad, k.Cfg.CodecBos}, dev)
	if err != nil {
		return nil, err
	}
	zero, err := tensor.Zeros(codec.DType(), []int{1, 3, codec.Dim(2)}, dev)
	if err != nil {
		return nil, err
	}
	if codec, err = ops.Concat([]*tensor.Tensor{zero, codec}, 1); err != nil {
		return nil, err
	}
	if text.DType() != codec.DType() {
		if text, err = ops.Cast(text, codec.DType()); err != nil {
			return nil, err
		}
	}
	asstIn, err := ops.Add(text, codec)
	if err != nil {
		return nil, err
	}
	parts = append(parts, asstIn)
	for range 9 {
		talkerIDs = append(talkerIDs, tk.TTSPad)
	}
	// trailing[s] is added to talker step s's input: the remaining
	// generated tokens' projections, then tts_eos, then tts_pad forever.
	var trailing []*tensor.Tensor
	for i := 4; i < asst.Dim(1); i++ {
		r, err := rowsOf(asst, i, i+1)
		if err != nil {
			return nil, err
		}
		trailing = append(trailing, r)
	}
	trailing = append(trailing, ttsEos)
	in, err := ops.Concat(parts, 1)
	if err != nil {
		return nil, err
	}
	if in.DType() != k.LM.TokenEmb.Weight.DType() {
		if in, err = ops.Cast(in, k.LM.TokenEmb.Weight.DType()); err != nil {
			return nil, err
		}
	}

	// MRoPE positions over the talker's ids (its own token config).
	merge := 2
	if m.Vision != nil {
		merge = m.Vision.Cfg.SpatialMergeSize
	}
	// transformers runs the talker's get_rope_index without use_audio_in_video.
	rt := Qwen3OmniRopeTokens{Image: k.Cfg.Image, Video: k.Cfg.Video, Audio: k.Cfg.Audio, VisionStart: k.Cfg.VisionStart, AudioStart: k.Cfg.AudioStart}
	pos, delta, err := Qwen3OmniRopeIndex(talkerIDs, rt, st.Images, st.Videos, st.AudioLens, merge, k.Cfg.PositionPerSecond, false)
	if err != nil {
		return nil, err
	}
	cache := NewKVCache(k.LM.Cfg.NumLayers)
	logits, err := k.LM.forwardMRoPEEmbeds(in, pos, nil, cache)
	if err != nil {
		return nil, err
	}
	row, err := lastRow(logits)
	if err != nil {
		return nil, err
	}
	last, err := lastHidden(k.LM.LastHidden)
	if err != nil {
		return nil, err
	}

	V := k.LM.Cfg.VocabSize
	codes := make([][]int64, k.Cfg.NumCodeGroups)
	var prevCodes []int64
	pick := func(step int, row []float32) int64 {
		if o.OnLogits != nil {
			o.OnLogits(step, row)
		}
		r := append([]float32(nil), row...)
		if p := o.RepetitionPenalty; p > 0 && p != 1 {
			seen := map[int64]bool{}
			for _, c := range prevCodes {
				if seen[c] {
					continue
				}
				seen[c] = true
				if r[c] > 0 {
					r[c] = float32(float64(r[c]) / p)
				} else {
					r[c] = float32(float64(r[c]) * p)
				}
			}
		}
		for i := max(V-1024, 0); i < V; i++ {
			if int64(i) != k.Cfg.CodecEOS {
				r[i] = float32(math.Inf(-1))
			}
		}
		return int64(SampleLogits(r, o.Sample))
	}
	predSample := SampleOpts{}
	if o.Sample.Temperature > 0 {
		predSample = SampleOpts{Temperature: 1, TopK: 50, TopP: 0.8, Rng: o.Sample.Rng}
	}
	forced := o.Force != nil
	if forced {
		if len(o.Force) != k.Cfg.NumCodeGroups {
			return nil, fmt.Errorf("qwen3_omni: %d forced code groups, the talker has %d", len(o.Force), k.Cfg.NumCodeGroups)
		}
		for _, r := range o.Force {
			if len(r) != len(o.Force[0]) {
				return nil, fmt.Errorf("qwen3_omni: forced code groups of different lengths")
			}
		}
		o.MaxCodes = len(o.Force[0]) + 1
	}
	code0 := pick(0, row)
	produced := 1
	for step := 0; produced < o.MaxCodes; step++ {
		own := code0
		if forced {
			code0 = o.Force[0][step]
		} else if code0 == k.Cfg.CodecEOS {
			break
		}
		prevCodes = append(prevCodes, code0)
		e0, err := k.codecEmbed([]int64{code0}, dev)
		if err != nil {
			return nil, err
		}
		var force []int64
		if forced {
			for g := 1; g < k.Cfg.NumCodeGroups; g++ {
				force = append(force, o.Force[g][step])
			}
		}
		res, picks, sum, err := k.predict(last, e0, predSample, force)
		if err != nil {
			return nil, err
		}
		if forced && o.OnForced != nil {
			o.OnForced(step, append([]int64{own}, picks...))
		}
		codes[0] = append(codes[0], code0)
		for g, c := range res {
			codes[g+1] = append(codes[g+1], c)
		}
		tt := ttsPad
		if step < len(trailing) {
			tt = trailing[step]
		}
		if tt.DType() != sum.DType() {
			if tt, err = ops.Cast(tt, sum.DType()); err != nil {
				return nil, err
			}
		}
		x, err := ops.Add(sum, tt)
		if err != nil {
			return nil, err
		}
		p := int64(cache.Len) + delta
		lg, err := k.LM.forwardMRoPEEmbeds(x, [3][]int64{{p}, {p}, {p}}, nil, cache)
		if err != nil {
			return nil, err
		}
		if row, err = lastRow(lg); err != nil {
			return nil, err
		}
		if last, err = lastHidden(k.LM.LastHidden); err != nil {
			return nil, err
		}
		code0 = pick(step+1, row)
		produced++
	}
	if forced && o.OnForced != nil {
		o.OnForced(len(o.Force[0]), []int64{code0})
	}
	return codes, nil
}

// lastHidden is the final position (1, 1, D) of h (1, T, D).
func lastHidden(h *tensor.Tensor) (*tensor.Tensor, error) {
	if h == nil {
		return nil, fmt.Errorf("qwen3_omni: no hidden state")
	}
	return rowsOf(h, h.Dim(1)-1, h.Dim(1))
}

// predict runs the code predictor for one frame: from [talker hidden,
// embedding of code 0] it draws the NumCodeGroups-1 residual codes (or
// takes force's) and returns them, its own picks, and the next talker
// input (the sum of all G codes' embeddings).
func (k *Qwen3OmniTalker) predict(hidden, e0 *tensor.Tensor, so SampleOpts, force []int64) ([]int64, []int64, *tensor.Tensor, error) {
	P := k.Predictor
	cache := NewKVCache(P.Cfg.NumLayers)
	in, err := ops.Concat([]*tensor.Tensor{hidden, e0}, 1)
	if err != nil {
		return nil, nil, nil, err
	}
	sum := e0
	var res, picks []int64
	defer func() { P.LMHead = k.PredHead[0] }()
	for g := range k.Cfg.NumCodeGroups - 1 {
		P.LMHead = k.PredHead[g]
		logits, err := P.ForwardEmbeds(in, cache)
		if err != nil {
			return nil, nil, nil, err
		}
		row, err := lastRow(logits)
		if err != nil {
			return nil, nil, nil, err
		}
		c := int64(SampleLogits(row, so))
		picks = append(picks, c)
		if force != nil {
			c = force[g]
		}
		res = append(res, c)
		ct, err := tensor.New([]int64{c}, []int{1, 1}, e0.Device())
		if err != nil {
			return nil, nil, nil, err
		}
		if in, err = k.PredEmbed[g].Forward(ct); err != nil {
			return nil, nil, nil, err
		}
		if sum, err = ops.Add(sum, in); err != nil {
			return nil, nil, nil, err
		}
	}
	return res, picks, sum, nil
}
