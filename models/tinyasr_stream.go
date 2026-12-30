package models

// TinyASRStream is the streaming pass: chunks of 2*Chunk feature frames
// (Chunk 50 Hz encoder frames) with Left frames of left context, the
// layers' keys, values, nonlinear-attention input and convolution tails
// carried between chunks, greedy decoding as chunks complete (the
// release's model.rs Stream).
type TinyASRStream struct {
	m        *TinyASR
	lang     int
	fb       *taFbank
	audio    []float32 // samples from audio0 on
	audio0   int
	feats    []float32 // feature frames from feat0 on
	feat0    int
	nfeat    int
	chunks   int
	embCache []float32 // 3 x 19 x 128
	states   [][]taLayerState
	done     int // 50 Hz frames through the encoder
	dec      *taDecoding
	finished bool
	// KeepEnc keeps every chunk's encoder output in Enc (tests).
	KeepEnc bool
	Enc     []float32
}

// NewStream starts a stream in language lang.
func (m *TinyASR) NewStream(lang int) *TinyASRStream {
	s := &TinyASRStream{m: m, lang: lang, fb: newTAFbank(), embCache: make([]float32, 3*taFW*taC3), dec: m.newDecoding(lang)}
	for _, st := range m.stacks {
		left := m.Left / st.ds
		l0 := &st.layers[0]
		ls := taLayerState{
			key:    make([]float32, left*l0.attn.heads*l0.attn.qd),
			nonlin: make([]float32, left*l0.nonlin.hid),
			val1:   make([]float32, left*l0.sa1.in.N),
			val2:   make([]float32, left*l0.sa2.in.N),
			conv1:  make([]float32, (l0.conv1.kernel/2)*st.dim),
			conv2:  make([]float32, (l0.conv2.kernel/2)*st.dim),
		}
		all := make([]taLayerState, len(st.layers))
		for i := range all {
			all[i] = ls.clone()
		}
		s.states = append(s.states, all)
	}
	return s
}

func (s *TinyASRStream) window() int { return 2*s.m.Chunk + 13 }

// Accept feeds 16 kHz audio and returns the tokens of the chunks it
// completed.
func (s *TinyASRStream) Accept(x []float32) []TinyASRToken {
	s.audio = append(s.audio, x...)
	n := s.audio0 + len(s.audio)
	ready := taNumReady(n)
	if s.finished {
		ready = taNumFrames(n)
	}
	if ready > s.nfeat {
		s.feats = append(s.feats, s.fb.framesAt(s.audio, s.audio0, s.nfeat, ready)...)
		s.nfeat = ready
	}
	var out []TinyASRToken
	win, step := s.window(), 2*s.m.Chunk
	for s.chunks*step+win <= s.nfeat {
		st := s.chunks*step - s.feat0
		out = append(out, s.chunk(append([]float32(nil), s.feats[st*taBins:(st+win)*taBins]...))...)
		s.chunks++
	}
	if f0 := s.chunks * step; f0 > s.feat0 {
		s.feats = s.feats[(f0-s.feat0)*taBins:]
		s.feat0 = f0
	}
	if a0 := max(s.nfeat*160-120, s.audio0); s.nfeat > 0 && a0 > s.audio0 {
		s.audio = s.audio[a0-s.audio0:]
		s.audio0 = a0
	}
	return out
}

// Finish pads the input with silence so the last audio goes through.
func (s *TinyASRStream) Finish() []TinyASRToken {
	out := s.Accept(make([]float32, max(s.window()*160, 16000)))
	s.finished = true
	return append(out, s.Accept(nil)...)
}

func (s *TinyASRStream) chunk(feats []float32) []TinyASRToken {
	m := s.m
	win := s.window()
	x, tc := m.embed.convs(feats, win, 0)
	row := taFW * taC3
	rows := append(s.embCache, x...)
	t := tc - 3
	y := m.embed.convnext(rows, tc+3)
	s.embCache = append([]float32(nil), rows[t*row:(t+3)*row]...)
	e := m.embed.finish(y, t)
	lv := m.langVec[s.lang]
	for r := 0; r+len(lv) <= len(e); r += len(lv) {
		taAdd(e[r:r+len(lv)], lv)
	}
	masked := make([]bool, m.Left)
	for j := range masked {
		masked[j] = j+s.done < m.Left
	}
	s.done += t
	enc, te := m.encode(e, t, s.states, masked)
	if s.KeepEnc {
		s.Enc = append(s.Enc, enc...)
	}
	toks, dec := m.greedy(enc, te, s.lang, s.dec, s.chunks*t/2)
	s.dec = dec
	return toks
}
