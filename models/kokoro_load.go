package models

import (
	"encoding/json"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"sort"
	"strconv"
	"strings"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/hub"
	"github.com/sushvibez/light/ops"
	"github.com/sushvibez/light/pth"
	"github.com/sushvibez/light/tensor"
)

// KokoroRepo is the default Kokoro checkpoint.
const KokoroRepo = "hexgrad/Kokoro-82M"

// kokoroWeightsFile is the checkpoint name in a repo (as KModel.MODEL_NAMES).
func kokoroWeightsFile(repo string) string {
	if strings.HasSuffix(repo, "-v1.1-zh") {
		return "kokoro-v1_1-zh.pth"
	}
	return "kokoro-v1_0.pth"
}

func isLocalDir(p string) bool {
	st, err := os.Stat(p)
	return err == nil && st.IsDir()
}

// LoadKokoroFromHF loads a Kokoro checkpoint from a Hub repo (config.json +
// kokoro-v1_0.pth) or from a local folder holding the same files.
func LoadKokoroFromHF(repo string, dev device.Device) (*Kokoro, error) {
	if isLocalDir(repo) {
		pths, _ := filepath.Glob(filepath.Join(repo, "*.pth"))
		if len(pths) == 0 {
			return nil, fmt.Errorf("kokoro: no .pth checkpoint in %s", repo)
		}
		sort.Strings(pths)
		return LoadKokoro(filepath.Join(repo, "config.json"), pths[0], dev)
	}
	cfg, err := hub.Download(repo, "main", "config.json")
	if err != nil {
		return nil, err
	}
	w, err := hub.Download(repo, "main", kokoroWeightsFile(repo))
	if err != nil {
		return nil, err
	}
	return LoadKokoro(cfg, w, dev)
}

// KokoroVoicePath returns the local path of a voice pack: a .pt file as
// given, or voices/<name>.pt of the repo (downloaded once; a local folder
// is read in place).
func KokoroVoicePath(repo, name string) (string, error) {
	if strings.HasSuffix(name, ".pt") {
		return name, nil
	}
	if isLocalDir(repo) {
		p := filepath.Join(repo, "voices", name+".pt")
		if _, err := os.Stat(p); err != nil {
			return "", fmt.Errorf("kokoro: voice %q: %w", name, err)
		}
		return p, nil
	}
	return hub.Download(repo, "main", "voices/"+name+".pt")
}

// KokoroVoices lists the voice names of a repo (or a local folder).
func KokoroVoices(repo string) ([]string, error) {
	var names []string
	if isLocalDir(repo) {
		ps, _ := filepath.Glob(filepath.Join(repo, "voices", "*.pt"))
		for _, p := range ps {
			names = append(names, strings.TrimSuffix(filepath.Base(p), ".pt"))
		}
		return names, nil
	}
	files, err := hub.ListFiles(repo, "main")
	if err != nil {
		return nil, err
	}
	for _, f := range files {
		if strings.HasPrefix(f.Name, "voices/") && strings.HasSuffix(f.Name, ".pt") {
			names = append(names, strings.TrimSuffix(strings.TrimPrefix(f.Name, "voices/"), ".pt"))
		}
	}
	sort.Strings(names)
	return names, nil
}

// LoadKokoroVoice reads a voice pack (a bare (510, 1, 256) tensor) as a
// flat slice of 256-value rows. spec may name several voices separated by
// commas, which are averaged (as KPipeline.load_voice does).
func LoadKokoroVoice(repo, spec string) ([]float32, error) {
	var sum []float32
	parts := strings.Split(spec, ",")
	for _, name := range parts {
		p, err := KokoroVoicePath(repo, strings.TrimSpace(name))
		if err != nil {
			return nil, err
		}
		v, err := readKokoroVoice(p)
		if err != nil {
			return nil, err
		}
		if sum == nil {
			sum = v
			continue
		}
		if len(v) != len(sum) {
			return nil, fmt.Errorf("kokoro: voice %s has %d values, %d expected", name, len(v), len(sum))
		}
		for i := range sum {
			sum[i] += v[i]
		}
	}
	if len(parts) > 1 {
		for i := range sum {
			sum[i] /= float32(len(parts))
		}
	}
	return sum, nil
}

func readKokoroVoice(path string) ([]float32, error) {
	m, err := pth.Load(path, "", device.CPU())
	if err != nil {
		return nil, err
	}
	t, ok := m[""]
	if !ok || len(m) != 1 {
		return nil, fmt.Errorf("kokoro: %s is not a voice pack (a single tensor)", path)
	}
	if t.DType() != dtype.F32 {
		if t, err = ops.Cast(t, dtype.F32); err != nil {
			return nil, err
		}
	}
	return kHost(t)
}

// kokoroLoader reads checkpoint tensors on the host and uploads the
// (re-laid-out) weights to the device.
// With hf set it reads those (safetensors) tensors instead of pf: the DAC
// decoder of Parler-TTS reuses the convolution layouts.
type kokoroLoader struct {
	pf  *pth.File
	hf  map[string]*tensor.Tensor
	dev device.Device
}

func (l *kokoroLoader) has(name string) bool {
	if l.hf != nil {
		_, ok := l.hf[name]
		return ok
	}
	_, ok := l.pf.Infos()[name]
	return ok
}

func (l *kokoroLoader) host(name string) ([]float32, []int, error) {
	var t *tensor.Tensor
	var err error
	if l.hf != nil {
		var ok bool
		if t, ok = l.hf[name]; !ok {
			return nil, nil, fmt.Errorf("missing tensor %q", name)
		}
	} else if t, err = l.pf.Get(name, device.CPU()); err != nil {
		return nil, nil, err
	}
	if t.DType() != dtype.F32 {
		if t, err = ops.Cast(t, dtype.F32); err != nil {
			return nil, nil, err
		}
	}
	v, err := kHost(t)
	return v, t.Shape().Dims(), err
}

func (l *kokoroLoader) up(v []float32, dims ...int) (*tensor.Tensor, error) {
	return tensor.New(v, dims, l.dev)
}

func (l *kokoroLoader) tensor(name string) (*tensor.Tensor, error) {
	v, d, err := l.host(name)
	if err != nil {
		return nil, err
	}
	return l.up(v, d...)
}

func (l *kokoroLoader) linear(p string) (*kLinear, error) {
	w, d, err := l.host(p + "weight")
	if err != nil {
		return nil, err
	}
	out, in := d[0], d[1]
	wt := make([]float32, len(w))
	for o := range out {
		for i := range in {
			wt[i*out+o] = w[o*in+i]
		}
	}
	lin := &kLinear{}
	if lin.wt, err = l.up(wt, in, out); err != nil {
		return nil, err
	}
	if l.has(p + "bias") {
		if lin.b, err = l.tensor(p + "bias"); err != nil {
			return nil, err
		}
	}
	return lin, nil
}

func (l *kokoroLoader) ln(p, wName, bName string, eps float64) (*kLN, error) {
	g, err := l.tensor(p + wName)
	if err != nil {
		return nil, err
	}
	b, err := l.tensor(p + bName)
	if err != nil {
		return nil, err
	}
	return &kLN{g: g, b: b, eps: eps}, nil
}

// weight returns a module's weight, folding a weight_norm (weight_g ·
// weight_v / ‖weight_v‖ over every axis but the first).
func (l *kokoroLoader) weight(p string) ([]float32, []int, error) {
	if !l.has(p + "weight_v") {
		return l.host(p + "weight")
	}
	v, d, err := l.host(p + "weight_v")
	if err != nil {
		return nil, nil, err
	}
	g, _, err := l.host(p + "weight_g")
	if err != nil {
		return nil, nil, err
	}
	rows := d[0]
	per := len(v) / rows
	w := make([]float32, len(v))
	for o := range rows {
		var ss float64
		for _, x := range v[o*per : (o+1)*per] {
			ss += float64(x) * float64(x)
		}
		s := float64(g[o]) / math.Sqrt(ss)
		for i := o * per; i < (o+1)*per; i++ {
			w[i] = float32(float64(v[i]) * s)
		}
	}
	return w, d, nil
}

func (l *kokoroLoader) conv(p string, stride, pad, dil int) (*kConv, error) {
	w, d, err := l.weight(p)
	if err != nil {
		return nil, err
	}
	var b []float32
	if l.has(p + "bias") {
		if b, _, err = l.host(p + "bias"); err != nil {
			return nil, err
		}
	}
	return l.newConv(w, b, d[0], d[1], d[2], stride, pad, dil)
}

// newConv uploads a (cout, cin, k) convolution; on WebGPU also its im2col
// matrix (cout, k·cin).
func (l *kokoroLoader) newConv(w, b []float32, cout, cin, k, stride, pad, dil int) (*kConv, error) {
	c := &kConv{k: k, stride: stride, pad: pad, dil: dil}
	var err error
	if c.w, err = l.up(w, cout, cin, 1, k); err != nil {
		return nil, err
	}
	if b != nil {
		if c.b, err = l.up(b, cout); err != nil {
			return nil, err
		}
	}
	if l.dev.Kind() == device.KindWebGPU && stride == 1 {
		wc := make([]float32, len(w))
		for co := range cout {
			for ci := range cin {
				for j := range k {
					wc[co*k*cin+j*cin+ci] = w[(co*cin+ci)*k+j]
				}
			}
		}
		if c.wcol, err = l.up(wc, cout, k*cin); err != nil {
			return nil, err
		}
		if b != nil {
			if c.bcol, err = l.up(b, cout, 1); err != nil {
				return nil, err
			}
		}
	}
	return c, nil
}

// convT re-lays a ConvTranspose1d weight (Cin, Cout, k) into its polyphase
// convolution (s·Cout, Cin, 1, T): phase r, tap u uses kernel index
// r + s·(T−1−u).
func (l *kokoroLoader) convT(p string, stride, pad, outPad int) (*kConvT, error) {
	w, d, err := l.weight(p)
	if err != nil {
		return nil, err
	}
	cin, cout, k := d[0], d[1], d[2]
	s := stride
	T := (k + outPad + s - 1) / s
	w2 := make([]float32, s*cout*cin*T)
	for r := range s {
		for co := range cout {
			for ci := range cin {
				for u := range T {
					j := r + s*(T-1-u)
					if j < k {
						w2[((r*cout+co)*cin+ci)*T+u] = w[(ci*cout+co)*k+j]
					}
				}
			}
		}
	}
	c := &kConvT{cout: cout, s: s, T: T, k: k, pad: pad, outPad: outPad}
	b := make([]float32, s*cout)
	if l.has(p + "bias") {
		bv, _, err := l.host(p + "bias")
		if err != nil {
			return nil, err
		}
		for r := range s {
			copy(b[r*cout:], bv)
		}
	}
	if c.conv, err = l.newConv(w2, b, s*cout, cin, T, 1, 0, 1); err != nil {
		return nil, err
	}
	return c, nil
}

func (l *kokoroLoader) dwConvT(p string, stride, pad, outPad int) (*kDWConvT, error) {
	w, d, err := l.weight(p)
	if err != nil {
		return nil, err
	}
	C, k := d[0], d[2]
	if d[1] != 1 {
		return nil, fmt.Errorf("kokoro: %s is not depthwise (%v)", p, d)
	}
	s := stride
	T := (k + outPad + s - 1) / s
	c := &kDWConvT{s: s, T: T, k: k, pad: pad, op: outPad, taps: make([][]*tensor.Tensor, s)}
	for r := range s {
		c.taps[r] = make([]*tensor.Tensor, T)
		for u := range T {
			j := r + s*(T-1-u)
			if j >= k {
				continue
			}
			tap := make([]float32, C)
			for ch := range C {
				tap[ch] = w[ch*k+j]
			}
			if c.taps[r][u], err = l.up(tap, 1, C, 1); err != nil {
				return nil, err
			}
		}
	}
	b := make([]float32, C)
	if l.has(p + "bias") {
		if b, _, err = l.host(p + "bias"); err != nil {
			return nil, err
		}
	}
	if c.b, err = l.up(b, 1, C, 1); err != nil {
		return nil, err
	}
	return c, nil
}

func (l *kokoroLoader) lstm(p string) (*kLSTM, error) {
	var wf, wr, bf, br, hf, hr []float32
	var d []int
	var err error
	get := func(name string) []float32 {
		if err != nil {
			return nil
		}
		var v []float32
		v, d, err = l.host(p + name)
		return v
	}
	wf = get("weight_ih_l0")
	in := 0
	if err == nil {
		in = d[1]
	}
	wr = get("weight_ih_l0_reverse")
	hf = get("weight_hh_l0")
	hr = get("weight_hh_l0_reverse")
	H := 0
	if err == nil {
		H = d[1]
	}
	bf = get("bias_ih_l0")
	bhf := get("bias_hh_l0")
	br = get("bias_ih_l0_reverse")
	bhr := get("bias_hh_l0_reverse")
	if err != nil {
		return nil, err
	}
	G := 4 * H
	wih := make([]float32, in*2*G)
	for g := range G {
		for i := range in {
			wih[i*2*G+g] = wf[g*in+i]
			wih[i*2*G+G+g] = wr[g*in+i]
		}
	}
	bias := make([]float32, 2*G)
	for g := range G {
		bias[g] = bf[g] + bhf[g]
		bias[G+g] = br[g] + bhr[g]
	}
	ls := &kLSTM{H: H, dev: l.dev, whh: [2][]float32{hf, hr}}
	if ls.wih, err = l.up(wih, in, 2*G); err != nil {
		return nil, err
	}
	if ls.bias, err = l.up(bias, 2*G); err != nil {
		return nil, err
	}
	return ls, nil
}

func (l *kokoroLoader) adain(p string) (*kAdaIN, error) {
	fc, err := l.linear(p + "fc.")
	if err != nil {
		return nil, err
	}
	a := &kAdaIN{fc: fc}
	if l.has(p + "norm.weight") {
		w, _, err := l.host(p + "norm.weight")
		if err != nil {
			return nil, err
		}
		b, _, err := l.host(p + "norm.bias")
		if err != nil {
			return nil, err
		}
		if a.nw, err = l.up(w, 1, len(w), 1); err != nil {
			return nil, err
		}
		if a.nb, err = l.up(b, 1, len(b), 1); err != nil {
			return nil, err
		}
	}
	return a, nil
}

func (l *kokoroLoader) adainResBlk(p string) (*kAdainResBlk, error) {
	b := &kAdainResBlk{}
	var err error
	if b.norm1, err = l.adain(p + "norm1."); err != nil {
		return nil, err
	}
	if b.norm2, err = l.adain(p + "norm2."); err != nil {
		return nil, err
	}
	if b.conv1, err = l.conv(p+"conv1.", 1, 1, 1); err != nil {
		return nil, err
	}
	if b.conv2, err = l.conv(p+"conv2.", 1, 1, 1); err != nil {
		return nil, err
	}
	if l.has(p+"conv1x1.weight_v") || l.has(p+"conv1x1.weight") {
		if b.conv1x1, err = l.conv(p+"conv1x1.", 1, 0, 1); err != nil {
			return nil, err
		}
	}
	if l.has(p+"pool.weight_v") || l.has(p+"pool.weight") {
		if b.pool, err = l.dwConvT(p+"pool.", 2, 1, 1); err != nil {
			return nil, err
		}
	}
	return b, nil
}

func (l *kokoroLoader) resBlock1(p string, k int, dil []int) (*kResBlock1, error) {
	b := &kResBlock1{}
	for j, d := range dil {
		js := strconv.Itoa(j)
		c1, err := l.conv(p+"convs1."+js+".", 1, d*(k-1)/2, d)
		if err != nil {
			return nil, err
		}
		c2, err := l.conv(p+"convs2."+js+".", 1, (k-1)/2, 1)
		if err != nil {
			return nil, err
		}
		a1, err := l.adain(p + "adain1." + js + ".")
		if err != nil {
			return nil, err
		}
		a2, err := l.adain(p + "adain2." + js + ".")
		if err != nil {
			return nil, err
		}
		b.convs1 = append(b.convs1, c1)
		b.convs2 = append(b.convs2, c2)
		b.adain1 = append(b.adain1, a1)
		b.adain2 = append(b.adain2, a2)
		for _, side := range []struct {
			name      string
			alpha, iv *[]*tensor.Tensor
		}{{"alpha1.", &b.alpha1, &b.inv1}, {"alpha2.", &b.alpha2, &b.inv2}} {
			a, dims, err := l.host(p + side.name + js)
			if err != nil {
				return nil, err
			}
			inv := make([]float32, len(a))
			for i, v := range a {
				inv[i] = 1 / v
			}
			at, err := l.up(a, dims...)
			if err != nil {
				return nil, err
			}
			it, err := l.up(inv, dims...)
			if err != nil {
				return nil, err
			}
			*side.alpha = append(*side.alpha, at)
			*side.iv = append(*side.iv, it)
		}
	}
	return b, nil
}

// LoadKokoro loads config.json and a kokoro .pth checkpoint (a dict of
// state dicts: bert, bert_encoder, predictor, text_encoder, decoder; keys
// "module."-prefixed as hexgrad ships them, or bare).
func LoadKokoro(configPath, weightsPath string, dev device.Device) (*Kokoro, error) {
	raw, err := os.ReadFile(configPath)
	if err != nil {
		return nil, err
	}
	var cfg KokoroConfig
	if err := json.Unmarshal(raw, &cfg); err != nil {
		return nil, fmt.Errorf("kokoro config: %w", err)
	}
	cfg.defaults()
	pf, err := pth.Open(weightsPath, "")
	if err != nil {
		return nil, err
	}
	defer pf.Close()
	l := &kokoroLoader{pf: pf, dev: dev}
	mod := "module."
	if !l.has("bert.module.embeddings.word_embeddings.weight") {
		mod = ""
	}
	pre := func(part string) string { return part + "." + mod }
	m := &Kokoro{Cfg: cfg, dev: dev}
	if err := m.loadAll(l, pre); err != nil {
		return nil, fmt.Errorf("kokoro %s: %w", filepath.Base(weightsPath), err)
	}
	return m, nil
}

func (m *Kokoro) loadAll(l *kokoroLoader, pre func(string) string) error {
	cfg := m.Cfg
	var err error

	// ALBERT.
	b := pre("bert")
	a := &kAlbert{layers: cfg.PLBert.NumLayers, heads: cfg.PLBert.NumHeads, act: cfg.PLBert.HiddenAct}
	if a.word, err = l.tensor(b + "embeddings.word_embeddings.weight"); err != nil {
		return err
	}
	if a.pos, err = l.tensor(b + "embeddings.position_embeddings.weight"); err != nil {
		return err
	}
	if a.typ, err = l.tensor(b + "embeddings.token_type_embeddings.weight"); err != nil {
		return err
	}
	eps := cfg.PLBert.LayerNormEps
	if a.embLN, err = l.ln(b+"embeddings.LayerNorm.", "weight", "bias", eps); err != nil {
		return err
	}
	if a.mapIn, err = l.linear(b + "encoder.embedding_hidden_mapping_in."); err != nil {
		return err
	}
	al := b + "encoder.albert_layer_groups.0.albert_layers.0."
	for _, x := range []struct {
		dst  **kLinear
		name string
	}{{&a.q, "attention.query."}, {&a.k, "attention.key."}, {&a.v, "attention.value."},
		{&a.dense, "attention.dense."}, {&a.ffn, "ffn."}, {&a.ffnOut, "ffn_output."}} {
		if *x.dst, err = l.linear(al + x.name); err != nil {
			return err
		}
	}
	if a.attnLN, err = l.ln(al+"attention.LayerNorm.", "weight", "bias", eps); err != nil {
		return err
	}
	if a.fullLN, err = l.ln(al+"full_layer_layer_norm.", "weight", "bias", eps); err != nil {
		return err
	}
	m.bert = a
	if m.bertEncoder, err = l.linear(pre("bert_encoder")); err != nil {
		return err
	}

	// Prosody predictor.
	p := pre("predictor")
	for i := range cfg.NLayer {
		ls, err := l.lstm(p + "text_encoder.lstms." + strconv.Itoa(2*i) + ".")
		if err != nil {
			return err
		}
		fc, err := l.linear(p + "text_encoder.lstms." + strconv.Itoa(2*i+1) + ".fc.")
		if err != nil {
			return err
		}
		m.durEnc = append(m.durEnc, ls)
		m.durNorm = append(m.durNorm, fc)
	}
	if m.predLSTM, err = l.lstm(p + "lstm."); err != nil {
		return err
	}
	if m.durationProj, err = l.linear(p + "duration_proj.linear_layer."); err != nil {
		return err
	}
	if m.shared, err = l.lstm(p + "shared."); err != nil {
		return err
	}
	for i := range 3 {
		f, err := l.adainResBlk(p + "F0." + strconv.Itoa(i) + ".")
		if err != nil {
			return err
		}
		n, err := l.adainResBlk(p + "N." + strconv.Itoa(i) + ".")
		if err != nil {
			return err
		}
		m.f0Blocks = append(m.f0Blocks, f)
		m.nBlocks = append(m.nBlocks, n)
	}
	if m.f0Proj, err = l.conv(p+"F0_proj.", 1, 0, 1); err != nil {
		return err
	}
	if m.nProj, err = l.conv(p+"N_proj.", 1, 0, 1); err != nil {
		return err
	}

	// Text encoder.
	t := pre("text_encoder")
	if m.textEmb, err = l.tensor(t + "embedding.weight"); err != nil {
		return err
	}
	k := cfg.TextKernel
	for i := range cfg.NLayer {
		c, err := l.conv(t+"cnn."+strconv.Itoa(i)+".0.", 1, (k-1)/2, 1)
		if err != nil {
			return err
		}
		n, err := l.ln(t+"cnn."+strconv.Itoa(i)+".1.", "gamma", "beta", 1e-5)
		if err != nil {
			return err
		}
		m.textCNN = append(m.textCNN, c)
		m.textLN = append(m.textLN, n)
	}
	if m.textLSTM, err = l.lstm(t + "lstm."); err != nil {
		return err
	}

	// Decoder.
	d := pre("decoder")
	D := &kDecoder{}
	if D.f0Conv, err = l.conv(d+"F0_conv.", 2, 1, 1); err != nil {
		return err
	}
	if D.nConv, err = l.conv(d+"N_conv.", 2, 1, 1); err != nil {
		return err
	}
	if D.asrRes, err = l.conv(d+"asr_res.0.", 1, 0, 1); err != nil {
		return err
	}
	if D.encode, err = l.adainResBlk(d + "encode."); err != nil {
		return err
	}
	for i := 0; l.has(d + "decode." + strconv.Itoa(i) + ".conv1.bias"); i++ {
		blk, err := l.adainResBlk(d + "decode." + strconv.Itoa(i) + ".")
		if err != nil {
			return err
		}
		D.decode = append(D.decode, blk)
	}
	g := d + "generator."
	sw, _, err := l.host(g + "m_source.l_linear.weight")
	if err != nil {
		return err
	}
	if len(sw) != 9 {
		return fmt.Errorf("m_source.l_linear has %d harmonics, want 9", len(sw))
	}
	copy(D.srcW[:], sw)
	sb, _, err := l.host(g + "m_source.l_linear.bias")
	if err != nil {
		return err
	}
	D.srcB = sb[0]
	ic := cfg.ISTFTNet
	rates := ic.UpsampleRates
	for i, u := range rates {
		kk := ic.UpsampleKernels[i]
		up, err := l.convT(g+"ups."+strconv.Itoa(i)+".", u, (kk-u)/2, 0)
		if err != nil {
			return err
		}
		D.ups = append(D.ups, up)
		var nc *kConv
		var nr *kResBlock1
		is := strconv.Itoa(i)
		if i+1 < len(rates) {
			sf := 1
			for _, r := range rates[i+1:] {
				sf *= r
			}
			if nc, err = l.conv(g+"noise_convs."+is+".", sf, (sf+1)/2, 1); err != nil {
				return err
			}
			if nr, err = l.resBlock1(g+"noise_res."+is+".", 7, []int{1, 3, 5}); err != nil {
				return err
			}
		} else {
			if nc, err = l.conv(g+"noise_convs."+is+".", 1, 0, 1); err != nil {
				return err
			}
			if nr, err = l.resBlock1(g+"noise_res."+is+".", 11, []int{1, 3, 5}); err != nil {
				return err
			}
		}
		D.noiseConvs = append(D.noiseConvs, nc)
		D.noiseRes = append(D.noiseRes, nr)
		for j, rk := range ic.ResKernels {
			rb, err := l.resBlock1(g+"resblocks."+strconv.Itoa(i*len(ic.ResKernels)+j)+".", rk, ic.ResDilations[j])
			if err != nil {
				return err
			}
			D.resblocks = append(D.resblocks, rb)
		}
	}
	if D.convPost, err = l.conv(g+"conv_post.", 1, 3, 1); err != nil {
		return err
	}
	m.dec = D
	return nil
}
