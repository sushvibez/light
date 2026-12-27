package models

import (
	"fmt"
	"math"
	"math/rand/v2"
	"strconv"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/ops"
	"github.com/sushvibez/light/tensor"
)

// GLM4VoiceHiFT is CosyVoice's HiFTGenerator (HiFTNet: neural source
// filter + iSTFTNet) as GLM-4-Voice ships it: an F0 predictor on the mel,
// a harmonic sine source at the output rate, two transposed-convolution
// upsamplings fused with the source's STFT, and an inverse STFT.
type GLM4VoiceHiFT struct {
	Cfg GLM4VoiceHiFTConfig
	// CUDAPhase sums the sine source's phase (SineGen's torch.cumsum) as
	// torch does on CUDA (GLM4VoicePhaseSumCUDA); off, as torch's CPU
	// cumsum does (in float64). Over a long clip the two part by a few
	// 1e-2 of the waveform, as the release's own CPU and CUDA vocoders do.
	CUDAPhase bool
	dev       device.Device

	f0Convs  []*kConv
	f0Cls    *kLinear
	srcW     []float32 // m_source.l_linear: harmonics → 1
	srcB     float32
	convPre  *kConv
	ups      []*kConvT
	srcDowns []*kConv
	srcRes   []*glm4vResBlock
	res      []*glm4vResBlock // len(ups) × len(resblock kernels)
	convPost *kConv
}

// glm4vResBlock is HiFT's ResBlock: (Snake, dilated conv, Snake, conv)
// residual units.
type glm4vResBlock struct {
	convs1, convs2 []*kConv
	a1, inv1       []*tensor.Tensor // (1, C, 1) alpha and 1 / (alpha + 1e-9)
	a2, inv2       []*tensor.Tensor
}

func loadGLM4VoiceHiFT(cfg GLM4VoiceHiFTConfig, l *kokoroLoader) (*GLM4VoiceHiFT, error) {
	h := &GLM4VoiceHiFT{Cfg: cfg, dev: l.dev}
	var err error
	for i := range 5 {
		c, err := l.conv("f0_predictor.condnet."+strconv.Itoa(2*i)+".", 1, 1, 1)
		if err != nil {
			return nil, err
		}
		h.f0Convs = append(h.f0Convs, c)
	}
	if h.f0Cls, err = l.linear("f0_predictor.classifier."); err != nil {
		return nil, err
	}
	w, _, err := l.host("m_source.l_linear.weight")
	if err != nil {
		return nil, err
	}
	if len(w) != cfg.NbHarmonics+1 {
		return nil, fmt.Errorf("m_source.l_linear: %d weights, want %d", len(w), cfg.NbHarmonics+1)
	}
	h.srcW = w
	b, _, err := l.host("m_source.l_linear.bias")
	if err != nil {
		return nil, err
	}
	h.srcB = b[0]
	if h.convPre, err = l.conv("conv_pre.", 1, 3, 1); err != nil {
		return nil, err
	}
	resBlock := func(p string, k int, dils []int) (*glm4vResBlock, error) {
		rb := &glm4vResBlock{}
		for j, d := range dils {
			js := strconv.Itoa(j)
			c1, err := l.conv(p+"convs1."+js+".", 1, (k*d-d)/2, d)
			if err != nil {
				return nil, err
			}
			c2, err := l.conv(p+"convs2."+js+".", 1, (k-1)/2, 1)
			if err != nil {
				return nil, err
			}
			rb.convs1 = append(rb.convs1, c1)
			rb.convs2 = append(rb.convs2, c2)
			for _, side := range []struct {
				name   string
				a, inv *[]*tensor.Tensor
			}{{"activations1.", &rb.a1, &rb.inv1}, {"activations2.", &rb.a2, &rb.inv2}} {
				a, _, err := l.host(p + side.name + js + ".alpha")
				if err != nil {
					return nil, err
				}
				inv := make([]float32, len(a))
				for i, v := range a {
					inv[i] = 1 / (v + float32(1e-9))
				}
				at, err := l.up(a, 1, len(a), 1)
				if err != nil {
					return nil, err
				}
				it, err := l.up(inv, 1, len(a), 1)
				if err != nil {
					return nil, err
				}
				*side.a = append(*side.a, at)
				*side.inv = append(*side.inv, it)
			}
		}
		return rb, nil
	}
	nUp := len(cfg.UpsampleRates)
	for i, u := range cfg.UpsampleRates {
		k := cfg.UpsampleKernelSizes[i]
		c, err := l.convT("ups."+strconv.Itoa(i)+".", u, (k-u)/2, 0)
		if err != nil {
			return nil, err
		}
		h.ups = append(h.ups, c)
	}
	// Source downsampling: cumulative rates [1, u_last, …] reversed.
	cum := make([]int, nUp)
	cum[0] = 1
	for i := 1; i < nUp; i++ {
		cum[i] = cum[i-1] * cfg.UpsampleRates[nUp-i]
	}
	for i := range nUp {
		u := cum[nUp-1-i]
		p := "source_downs." + strconv.Itoa(i) + "."
		var c *kConv
		if u == 1 {
			c, err = l.conv(p, 1, 0, 1)
		} else {
			c, err = l.conv(p, u, u/2, 1)
		}
		if err != nil {
			return nil, err
		}
		h.srcDowns = append(h.srcDowns, c)
		rb, err := resBlock("source_resblocks."+strconv.Itoa(i)+".", cfg.SourceResblockKernelSizes[i], cfg.SourceResblockDilations[i])
		if err != nil {
			return nil, err
		}
		h.srcRes = append(h.srcRes, rb)
	}
	nk := len(cfg.ResblockKernelSizes)
	for i := range nUp {
		for j := range nk {
			rb, err := resBlock("resblocks."+strconv.Itoa(i*nk+j)+".", cfg.ResblockKernelSizes[j], cfg.ResblockDilationSizes[j])
			if err != nil {
				return nil, err
			}
			h.res = append(h.res, rb)
		}
	}
	if h.convPost, err = l.conv("conv_post.", 1, 3, 1); err != nil {
		return nil, err
	}
	return h, nil
}

func (rb *glm4vResBlock) forward(x *tensor.Tensor) (*tensor.Tensor, error) {
	for j := range rb.convs1 {
		xt, err := snake(x, rb.a1[j], rb.inv1[j])
		if err != nil {
			return nil, err
		}
		if xt, err = rb.convs1[j].forward(xt); err != nil {
			return nil, err
		}
		if xt, err = snake(xt, rb.a2[j], rb.inv2[j]); err != nil {
			return nil, err
		}
		if xt, err = rb.convs2[j].forward(xt); err != nil {
			return nil, err
		}
		if x, err = ops.Add(xt, x); err != nil {
			return nil, err
		}
	}
	return x, nil
}

// upsampleFactor is the output samples per mel frame.
func (h *GLM4VoiceHiFT) upsampleFactor() int {
	u := h.Cfg.ISTFT.HopLen
	for _, r := range h.Cfg.UpsampleRates {
		u *= r
	}
	return u
}

// F0 is ConvRNNF0Predictor: the F0 (Hz) of each mel frame of (1, mels, N).
func (h *GLM4VoiceHiFT) F0(mel *tensor.Tensor) ([]float32, error) {
	x := mel
	var err error
	for _, c := range h.f0Convs {
		if x, err = c.forward(x); err != nil {
			return nil, err
		}
		if x, err = ops.ELU(x, 1); err != nil {
			return nil, err
		}
	}
	if x, err = transposeC(x); err != nil { // (1, N, C)
		return nil, err
	}
	if x, err = h.f0Cls.forward(x); err != nil {
		return nil, err
	}
	f0, err := kHost(x)
	if err != nil {
		return nil, err
	}
	for i, v := range f0 {
		f0[i] = float32(math.Abs(float64(v)))
	}
	return f0, nil
}

// GLM4VoiceSourceNoise are the sine generator's random draws: Phase holds
// one initial phase per harmonic (the first is 0), Noise (harmonics ×
// samples) standard normal values. Nil fields are drawn from Seed.
type GLM4VoiceSourceNoise struct {
	Phase []float32
	Noise []float32
	Seed  uint64
}

// Source is SourceModuleHnNSF over F0 upsampled (nearest) to the output
// rate: the merged harmonic excitation, one value per output sample. The
// arithmetic follows the reference in float32, the phase summed as torch's
// cumsum on the CPU (in float64) or, with CUDAPhase, as on CUDA.
func (h *GLM4VoiceHiFT) Source(f0 []float32, rnd GLM4VoiceSourceNoise) ([]float32, error) {
	cfg := h.Cfg
	U := h.upsampleFactor()
	L := len(f0) * U
	nh := cfg.NbHarmonics + 1
	phase, noise := rnd.Phase, rnd.Noise
	if phase == nil || noise == nil {
		rng := rand.New(rand.NewPCG(rnd.Seed, rnd.Seed^0x5851f42d4c957f2d))
		if phase == nil {
			phase = make([]float32, nh)
			for i := 1; i < nh; i++ {
				phase[i] = float32(-math.Pi + 2*math.Pi*rng.Float64())
			}
		}
		if noise == nil {
			noise = make([]float32, nh*L)
			for i := range noise {
				noise[i] = float32(rng.NormFloat64())
			}
		}
	}
	if len(phase) != nh || len(noise) != nh*L {
		return nil, fmt.Errorf("glm4-voice hift: %d phases and %d noise values, want %d and %d × %d", len(phase), len(noise), nh, nh, L)
	}
	phase = append([]float32{0}, phase[1:]...) // the fundamental starts at phase 0
	sr := float32(cfg.SamplingRate)
	// F_mat[k] = f0 · (k+1) / sr, then its running sum along time.
	cum := make([]float32, nh*L)
	for k := range nh {
		row := cum[k*L : (k+1)*L]
		for t := range row {
			row[t] = f0[t/U] * float32(k+1) / sr
		}
	}
	if h.CUDAPhase {
		GLM4VoicePhaseSumCUDA(cum, nh, L)
	} else {
		for k := range nh {
			var acc float64
			row := cum[k*L : (k+1)*L]
			for t, v := range row {
				acc += float64(v)
				row[t] = float32(acc)
			}
		}
	}
	twoPi := float32(2 * math.Pi)
	amp := float32(cfg.NSFAlpha)
	std := float32(cfg.NSFSigma)
	thr := float32(cfg.NSFVoicedThreshold)
	merged := make([]float32, L)
	sines := make([]float32, nh)
	for t := range L {
		f := f0[t/U]
		uv := float32(0)
		if f > thr {
			uv = 1
		}
		namp := uv*std + (1-uv)*amp/3
		for k := range nh {
			c := cum[k*L+t]
			r := c - float32(math.Floor(float64(c)))
			theta := twoPi * r
			s := amp * float32(math.Sin(float64(theta+phase[k])))
			sines[k] = s*uv + namp*noise[k*L+t]
		}
		var y float32
		for k, s := range sines {
			y += h.srcW[k] * s
		}
		merged[t] = float32(math.Tanh(float64(y + h.srcB)))
	}
	return merged, nil
}

// GLM4VoicePhaseSumCUDA is torch.cumsum along the last dimension of a
// contiguous float32 (rows × n) tensor as PyTorch's CUDA kernel sums it
// (tensor_kernel_scan_innermost_dim in ATen/native/cuda/ScanUtils.cuh):
// each row in blocks of 2·X values (X = 2^lg threads, lg picked from the
// shape as get_log_num_threads_x_inner_scan does), the running total of
// the earlier blocks added to a block's first value, then a Sklansky scan
// in float32 inside the block. In place.
func GLM4VoicePhaseSumCUDA(x []float32, rows, n int) {
	if rows < 1 || n < 1 {
		return
	}
	lx, ly := 0, 0
	for 1<<lx < n {
		lx++
	}
	for 1<<ly < rows {
		ly++
	}
	lg := min(max((9+lx-ly)/2, 4), 9)
	X := 1 << lg
	buf := make([]float32, 2*X)
	for r := range rows {
		row := x[r*n : (r+1)*n]
		var total float32
		for b := 0; b < n; b += 2 * X {
			for i := range buf {
				buf[i] = 0
				if b+i < n {
					buf[i] = row[b+i]
				}
			}
			buf[0] += total
			for m := 0; m <= lg; m++ {
				s := 1 << m
				for tx := range X {
					a := ((tx >> m) << (m + 1)) | s
					buf[a+tx%s] += buf[a-1]
				}
			}
			for i := 0; i < 2*X && b+i < n; i++ {
				row[b+i] = buf[i]
			}
			total = buf[2*X-1]
		}
	}
}

// hiftSTFT is torch.stft(center=True, reflect padding, periodic Hann
// window, onesided) of x: the real parts, then the imaginary parts, as
// (n_fft + 2) rows × frames.
func hiftSTFT(x []float32, nfft, hop int) ([]float32, int) {
	L := len(x)
	pad := nfft / 2
	xp := make([]float64, L+2*pad)
	for i := range xp {
		j := i - pad
		if j < 0 {
			j = -j
		} else if j >= L {
			j = 2*(L-1) - j
		}
		xp[i] = float64(x[min(max(j, 0), L-1)])
	}
	frames := L/hop + 1
	bins := nfft/2 + 1
	win := hann(nfft)
	cs, sn := dftTables(nfft)
	out := make([]float32, 2*bins*frames)
	for f := range frames {
		seg := xp[f*hop : f*hop+nfft]
		for k := range bins {
			var re, im float64
			for i, v := range seg {
				wv := v * win[i]
				re += wv * cs[(k*i)%nfft]
				im -= wv * sn[(k*i)%nfft]
			}
			out[k*frames+f] = float32(re)
			out[(bins+k)*frames+f] = float32(im)
		}
	}
	return out, frames
}

// hiftISTFT is the generator's output stage on (n_fft + 2) × frames
// conv_post outputs: magnitude exp(first half) clipped at 100, phase
// sin(second half), torch.istft(center=True, periodic Hann window).
func hiftISTFT(x []float32, frames, nfft, hop int) []float32 {
	bins := nfft/2 + 1
	win := hann(nfft)
	cs, sn := dftTables(nfft)
	total := nfft + hop*(frames-1)
	y := make([]float64, total)
	env := make([]float64, total)
	frame := make([]float64, nfft)
	re := make([]float64, bins)
	im := make([]float64, bins)
	for f := range frames {
		for k := range bins {
			mag := min(float32(math.Exp(float64(x[k*frames+f]))), 100)
			ph := float32(math.Sin(float64(x[(bins+k)*frames+f])))
			re[k] = float64(mag * float32(math.Cos(float64(ph))))
			im[k] = float64(mag * float32(math.Sin(float64(ph))))
		}
		for i := range nfft {
			v := re[0]
			if nfft%2 == 0 {
				if i%2 == 0 {
					v += re[bins-1]
				} else {
					v -= re[bins-1]
				}
			}
			last := bins - 1
			if nfft%2 == 1 {
				last = bins
			}
			for k := 1; k < last; k++ {
				idx := (k * i) % nfft
				v += 2 * (re[k]*cs[idx] - im[k]*sn[idx])
			}
			frame[i] = v / float64(nfft)
		}
		off := f * hop
		for i := range nfft {
			y[off+i] += frame[i] * win[i]
			env[off+i] += win[i] * win[i]
		}
	}
	pad := nfft / 2
	n := hop * (frames - 1)
	out := make([]float32, n)
	for i := range out {
		v := y[pad+i]
		if e := env[pad+i]; e > 1e-11 {
			v /= e
		}
		out[i] = float32(v)
	}
	return out
}

// Vocode turns a (mels × frames) mel into 22.05 kHz samples
// (HiFTGenerator.inference without a cache).
func (h *GLM4VoiceHiFT) Vocode(mel []float32, frames int, rnd GLM4VoiceSourceNoise) ([]float32, error) {
	return h.vocode(mel, frames, rnd, nil)
}

// vocode is Vocode with the F0 curve given (nil: predicted from the mel).
func (h *GLM4VoiceHiFT) vocode(mel []float32, frames int, rnd GLM4VoiceSourceNoise, f0 []float32) ([]float32, error) {
	wav, _, err := h.vocodeCached(mel, frames, rnd, f0, nil)
	return wav, err
}

// vocodeCached is HiFTGenerator.inference(mel, cache_source): the source's
// first len(cache) samples replaced by cache (the previous streamed call's
// last ones), returning the speech and the source it used.
func (h *GLM4VoiceHiFT) vocodeCached(mel []float32, frames int, rnd GLM4VoiceSourceNoise, f0, cache []float32) ([]float32, []float32, error) {
	cfg := h.Cfg
	if len(mel) != cfg.InChannels*frames || frames < 1 {
		return nil, nil, fmt.Errorf("glm4-voice hift: mel has %d values, want %d × %d", len(mel), cfg.InChannels, frames)
	}
	x, err := tensor.New(mel, []int{1, cfg.InChannels, frames}, h.dev)
	if err != nil {
		return nil, nil, err
	}
	if f0 == nil {
		if f0, err = h.F0(x); err != nil {
			return nil, nil, err
		}
	}
	src, err := h.Source(f0, rnd)
	if err != nil {
		return nil, nil, err
	}
	if len(cache) > len(src) {
		return nil, nil, fmt.Errorf("glm4-voice hift: a source cache of %d samples for %d", len(cache), len(src))
	}
	copy(src, cache) // "use cache_source to avoid glitch"
	nfft, hop := cfg.ISTFT.NFFT, cfg.ISTFT.HopLen
	spec, sf := hiftSTFT(src, nfft, hop)
	s, err := tensor.New(spec, []int{1, nfft + 2, sf}, h.dev)
	if err != nil {
		return nil, nil, err
	}
	if x, err = h.convPre.forward(x); err != nil {
		return nil, nil, err
	}
	nk := len(cfg.ResblockKernelSizes)
	for i, up := range h.ups {
		if x, err = ops.LeakyReLU(x, cfg.LReLUSlope); err != nil {
			return nil, nil, err
		}
		if x, err = up.forward(x); err != nil {
			return nil, nil, err
		}
		if i == len(h.ups)-1 { // ReflectionPad1d((1, 0))
			first, err := x.Narrow(2, 1, 1)
			if err != nil {
				return nil, nil, err
			}
			if first, err = first.Contiguous(); err != nil {
				return nil, nil, err
			}
			if x, err = ops.Concat([]*tensor.Tensor{first, x}, 2); err != nil {
				return nil, nil, err
			}
		}
		si, err := h.srcDowns[i].forward(s)
		if err != nil {
			return nil, nil, err
		}
		if si, err = h.srcRes[i].forward(si); err != nil {
			return nil, nil, err
		}
		if x, err = ops.Add(x, si); err != nil {
			return nil, nil, err
		}
		var xs *tensor.Tensor
		for j := range nk {
			r, err := h.res[i*nk+j].forward(x)
			if err != nil {
				return nil, nil, err
			}
			if xs == nil {
				xs = r
			} else if xs, err = ops.Add(xs, r); err != nil {
				return nil, nil, err
			}
		}
		if x, err = ops.Affine(xs, 1/float64(nk), 0); err != nil {
			return nil, nil, err
		}
	}
	if x, err = ops.LeakyReLU(x, 0.01); err != nil {
		return nil, nil, err
	}
	if x, err = h.convPost.forward(x); err != nil {
		return nil, nil, err
	}
	out, err := kHost(x)
	if err != nil {
		return nil, nil, err
	}
	wav := hiftISTFT(out, x.Dim(2), nfft, hop)
	lim := float32(cfg.AudioLimit)
	for i, v := range wav {
		wav[i] = min(max(v, -lim), lim)
	}
	return wav, src, nil
}

// Synthesize decodes speech tokens to 22.05 kHz audio in one pass
// (AudioDecoder.offline_inference): the flow's mel, then the vocoder.
func (d *GLM4VoiceDecoder) Synthesize(tokens []int, seed uint64) ([]float32, error) {
	mel, frames, err := d.Flow.Mel(GLM4VoiceFlowInput{Tokens: tokens, Seed: seed})
	if err != nil {
		return nil, err
	}
	return d.HiFT.Vocode(mel, frames, GLM4VoiceSourceNoise{Seed: seed + 1})
}
