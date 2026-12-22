package models

import (
	"crypto/sha256"
	"encoding/binary"
	"fmt"
	"math/rand"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/nn"
	"github.com/sushvibez/light/ops"
	"github.com/sushvibez/light/tensor"
)

// ViduS3Refiner is ViduS3DenseRefiner for Editing: a learned 2x latent
// upscaler, then one t = 0.5 Euler step of a dense DiT over a two-frame
// window (the previous HR frame as a clean reference, the new one noised
// halfway).
type ViduS3Refiner struct {
	Cfg ViduS3Config

	dev        device.Device
	bf16       bool
	patch      *viduLin
	patchNorm  *tensor.Tensor
	blocks     []*viduRefBlock
	final      *viduLin
	finalScale [2]*tensor.Tensor // rows for t = 0 (reference frame) and t = 0.5
	up         *viduUpscaler
	onesD      *tensor.Tensor

	prevLR    *tensor.Tensor
	nextStart int

	// Avatar (vidu_s3_avatar_refiner.go): the DAC audio stream.
	aEmbed  *viduLin
	aNorm   *tensor.Tensor
	dacTail *tensor.Tensor
}

type viduRefBlock struct {
	qkv, proj *viduLin
	qn, kn    *tensor.Tensor
	mlp       viduMLP
	mod       [2][4]*tensor.Tensor
	// Avatar's audio stream (nil for Editing), modulated at t = 0.
	aqkv, aproj *viduLin
	aqn, akn    *tensor.Tensor
	amlp        viduMLP
	amod        [4]*tensor.Tensor
}

type viduConv struct {
	w, b *tensor.Tensor
}

type viduUpBlock struct {
	c1, c2   viduConv
	n1w, n1b *tensor.Tensor
	n2w, n2b *tensor.Tensor
}

// viduUpscaler is LatentUpscaler: Conv3d / GroupNorm(32) / SiLU blocks,
// a per-frame Conv2d + pixel shuffle 2x, more blocks, and a bilinear skip.
type viduUpscaler struct {
	in         viduConv
	inNW, inNB *tensor.Tensor
	res, post  []viduUpBlock
	upsample   viduConv
	out        viduConv
}

// LoadViduS3Refiner loads an Editing refiner folder (config.json +
// safetensors; the release is groupwise W8A8) at F32 on dev.
func LoadViduS3Refiner(dir string, dev device.Device) (*ViduS3Refiner, error) {
	return LoadViduS3RefinerOpts(dir, dev, false)
}

// LoadViduS3RefinerOpts is LoadViduS3Refiner; storage16 loads the linear
// weights straight to BF16 (Use16).
func LoadViduS3RefinerOpts(dir string, dev device.Device, storage16 bool) (*ViduS3Refiner, error) {
	cfg, err := readViduS3Config(dir)
	if err != nil {
		return nil, err
	}
	if cfg.UpscalerChannels <= 0 || cfg.UpscalerChannels%32 != 0 {
		return nil, fmt.Errorf("vidu s3: %s is not a refiner (upscaler_channels %d)", dir, cfg.UpscalerChannels)
	}
	hf, err := loadCheckpointTensors(dir)
	if err != nil {
		return nil, err
	}
	m := &ViduS3Refiner{Cfg: cfg, dev: dev, bf16: storage16}
	l := viduLoader{idolLoader: &idolLoader{hf: hf, dev: dev}, bf16: storage16}
	m.patch = l.lin("patch_embed.0")
	m.patchNorm = l.param("patch_embed.1.weight")
	t1, t2 := l.linear("timestep_embed.linear1"), l.linear("timestep_embed.linear2")
	finalMod := l.linear("final_layer.adaln_modulation.1")
	m.final = l.lin("final_layer.linear")
	var mods, amods []*nn.Linear
	if cfg.avatar() {
		m.aEmbed = l.lin("a_embed.0")
		m.aNorm = l.param("a_embed.1.weight")
	}
	for i := range cfg.NumLayers {
		p := fmt.Sprintf("vidu_blocks.%d.", i)
		a := p + "self_attention."
		b := &viduRefBlock{
			qkv: l.lin(a + "x_qkv"), proj: l.lin(a + "x_proj"),
			qn: l.param(a + "q_layernorm.weight"), kn: l.param(a + "k_layernorm.weight"),
			mlp: l.mlp(p + "x_mlp"),
		}
		if cfg.avatar() {
			b.aqkv, b.aproj = l.lin(a+"a_qkv"), l.lin(a+"a_proj")
			b.aqn, b.akn = l.param(a+"a_q_layernorm.weight"), l.param(a+"a_k_layernorm.weight")
			b.amlp = l.mlp(p + "a_mlp")
			amods = append(amods, l.linear(p+"a_adamod.modulate_proj"))
		}
		m.blocks = append(m.blocks, b)
		mods = append(mods, l.linear(p+"x_adamod.modulate_proj"))
	}
	conv := func(name string) viduConv { return viduConv{l.param(name + ".weight"), l.param(name + ".bias")} }
	block := func(p string) viduUpBlock {
		return viduUpBlock{c1: conv(p + "conv1"), c2: conv(p + "conv2"),
			n1w: l.param(p + "norm1.weight"), n1b: l.param(p + "norm1.bias"),
			n2w: l.param(p + "norm2.weight"), n2b: l.param(p + "norm2.bias")}
	}
	u := &viduUpscaler{in: conv("upscaler.initial_conv"),
		inNW: l.param("upscaler.initial_norm.weight"), inNB: l.param("upscaler.initial_norm.bias"),
		upsample: conv("upscaler.upsampler.conv"), out: conv("upscaler.final_conv")}
	for i := range cfg.UpscalerBlocks {
		u.res = append(u.res, block(fmt.Sprintf("upscaler.res_blocks.%d.", i)))
		u.post = append(u.post, block(fmt.Sprintf("upscaler.post_upsample_res_blocks.%d.", i)))
	}
	m.up = u
	if l.err != nil {
		return nil, fmt.Errorf("vidu s3 refiner: %w", l.err)
	}
	o := &iop{}
	embs := [2]*tensor.Tensor{viduTimeEmbed(o, t1, t2, 0, dev), viduTimeEmbed(o, t1, t2, 0.5, dev)}
	for i, b := range m.blocks {
		for j := range 2 {
			b.mod[j] = viduAdaLN(o, mods[i], embs[j])
		}
		if amods != nil {
			b.amod = viduAdaLN(o, amods[i], embs[0])
		}
	}
	for j := range 2 {
		m.finalScale[j] = o.affine(o.lin(finalMod, o.un(ops.SiLU, embs[j])), 1, 1)
	}
	if o.err != nil {
		return nil, fmt.Errorf("vidu s3 refiner: %w", o.err)
	}
	if m.onesD, err = tensor.Ones(dtype.F32, []int{cfg.HiddenSize}, dev); err != nil {
		return nil, err
	}
	return m, nil
}

// Use16 stores the transformer's linear weights at BF16 (the upscaler
// stays F32, as in Vidu).
func (m *ViduS3Refiner) Use16() error {
	ls := []*viduLin{m.patch, m.final, m.aEmbed}
	for _, b := range m.blocks {
		ls = append(ls, b.qkv, b.proj, b.mlp.fc1, b.mlp.fc2, b.aqkv, b.aproj, b.amlp.fc1, b.amlp.fc2)
	}
	m.bf16 = true
	return viduUse16(ls)
}

// Reset starts a new video.
func (m *ViduS3Refiner) Reset() { m.prevLR, m.nextStart, m.dacTail = nil, 0, nil }

// ViduS3RefinerNoiseSeed is the per-frame seed Vidu derives for the
// refiner's noise (sha256 of "astra-windowed-refiner-v1:<seed>:<frame>").
// Vidu feeds it to a CUDA torch generator; Light seeds its own normal
// generator with it (ViduS3RefinerNoise).
func ViduS3RefinerNoiseSeed(seed int64, frame int) int64 {
	sum := sha256.Sum256([]byte(fmt.Sprintf("astra-windowed-refiner-v1:%d:%d", seed, frame)))
	return int64(binary.LittleEndian.Uint64(sum[:8]) % (1 << 63))
}

// ViduS3RefinerNoise is unit noise (1, C, 1, H, W) for one refiner frame.
func ViduS3RefinerNoise(seed int64, frame, C, H, W int) (*tensor.Tensor, error) {
	rng := rand.New(rand.NewSource(ViduS3RefinerNoiseSeed(seed, frame)))
	v := make([]float32, C*H*W)
	for i := range v {
		v[i] = float32(rng.NormFloat64())
	}
	return tensor.New(v, []int{1, C, 1, H, W}, device.CPU())
}

// Refine upscales and refines one low-resolution latent frame lr (1, C, 1,
// h, w) to (1, C, 1, 2h, 2w). The first frame of a video takes no
// reference; every later one the previous output frame re-encoded at HR
// (1, C, 1, 2h, 2w) (Vidu feeds back the decoded video). noise is the unit
// noise (1, C, 1, 2h, 2w).
func (m *ViduS3Refiner) Refine(lr, reference, noise *tensor.Tensor) (*tensor.Tensor, error) {
	C := m.Cfg.VideoChannels
	if m.Cfg.avatar() {
		return nil, fmt.Errorf("vidu s3 refiner: an Avatar refiner (RefineAvatar)")
	}
	if lr.Rank() != 5 || lr.Dim(0) != 1 || lr.Dim(1) != C || lr.Dim(2) != 1 {
		return nil, fmt.Errorf("vidu s3 refiner: frame %v, want (1, %d, 1, h, w)", lr.Shape(), C)
	}
	h, w := lr.Dim(3), lr.Dim(4)
	first := m.prevLR == nil
	if first != (reference == nil) {
		return nil, fmt.Errorf("vidu s3 refiner: the first frame takes no reference, every later one does")
	}
	H, W := 2*h, 2*w
	for _, t := range []*tensor.Tensor{reference, noise} {
		if t != nil && (t.Rank() != 5 || t.Dim(1) != C || t.Dim(2) != 1 || t.Dim(3) != H || t.Dim(4) != W) {
			return nil, fmt.Errorf("vidu s3 refiner: %v, want (1, %d, 1, %d, %d)", t.Shape(), C, H, W)
		}
	}
	o := &iop{}
	toDev := func(t *tensor.Tensor) *tensor.Tensor {
		r := o.do(func() (*tensor.Tensor, error) { return t.To(m.dev) })
		if o.err == nil && r.DType() != dtype.F32 {
			r = o.do(func() (*tensor.Tensor, error) { return ops.Cast(r, dtype.F32) })
		}
		return r
	}
	cur := toDev(lr)
	window := cur
	if !first {
		window = o.cat(2, m.prevLR, cur)
	}
	state := m.up.forward(o, window)
	prefix := 0
	if !first {
		prefix = 1
	}
	frame := o.narrow(state, 2, prefix, 1)
	frame = o.add(o.affine(frame, 0.5, 0), o.affine(toDev(noise), 0.5, 0))
	if !first {
		state = o.cat(2, toDev(reference), frame)
	} else {
		state = o.reshape(frame, 1, C, 1, H, W)
	}
	if o.err != nil {
		return nil, o.err
	}
	vel := m.velocity(o, state)
	vnew := o.narrow(vel, 2, prefix, 1)
	out := o.sub(frame, o.affine(vnew, 0.5, 0))
	out = o.reshape(out, 1, C, 1, H, W)
	if o.err != nil {
		return nil, o.err
	}
	m.prevLR = cur
	m.nextStart++
	return out, nil
}

// Upscale runs the latent upscaler alone on (1, C, T, h, w).
func (m *ViduS3Refiner) Upscale(x *tensor.Tensor) (*tensor.Tensor, error) {
	o := &iop{}
	xd := o.do(func() (*tensor.Tensor, error) { return x.To(m.dev) })
	return m.up.forward(o, xd), o.err
}

func (m *ViduS3Refiner) rms(o *iop, x *tensor.Tensor) *tensor.Tensor {
	return o.do(func() (*tensor.Tensor, error) { return ops.RMSNorm(x, m.onesD, 1e-6) })
}

// modulate multiplies the first P token rows by rows[0] and the rest by
// rows[1] (Vidu's selector: the reference frame at t = 0, the new frame at
// t = 0.5).
func viduSelect(o *iop, x *tensor.Tensor, P int, r0, r1 *tensor.Tensor) *tensor.Tensor {
	if o.err != nil {
		return nil
	}
	N := x.Dim(0)
	if P == 0 {
		return o.mul(x, r1)
	}
	return o.cat(0, o.mul(o.narrow(x, 0, 0, P), r0), o.mul(o.narrow(x, 0, P, N-P), r1))
}

// velocity is the DiT on a window state (1, C, T, H, W): the last frame
// is the noisy one.
func (m *ViduS3Refiner) velocity(o *iop, state *tensor.Tensor) *tensor.Tensor {
	C, Hh, Dh := m.Cfg.VideoChannels, m.Cfg.NumHeads, m.Cfg.headDim()
	T, H, W := state.Dim(2), state.Dim(3), state.Dim(4)
	N := T * H * W
	P := (T - 1) * H * W
	rope, err := viduVideoRope([]viduGrid{{T: T, H: H, W: W}}, Dh, "exp", m.dev)
	if err != nil {
		o.err = err
		return nil
	}
	x := o.reshape(o.perm(o.reshape(state, C, N), 1, 0), N, C)
	x = viduHeadNorm(o, m.patch.forward(o, x), m.patchNorm)
	for _, b := range m.blocks {
		in := viduSelect(o, m.rms(o, x), P, b.mod[0][0], b.mod[1][0])
		q, k, v := viduQKV(o, b.qkv.forward(o, in), Hh, Dh)
		q = rope.apply(o, viduHeadNorm(o, q, b.qn))
		k = rope.apply(o, viduHeadNorm(o, k, b.kn))
		a := b.proj.forward(o, viduAttend(o, q, k, v, m.bf16))
		x = o.add(x, viduSelect(o, m.rms(o, a), P, b.mod[0][1], b.mod[1][1]))
		in = viduSelect(o, m.rms(o, x), P, b.mod[0][2], b.mod[1][2])
		x = o.add(x, viduSelect(o, m.rms(o, b.mlp.forward(o, in)), P, b.mod[0][3], b.mod[1][3]))
		if o.err != nil {
			return nil
		}
	}
	v := m.final.forward(o, viduSelect(o, m.rms(o, x), P, m.finalScale[0], m.finalScale[1]))
	return o.reshape(o.perm(v, 1, 0), 1, C, T, H, W)
}

// --- upscaler -------------------------------------------------------------------

func (c viduConv) conv3d(o *iop, x *tensor.Tensor) *tensor.Tensor {
	return o.do(func() (*tensor.Tensor, error) { return ops.Conv3d(x, c.w, c.b, [3]int{1, 1, 1}, [3]int{1, 1, 1}) })
}

// gn is GroupNorm(32) on (1, C, T, H, W).
func viduGN(o *iop, x, w, b *tensor.Tensor) *tensor.Tensor {
	if o.err != nil {
		return nil
	}
	C, T, H, W := x.Dim(1), x.Dim(2), x.Dim(3), x.Dim(4)
	r := o.reshape(x, 1, C, T*H, W)
	y := o.do(func() (*tensor.Tensor, error) { return ops.GroupNorm(r, w, b, 32, 1e-5) })
	return o.reshape(y, 1, C, T, H, W)
}

func (b viduUpBlock) forward(o *iop, x *tensor.Tensor) *tensor.Tensor {
	h := o.un(ops.SiLU, viduGN(o, b.c1.conv3d(o, x), b.n1w, b.n1b))
	return o.un(ops.SiLU, o.add(x, viduGN(o, b.c2.conv3d(o, h), b.n2w, b.n2b)))
}

// viduFrames turns (1, C, T, H, W) into (T, C, H, W) and back.
func viduFrames(o *iop, x *tensor.Tensor) *tensor.Tensor {
	if o.err != nil {
		return nil
	}
	C, T, H, W := x.Dim(1), x.Dim(2), x.Dim(3), x.Dim(4)
	return o.reshape(o.perm(o.reshape(x, C, T, H, W), 1, 0, 2, 3), T, C, H, W)
}

func viduUnframes(o *iop, x *tensor.Tensor) *tensor.Tensor {
	if o.err != nil {
		return nil
	}
	T, C, H, W := x.Dim(0), x.Dim(1), x.Dim(2), x.Dim(3)
	return o.reshape(o.perm(x, 1, 0, 2, 3), 1, C, T, H, W)
}

func (u *viduUpscaler) forward(o *iop, x *tensor.Tensor) *tensor.Tensor {
	if o.err != nil {
		return nil
	}
	h, w := x.Dim(3), x.Dim(4)
	y := o.un(ops.SiLU, viduGN(o, u.in.conv3d(o, x), u.inNW, u.inNB))
	for _, b := range u.res {
		y = b.forward(o, y)
	}
	f := viduFrames(o, y)
	f = o.do(func() (*tensor.Tensor, error) {
		return ops.Conv2d(f, u.upsample.w, u.upsample.b, [2]int{1, 1}, [2]int{1, 1})
	})
	f = o.do(func() (*tensor.Tensor, error) { return ops.PixelShuffle(f, 2) })
	y = viduUnframes(o, f)
	for _, b := range u.post {
		y = b.forward(o, y)
	}
	skip := viduFrames(o, x)
	skip = o.do(func() (*tensor.Tensor, error) { return ops.UpsampleBilinear2d(skip, 2*h, 2*w, false) })
	return o.add(u.out.conv3d(o, y), viduUnframes(o, skip))
}
