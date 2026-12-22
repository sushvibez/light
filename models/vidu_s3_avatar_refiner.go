package models

import (
	"fmt"

	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/ops"
	"github.com/sushvibez/light/tensor"
)

// The Avatar refiner (ViduS3DenseRefiner, task "avatar") is the Editing
// refiner with an audio stream: the chunk's DAC latents (with the previous
// chunk's last two tokens in front) are embedded and attend jointly with
// the video tokens. It refines windows of three body frames: the first call
// takes the head frame and the first chunk (4 LR frames), later calls the
// previous LR frame and a chunk; the first frame of each window is replaced
// by the HR reference (the portrait at twice the size, then the last
// decoded frame re-encoded) and kept at t = 0.

// AvatarNoiseFrame is the absolute frame index of the first new frame of
// the next RefineAvatar call (the index of its per-frame refiner noise,
// ViduS3RefinerNoise).
func (m *ViduS3Refiner) AvatarNoiseFrame() int {
	if m.prevLR == nil {
		return m.nextStart + 1
	}
	return m.nextStart
}

// RefineAvatar upscales and refines one window. lr is (1, C, 1 + n, h, w)
// on the first call (the head and n body frames) and (1, C, n, h, w) after,
// 1 ≤ n ≤ 3; reference is the HR reference (1, C, 1, 2h, 2w); audio is the
// window's DAC latents (1, dac_channels, round(25n/3)); noise(f) gives the
// unit noise (1, C, 1, 2h, 2w) of absolute frame f. It returns the refined
// window with its reference frame on the first call, (1, C, 1 + n, 2h, 2w),
// and the n new frames after.
func (m *ViduS3Refiner) RefineAvatar(lr, reference, audio *tensor.Tensor, noise func(frame int) (*tensor.Tensor, error)) (*tensor.Tensor, error) {
	C := m.Cfg.VideoChannels
	if !m.Cfg.avatar() {
		return nil, fmt.Errorf("vidu s3 refiner: not an Avatar refiner")
	}
	if lr == nil || lr.Rank() != 5 || lr.Dim(0) != 1 || lr.Dim(1) != C {
		return nil, fmt.Errorf("vidu s3 avatar refiner: window must be (1, %d, T, h, w)", C)
	}
	first := m.prevLR == nil
	frames, h, w := lr.Dim(2), lr.Dim(3), lr.Dim(4)
	body := frames
	if first {
		body--
	}
	if body < 1 || body > 3 {
		return nil, fmt.Errorf("vidu s3 avatar refiner: %d body frames (1 to 3)", body)
	}
	H, W := 2*h, 2*w
	if reference == nil || reference.Rank() != 5 || reference.Dim(1) != C || reference.Dim(2) != 1 ||
		reference.Dim(3) != H || reference.Dim(4) != W {
		return nil, fmt.Errorf("vidu s3 avatar refiner: reference must be (1, %d, 1, %d, %d)", C, H, W)
	}
	nA := (25*body + 1) / 3 // round(25·body/3)
	if audio == nil || audio.Rank() != 3 || audio.Dim(1) != m.Cfg.DACChannels || audio.Dim(2) != nA {
		return nil, fmt.Errorf("vidu s3 avatar refiner: audio must be (1, %d, %d)", m.Cfg.DACChannels, nA)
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
	T := frames
	if !first {
		T++
	}
	firstNew := m.AvatarNoiseFrame()
	parts := []*tensor.Tensor{toDev(reference)}
	for f := 1; f < T; f++ {
		n, err := noise(firstNew + f - 1)
		if err != nil {
			return nil, err
		}
		if n == nil || n.Rank() != 5 || n.Dim(1) != C || n.Dim(2) != 1 || n.Dim(3) != H || n.Dim(4) != W {
			return nil, fmt.Errorf("vidu s3 avatar refiner: noise must be (1, %d, 1, %d, %d)", C, H, W)
		}
		fr := o.narrow(state, 2, f, 1)
		parts = append(parts, o.add(o.affine(fr, 0.5, 0), o.affine(toDev(n), 0.5, 0)))
	}
	state = o.cat(2, parts...)
	dac := toDev(audio)
	tokens := dac
	if m.dacTail != nil {
		tokens = o.cat(2, m.dacTail, dac)
	}
	if o.err != nil {
		return nil, o.err
	}
	vel := m.velocityAvatar(o, state, tokens)
	noisy := o.narrow(state, 2, 1, T-1)
	out := o.sub(noisy, o.affine(o.narrow(vel, 2, 1, T-1), 0.5, 0))
	if first {
		out = o.cat(2, o.narrow(state, 2, 0, 1), out)
	}
	if o.err != nil {
		return nil, o.err
	}
	out = o.reshape(out, out.Shape().Dims()...)
	m.prevLR = o.reshape(o.narrow(cur, 2, frames-1, 1), 1, C, 1, h, w)
	m.dacTail = o.reshape(o.narrow(dac, 2, nA-2, 2), 1, m.Cfg.DACChannels, 2)
	if o.err != nil {
		return nil, o.err
	}
	m.nextStart += frames
	return out, nil
}

// velocityAvatar is the DiT on a window state (1, C, T, H, W) whose first
// frame is the clean reference, with the audio tokens (1, dac, nA).
func (m *ViduS3Refiner) velocityAvatar(o *iop, state, audio *tensor.Tensor) *tensor.Tensor {
	C, Hh, Dh := m.Cfg.VideoChannels, m.Cfg.NumHeads, m.Cfg.headDim()
	T, H, W := state.Dim(2), state.Dim(3), state.Dim(4)
	N := T * H * W
	P := H * W
	nA := audio.Dim(2)
	rope, err := viduVideoRope([]viduGrid{{T: T, H: H, W: W}}, Dh, "exp", m.dev)
	if err != nil {
		o.err = err
		return nil
	}
	inv := float32(1 / m.Cfg.RopeInterpolate)
	arope, err := newViduRope(nA, Dh, [][2]int{{0, Dh / 4}}, "exp", func(tok, _ int) float32 { return float32(tok) * inv }, m.dev)
	if err != nil {
		o.err = err
		return nil
	}
	x := o.reshape(o.perm(o.reshape(state, C, N), 1, 0), N, C)
	x = viduHeadNorm(o, m.patch.forward(o, x), m.patchNorm)
	D := m.Cfg.DACChannels
	a := o.reshape(o.perm(o.reshape(audio, D, nA), 1, 0), nA, D)
	a = viduHeadNorm(o, m.aEmbed.forward(o, a), m.aNorm)
	for _, b := range m.blocks {
		in := viduSelect(o, m.rms(o, x), P, b.mod[0][0], b.mod[1][0])
		q, k, v := viduQKV(o, b.qkv.forward(o, in), Hh, Dh)
		q = rope.apply(o, viduHeadNorm(o, q, b.qn))
		k = rope.apply(o, viduHeadNorm(o, k, b.kn))
		aq, ak, av := viduQKV(o, b.aqkv.forward(o, o.mul(m.rms(o, a), b.amod[0])), Hh, Dh)
		aq = arope.apply(o, viduHeadNorm(o, aq, b.aqn))
		ak = arope.apply(o, viduHeadNorm(o, ak, b.akn))
		att := viduAttend(o, o.cat(0, q, aq), o.cat(0, k, ak), o.cat(0, v, av), m.bf16)
		vx := b.proj.forward(o, o.narrow(att, 0, 0, N))
		ax := b.aproj.forward(o, o.narrow(att, 0, N, nA))
		x = o.add(x, viduSelect(o, m.rms(o, vx), P, b.mod[0][1], b.mod[1][1]))
		in = viduSelect(o, m.rms(o, x), P, b.mod[0][2], b.mod[1][2])
		x = o.add(x, viduSelect(o, m.rms(o, b.mlp.forward(o, in)), P, b.mod[0][3], b.mod[1][3]))
		a = o.add(a, o.mul(m.rms(o, ax), b.amod[1]))
		a = o.add(a, o.mul(m.rms(o, b.amlp.forward(o, o.mul(m.rms(o, a), b.amod[2]))), b.amod[3]))
		if o.err != nil {
			return nil
		}
	}
	v := m.final.forward(o, viduSelect(o, m.rms(o, x), P, m.finalScale[0], m.finalScale[1]))
	return o.reshape(o.perm(v, 1, 0), 1, C, T, H, W)
}
