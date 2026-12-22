package models

import (
	"fmt"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/nn"
	"github.com/sushvibez/light/ops"
	"github.com/sushvibez/light/tensor"
)

// HiDream-O1-Image (HiDream-ai/HiDream-O1-Image, -Dev): a Qwen3-VL 8B that
// generates in pixel space. The prompt (with any reference images as
// vision-tower tokens) runs causally; after it come a timestep token, the
// noisy image as 32 x 32 RGB patches (BottleneckPatchEmbed: 3072 → D/4 →
// D) and the reference images' clean patches. Those generation tokens
// attend to every token, the prompt's tokens only causally to the prompt,
// so the prompt's keys and values are computed once per image
// (HiDreamPrefix) and each step runs the generation tokens against them
// (HiDreamPredict). final_layer2 maps each target patch's last hidden state
// to its predicted clean pixels in [-1, 1]. Positions are interleaved
// MRoPE with the image patches at a fixed offset (get_rope_index_fix_point).
type HiDreamO1 struct {
	LM       *Llama
	Vision   *Qwen35Vision // loaded on the first reference image
	T1, T2   *nn.Linear    // t_embedder1.mlp.0 / .2 (256 → D → D)
	X1, X2   *nn.Linear    // x_embedder.proj1 (no bias) / proj2
	Final    *nn.Linear    // final_layer2.linear (D → 3072)
	Patch    int           // 32
	TmsToken int64         // <|tms_token|>
	repo     string
	dev      device.Device
	act      dtype.DType
}

// HiDreamO1Patch is the pixel patch side.
const HiDreamO1Patch = 32

// LoadHiDreamO1 loads the decoder, its LM head left out, and the
// generation heads at weightDT (BF16 on GPUs, F32 on CPU); the vision tower
// loads on the first call that needs it.
func LoadHiDreamO1(repo string, dev device.Device, weightDT dtype.DType) (*HiDreamO1, error) {
	lm, err := LoadCausalLMFromHFOpts(repo, dev, weightDT, CausalLMOptions{Layers: 1 << 20})
	if err != nil {
		return nil, fmt.Errorf("hidream-o1: %w", err)
	}
	if !lm.IsQwen3VL() {
		return nil, fmt.Errorf("hidream-o1: %s is not a Qwen3-VL checkpoint", repo)
	}
	hf, err := loadSafetensorsAuto(repo)
	if err != nil {
		return nil, err
	}
	D := lm.Cfg.HiddenSize
	P := HiDreamO1Patch
	m := &HiDreamO1{LM: lm, Patch: P, TmsToken: 151673, repo: repo, dev: dev, act: weightDT}
	lin := func(name string, in, out int, bias bool) (*nn.Linear, error) {
		w, ok := hf[name+".weight"]
		if !ok {
			return nil, fmt.Errorf("hidream-o1: %s: no %s.weight", repo, name)
		}
		l, err := nn.NewLinearPlaceholder(in, out, false, dev)
		if err != nil {
			return nil, err
		}
		if w, err = hdUpload(w, dev, weightDT); err != nil {
			return nil, err
		}
		if err := l.SetWeight(w); err != nil {
			return nil, fmt.Errorf("hidream-o1 %s: %w", name, err)
		}
		if bias {
			b, ok := hf[name+".bias"]
			if !ok {
				return nil, fmt.Errorf("hidream-o1: %s: no %s.bias", repo, name)
			}
			if l.B, err = hdUpload(b, dev, weightDT); err != nil {
				return nil, err
			}
		}
		return l, nil
	}
	if m.T1, err = lin("model.t_embedder1.mlp.0", 256, D, true); err != nil {
		return nil, err
	}
	if m.T2, err = lin("model.t_embedder1.mlp.2", D, D, true); err != nil {
		return nil, err
	}
	if m.X1, err = lin("model.x_embedder.proj1", 3*P*P, D/4, false); err != nil {
		return nil, err
	}
	if m.X2, err = lin("model.x_embedder.proj2", D/4, D, true); err != nil {
		return nil, err
	}
	if m.Final, err = lin("model.final_layer2.linear", D, 3*P*P, true); err != nil {
		return nil, err
	}
	return m, nil
}

func hdUpload(t *tensor.Tensor, dev device.Device, dt dtype.DType) (*tensor.Tensor, error) {
	var err error
	if t.DType() != dt {
		if t, err = ops.Cast(t, dt); err != nil {
			return nil, err
		}
	}
	return t.To(dev)
}

// VisionTower loads (once) and returns the reference images' encoder.
func (m *HiDreamO1) VisionTower() (*Qwen35Vision, error) {
	if m.Vision == nil {
		v, err := LoadQwen35VisionFromHF(m.repo, m.dev)
		if err != nil {
			return nil, fmt.Errorf("hidream-o1 vision tower: %w", err)
		}
		m.Vision = v
	}
	return m.Vision, nil
}

// HiDreamPrefix runs the prompt tokens ids (everything before the timestep
// token) causally into a new cache: image placeholder tokens take the rows
// of image, deepstack feature i is added at them after layer i, RoPE is
// interleaved MRoPE on pos. image and deep are nil for a text prompt.
func (m *HiDreamO1) HiDreamPrefix(ids []int64, image *tensor.Tensor, deep []*tensor.Tensor, pos [3][]int64) (*KVCache, error) {
	lm := m.LM
	T := len(ids)
	x, err := tensor.New(ids, []int{1, T}, m.dev)
	if err != nil {
		return nil, err
	}
	h, err := lm.TokenEmb.Forward(x)
	if err != nil {
		return nil, err
	}
	if h.DType() != m.act {
		if h, err = ops.Cast(h, m.act); err != nil {
			return nil, err
		}
	}
	var adds []*tensor.Tensor
	tok := lm.Cfg.ImageTokenID
	if image != nil {
		if h, err = scatterImage(h, ids, tok, image); err != nil {
			return nil, err
		}
	}
	if len(deep) > 0 {
		zero, err := tensor.Zeros(h.DType(), []int{1, T, h.Dim(2)}, m.dev)
		if err != nil {
			return nil, err
		}
		for i, d := range deep {
			a, err := scatterImage(zero, ids, tok, d)
			if err != nil {
				return nil, fmt.Errorf("deepstack %d: %w", i, err)
			}
			adds = append(adds, a)
		}
	}
	cache := NewKVCache(lm.NumLayers())
	// Block length 1: each token sees itself and the tokens before it.
	if _, err := lm.hidreamRun(h, pos, adds, cache, 1, true); err != nil {
		return nil, err
	}
	return cache, nil
}

// HiDreamPredict runs one denoising forward: the timestep token (t in [0,
// 1], 0 the pure noise) and patches (1, N, 3·32·32), the noisy target's
// nTarget patches followed by any reference patches, against the prompt's
// cache, every token seeing every other; pos holds the positions of the
// timestep token and the N patches. Returns the target patches' predicted
// clean pixels (1, nTarget, 3072) in the activation dtype.
func (m *HiDreamO1) HiDreamPredict(cache *KVCache, t float32, patches *tensor.Tensor, nTarget int, pos [3][]int64) (*tensor.Tensor, error) {
	if patches.Rank() != 3 || patches.Dim(2) != 3*m.Patch*m.Patch {
		return nil, fmt.Errorf("HiDreamPredict: patches must be (1, N, %d), got %v", 3*m.Patch*m.Patch, patches.Shape())
	}
	N := patches.Dim(1)
	if len(pos[0]) != N+1 {
		return nil, fmt.Errorf("HiDreamPredict: %d positions for %d tokens", len(pos[0]), N+1)
	}
	te, err := timestepEmbedding([]float32{t * 1000}, m.dev)
	if err != nil {
		return nil, err
	}
	if te, err = hdUpload(te, m.dev, m.act); err != nil {
		return nil, err
	}
	if te, err = mlpSiLU(m.T1, m.T2, te); err != nil {
		return nil, err
	}
	if te, err = te.Reshape(1, 1, te.Dim(1)); err != nil {
		return nil, err
	}
	x := patches
	if x.DType() != m.act {
		if x, err = ops.Cast(x, m.act); err != nil {
			return nil, err
		}
	}
	if x, err = m.X1.Forward(x); err != nil {
		return nil, err
	}
	if x, err = m.X2.Forward(x); err != nil {
		return nil, err
	}
	h, err := ops.Concat([]*tensor.Tensor{te, x}, 1)
	if err != nil {
		return nil, err
	}
	// One block over the whole sequence: no key is hidden from any query.
	if h, err = m.LM.hidreamRun(h, pos, nil, cache, 1<<30, false); err != nil {
		return nil, err
	}
	if h, err = h.Narrow(1, 1, nTarget); err != nil {
		return nil, err
	}
	if h, err = h.Contiguous(); err != nil {
		return nil, err
	}
	return m.Final.Forward(h)
}

// hidreamRun runs h (1, T, D) through every decoder layer with MRoPE on
// pos and deepstack additions adds, against cache under the
// block-diffusion mask of block length block (1: causal; larger than the
// sequence: none), storing the new keys when store, and returns the
// final-normed hidden states.
func (m *Llama) hidreamRun(h *tensor.Tensor, pos [3][]int64, adds []*tensor.Tensor, cache *KVCache, block int, store bool) (*tensor.Tensor, error) {
	B, T := h.Dim(0), h.Dim(1)
	if len(pos[0]) != T || len(pos[1]) != T || len(pos[2]) != T {
		return nil, fmt.Errorf("hidream-o1: %d positions for %d tokens", len(pos[0]), T)
	}
	dev := h.Device()
	c, s, err := m.qwen3VLMRoPETables(pos, dev)
	if err != nil {
		return nil, err
	}
	if act := h.DType(); act != dtype.F32 {
		if c, err = ops.Cast(c, act); err != nil {
			return nil, err
		}
		if s, err = ops.Cast(s, act); err != nil {
			return nil, err
		}
	}
	m.mrope, m.deepstack = &[2]*tensor.Tensor{c, s}, adds
	m.diffBlock, m.diffStore = block, store
	defer func() { m.mrope, m.deepstack, m.diffBlock, m.diffStore = nil, nil, 0, false }()
	prior := cache.Len
	for i, blk := range m.Blocks {
		if h, err = m.runBlock(blk, h, B, T, prior, dev, cache, i); err != nil {
			return nil, err
		}
		if i < len(adds) {
			if h, err = ops.Add(h, adds[i]); err != nil {
				return nil, err
			}
		}
	}
	if h, err = m.FinalNorm.Forward(h); err != nil {
		return nil, err
	}
	if store {
		if err := cache.advance(T); err != nil {
			return nil, err
		}
	}
	return h, nil
}
