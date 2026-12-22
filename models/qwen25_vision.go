package models

import (
	"encoding/json"
	"fmt"
	"os"
	"slices"

	"github.com/sushvibez/light/autograd"
	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/hub"
	"github.com/sushvibez/light/nn"
	"github.com/sushvibez/light/ops"
	"github.com/sushvibez/light/tensor"
)

// Qwen25VisionConfig is the vision_config of a Qwen2.5-VL checkpoint.
type Qwen25VisionConfig struct {
	Depth             int    `json:"depth"`
	HiddenSize        int    `json:"hidden_size"`
	IntermediateSize  int    `json:"intermediate_size"`
	NumHeads          int    `json:"num_heads"`
	OutHiddenSize     int    `json:"out_hidden_size"`
	PatchSize         int    `json:"patch_size"`
	TemporalPatchSize int    `json:"temporal_patch_size"`
	SpatialMergeSize  int    `json:"spatial_merge_size"`
	InChannels        int    `json:"in_channels"`
	WindowSize        int    `json:"window_size"`
	FullAttBlocks     []int  `json:"fullatt_block_indexes"`
	HiddenAct         string `json:"hidden_act"`
}

// Qwen25Vision is the Qwen2.5-VL vision tower: a linear patch embedding
// over temporal × spatial patches, RMSNorm blocks with 2D axial RoPE
// attention and a SwiGLU MLP, and a merger (RMSNorm, 2 × 2 patches → one
// row, MLP with exact GELU). Most blocks attend inside windows of
// window_size pixels (Cfg.WindowSize / patch / merge merged tokens a
// side); the blocks in fullatt_block_indexes attend over the whole image.
// Inside the tower the tokens are in window order; the merged output is in
// the processor's order.
type Qwen25Vision struct {
	Cfg        Qwen25VisionConfig
	PatchEmbed *nn.Linear // (C·T·P·P → hidden), no bias
	Blocks     []*qwen25VisionBlock
	MergeNorm  *nn.RMSNorm
	MergeFC1   *nn.Linear
	MergeFC2   *nn.Linear
}

type qwen25VisionBlock struct {
	Norm1, Norm2   *nn.RMSNorm
	QKV, Proj      *nn.Linear
	Gate, Up, Down *nn.Linear
}

func (c Qwen25VisionConfig) patchDim() int {
	return c.InChannels * c.TemporalPatchSize * c.PatchSize * c.PatchSize
}

func newQwen25Vision(cfg Qwen25VisionConfig, dev device.Device) (*Qwen25Vision, error) {
	if cfg.InChannels == 0 {
		cfg.InChannels = 3
	}
	if cfg.HiddenAct != "silu" {
		return nil, fmt.Errorf("qwen2.5-vl vision: hidden_act %q not supported (silu)", cfg.HiddenAct)
	}
	if cfg.SpatialMergeSize == 0 || cfg.PatchSize == 0 || cfg.WindowSize < cfg.PatchSize*cfg.SpatialMergeSize {
		return nil, fmt.Errorf("qwen2.5-vl vision: incomplete config %+v", cfg)
	}
	D := cfg.HiddenSize
	var err error
	lin := func(in, out int, bias bool) *nn.Linear {
		if err != nil {
			return nil
		}
		var l *nn.Linear
		l, err = nn.NewLinearUninit(in, out, bias, dtype.F32, dev)
		return l
	}
	rms := func(n int) *nn.RMSNorm {
		if err != nil {
			return nil
		}
		var l *nn.RMSNorm
		l, err = nn.NewRMSNormWithDType(n, 1e-6, dtype.F32, dev)
		return l
	}
	m := &Qwen25Vision{Cfg: cfg, PatchEmbed: lin(cfg.patchDim(), D, false)}
	for range cfg.Depth {
		I := cfg.IntermediateSize
		m.Blocks = append(m.Blocks, &qwen25VisionBlock{Norm1: rms(D), Norm2: rms(D), QKV: lin(D, 3*D, true), Proj: lin(D, D, true),
			Gate: lin(D, I, true), Up: lin(D, I, true), Down: lin(I, D, true)})
	}
	mergeIn := D * cfg.SpatialMergeSize * cfg.SpatialMergeSize
	m.MergeNorm, m.MergeFC1, m.MergeFC2 = rms(D), lin(mergeIn, mergeIn, true), lin(mergeIn, cfg.OutHiddenSize, true)
	return m, err
}

// qwen25Windows is get_vision_window_index: the order of the merged tokens
// (merge² patches each) with each window's together, and the windows'
// lengths in patches, over every image and frame.
func qwen25Windows(grid [][3]int, merge, window int) (order []int, lens []int) {
	base := 0
	for _, g := range grid {
		t, h, w := g[0], g[1]/merge, g[2]/merge
		nwh, nww := (h+window-1)/window, (w+window-1)/window
		if h%window == 0 { // the reference pads by a whole window: an empty one, dropped
			nwh = h / window
		}
		if w%window == 0 {
			nww = w / window
		}
		for f := range t {
			for wy := range nwh {
				for wx := range nww {
					n := 0
					for y := wy * window; y < min((wy+1)*window, h); y++ {
						for x := wx * window; x < min((wx+1)*window, w); x++ {
							order = append(order, base+f*h*w+y*w+x)
							n++
						}
					}
					if n > 0 {
						lens = append(lens, n*merge*merge)
					}
				}
			}
		}
		base += t * h * w
	}
	return order, lens
}

// permuteRows is x's rows in groups of g, reordered: group i of the result
// is group order[i] of x.
func permuteRows(x *tensor.Tensor, order []int, g int) (*tensor.Tensor, error) {
	idx := make([]int64, 0, len(order)*g)
	for _, o := range order {
		for j := range g {
			idx = append(idx, int64(o*g+j))
		}
	}
	it, err := tensor.New(idx, []int{len(idx)}, x.Device())
	if err != nil {
		return nil, err
	}
	return ops.IndexSelect(x, it)
}

// Forward runs the tower on preprocessed patches (N, C·T·P·P) for images
// with grids grid[i] = (t, h, w) in patches, returning the merged tokens
// (N / merge², out_hidden_size) in the processor's order.
func (m *Qwen25Vision) Forward(pixels *tensor.Tensor, grid [][3]int) (*tensor.Tensor, error) {
	dev := pixels.Device()
	H, D := m.Cfg.NumHeads, m.Cfg.HiddenSize
	Dh := D / H
	merge := m.Cfg.SpatialMergeSize
	unit := merge * merge
	var rows, cols []int
	var frames []int // patches per frame: the full-attention segments
	for _, g := range grid {
		r, c := visionRowCol(g[1], g[2], merge)
		for range g[0] {
			rows, cols = append(rows, r...), append(cols, c...)
			frames = append(frames, g[1]*g[2])
		}
	}
	N := len(rows)
	if N != pixels.Dim(0) {
		return nil, fmt.Errorf("qwen2.5-vl vision: grids cover %d patches, pixels have %d", N, pixels.Dim(0))
	}
	order, windows := qwen25Windows(grid, merge, m.Cfg.WindowSize/merge/m.Cfg.PatchSize)
	h, err := m.PatchEmbed.Forward(pixels)
	if err != nil {
		return nil, err
	}
	if h, err = permuteRows(h, order, unit); err != nil {
		return nil, err
	}
	wr, wc := make([]int, 0, N), make([]int, 0, N)
	for _, o := range order {
		wr, wc = append(wr, rows[o*unit:(o+1)*unit]...), append(wc, cols[o*unit:(o+1)*unit]...)
	}
	cos, sin, err := (&Qwen35Vision{Cfg: Qwen35VisionConfig{HiddenSize: D, NumHeads: H}}).visionRoPE(wr, wc, dev)
	if err != nil {
		return nil, err
	}
	for i, b := range m.Blocks {
		segs := windows
		if slices.Contains(m.Cfg.FullAttBlocks, i) {
			segs = frames
		}
		n, err := b.Norm1.Forward(h)
		if err != nil {
			return nil, err
		}
		qkv, err := b.QKV.Forward(n)
		if err != nil {
			return nil, err
		}
		if qkv, err = qkv.Reshape(N, 3, H, Dh); err != nil {
			return nil, err
		}
		var q, k, v *tensor.Tensor
		for j, dst := range []**tensor.Tensor{&q, &k, &v} {
			t, err := qkv.Narrow(1, j, 1)
			if err != nil {
				return nil, err
			}
			if t, err = t.Contiguous(); err != nil {
				return nil, err
			}
			if *dst, err = t.Reshape(N, H, Dh); err != nil {
				return nil, err
			}
		}
		if q, err = rotateHalfRoPE(q, cos, sin); err != nil {
			return nil, err
		}
		if k, err = rotateHalfRoPE(k, cos, sin); err != nil {
			return nil, err
		}
		var outs []*tensor.Tensor
		off := 0
		for _, L := range segs {
			sl := func(t *tensor.Tensor) (*tensor.Tensor, error) {
				s, err := t.Narrow(0, off, L)
				if err != nil {
					return nil, err
				}
				if s, err = autograd.Permute(s, 1, 0, 2); err != nil { // (H, L, Dh)
					return nil, err
				}
				return autograd.Reshape(s, 1, H, L, Dh)
			}
			qs, err := sl(q)
			if err != nil {
				return nil, err
			}
			ks, err := sl(k)
			if err != nil {
				return nil, err
			}
			vs, err := sl(v)
			if err != nil {
				return nil, err
			}
			o, err := nn.SDPA(qs, ks, vs, nil)
			if err != nil {
				return nil, fmt.Errorf("qwen2.5-vl vision block %d: %w", i, err)
			}
			if o, err = autograd.Permute(o, 0, 2, 1, 3); err != nil {
				return nil, err
			}
			if o, err = o.Contiguous(); err != nil {
				return nil, err
			}
			if o, err = o.Reshape(L, D); err != nil {
				return nil, err
			}
			outs = append(outs, o)
			off += L
		}
		a := outs[0]
		if len(outs) > 1 {
			if a, err = ops.Concat(outs, 0); err != nil {
				return nil, err
			}
		}
		if a, err = b.Proj.Forward(a); err != nil {
			return nil, err
		}
		if h, err = ops.Add(h, a); err != nil {
			return nil, err
		}
		if n, err = b.Norm2.Forward(h); err != nil {
			return nil, err
		}
		g, err := b.Gate.Forward(n)
		if err != nil {
			return nil, err
		}
		if g, err = ops.SiLU(g); err != nil {
			return nil, err
		}
		u, err := b.Up.Forward(n)
		if err != nil {
			return nil, err
		}
		if g, err = ops.Mul(g, u); err != nil {
			return nil, err
		}
		if g, err = b.Down.Forward(g); err != nil {
			return nil, err
		}
		if h, err = ops.Add(h, g); err != nil {
			return nil, err
		}
	}
	n, err := m.MergeNorm.Forward(h)
	if err != nil {
		return nil, err
	}
	if n, err = n.Reshape(N/unit, D*unit); err != nil {
		return nil, err
	}
	if n, err = m.MergeFC1.Forward(n); err != nil {
		return nil, err
	}
	if n, err = ops.GeluErf(n); err != nil {
		return nil, err
	}
	if n, err = m.MergeFC2.Forward(n); err != nil {
		return nil, err
	}
	back := make([]int, len(order)) // window order → the processor's
	for i, o := range order {
		back[o] = i
	}
	return permuteRows(n, back, 1)
}

// LoadQwen25VisionFromHF loads the vision tower of a Qwen2.5-VL checkpoint
// (visual.* or model.visual.*) at F32 on dev.
func LoadQwen25VisionFromHF(repo string, dev device.Device) (*Qwen25Vision, error) {
	path, err := hub.Download(repo, "main", "config.json")
	if err != nil {
		return nil, err
	}
	raw, err := os.ReadFile(path)
	if err != nil {
		return nil, err
	}
	var c struct {
		Vision *Qwen25VisionConfig `json:"vision_config"`
	}
	if err := json.Unmarshal(raw, &c); err != nil {
		return nil, err
	}
	if c.Vision == nil {
		return nil, fmt.Errorf("%s: no vision_config", repo)
	}
	m, err := newQwen25Vision(*c.Vision, dev)
	if err != nil {
		return nil, err
	}
	hf, err := loadSafetensorsAuto(repo)
	if err != nil {
		return nil, err
	}
	p := "visual."
	if _, ok := hf[p+"patch_embed.proj.weight"]; !ok {
		p = "model.visual."
	}
	pw, ok := hf[p+"patch_embed.proj.weight"]
	if !ok {
		return nil, fmt.Errorf("%s: no visual.patch_embed.proj.weight", repo)
	}
	if pw, err = pw.Reshape(pw.Dim(0), m.Cfg.patchDim()); err != nil { // Conv3d kernel = stride → linear
		return nil, err
	}
	hf[p+"patch_embed.proj.weight"] = pw
	var lerr error
	lin := func(l *nn.Linear, name string) {
		if lerr == nil {
			lerr = copyExactCast(l.W, hf, p+name+".weight")
		}
		if lerr == nil && l.B != nil {
			lerr = copyExactCast(l.B, hf, p+name+".bias")
		}
	}
	rms := func(l *nn.RMSNorm, name string) {
		if lerr == nil {
			lerr = copyExactCast(l.Weight, hf, p+name+".weight")
		}
	}
	lin(m.PatchEmbed, "patch_embed.proj")
	for i, b := range m.Blocks {
		bp := fmt.Sprintf("blocks.%d.", i)
		rms(b.Norm1, bp+"norm1")
		rms(b.Norm2, bp+"norm2")
		lin(b.QKV, bp+"attn.qkv")
		lin(b.Proj, bp+"attn.proj")
		lin(b.Gate, bp+"mlp.gate_proj")
		lin(b.Up, bp+"mlp.up_proj")
		lin(b.Down, bp+"mlp.down_proj")
	}
	rms(m.MergeNorm, "merger.ln_q")
	lin(m.MergeFC1, "merger.mlp.0")
	lin(m.MergeFC2, "merger.mlp.2")
	if lerr != nil {
		return nil, fmt.Errorf("LoadQwen25VisionFromHF: %w", lerr)
	}
	return m, nil
}
