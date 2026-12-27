package models

import (
	"encoding/json"
	"fmt"
	"image"
	"math"
	"os"
	"sort"
	"strings"

	"github.com/sushvibez/light/autograd"
	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/hub"
	"github.com/sushvibez/light/nn"
	"github.com/sushvibez/light/ops"
	"github.com/sushvibez/light/safetensors"
	"github.com/sushvibez/light/tensor"
)

// MuseGlimmerVisionConfig is the vision_config of Muse Glimmer 1.5
// (transformers' MuseGlimmerVisionModel).
type MuseGlimmerVisionConfig struct {
	HiddenSize       int      `json:"hidden_size"`
	IntermediateSize int      `json:"intermediate_size"`
	NumHeads         int      `json:"num_attention_heads"`
	NumLayers        int      `json:"num_hidden_layers"`
	PatchSize        int      `json:"patch_size"`
	PatchTemporal    int      `json:"patch_temporal"`
	MergeSize        int      `json:"merge_size"`
	PosEmbHeight     int      `json:"pos_emb_height"`
	PosEmbWidth      int      `json:"pos_emb_width"`
	LayerNormEps     float64  `json:"layer_norm_eps"`
	HiddenAct        string   `json:"hidden_act"`
	LayerTypes       []string `json:"layer_types"`
	RopeParameters   struct {
		Theta float64 `json:"rope_theta"`
	} `json:"rope_parameters"`
}

// MuseGlimmerVisionTop is the part of the top config the image path reads.
type MuseGlimmerVisionTop struct {
	Vision              MuseGlimmerVisionConfig `json:"vision_config"`
	OutHiddenSize       int                     `json:"out_hidden_size"`
	ProjectorHiddenSize int                     `json:"projector_hidden_size"`
	ProjectorHiddenAct  string                  `json:"projector_hidden_act"`
	ImageTokenID        int64                   `json:"image_token_id"`
}

// MuseGlimmerVision is the image path of Muse Glimmer 1.5: the ViT (window
// and full attention, axial 2D RoPE, a learned position table resampled to
// each image's grid), a 2×2 pixel shuffle, the two-layer adapter, the
// projection into the text model and its weight-less RMS norm. Weights F32.
type MuseGlimmerVision struct {
	Cfg        MuseGlimmerVisionConfig
	Top        MuseGlimmerVisionTop
	TextHidden int
	TextEps    float64
	// Video is the processor's video settings (processor_config.json).
	Video MuseGlimmerVideoConfig

	PatchEmbed    *nn.Linear
	PosTable      *tensor.Tensor // (PosEmbHeight·PosEmbWidth, D), on the CPU
	LnPre, LnPost *nn.LayerNorm
	Blocks        []*museVisionBlock
	// Trace, when set, receives the tower's state at named points
	// (embed, ln_pre, layer.<i> in window order, ln_post) for debugging.
	Trace          func(name string, t *tensor.Tensor)
	AdapterFC1     *nn.Linear
	AdapterFC2     *nn.Linear
	Projection     *nn.Linear
	posTableValues []float32
}

type museVisionBlock struct {
	Norm1, Norm2  *nn.LayerNorm
	Q, K, V, Proj *nn.Linear
	FC1, FC2      *nn.Linear
	full          bool
}

// PatchDim is the length of one patch row: temporal × 3 × patch².
func (c MuseGlimmerVisionConfig) PatchDim() int {
	return c.PatchTemporal * 3 * c.PatchSize * c.PatchSize
}

// newMuseGlimmerVision builds the image path from weights named as in the
// checkpoint (prefix "model.").
func newMuseGlimmerVision(top MuseGlimmerVisionTop, textHidden int, textEps float64, hf map[string]*tensor.Tensor, prefix string, dev device.Device) (*MuseGlimmerVision, error) {
	c := top.Vision
	if c.HiddenAct != "gelu" || top.ProjectorHiddenAct != "gelu" {
		return nil, fmt.Errorf("muse glimmer vision: activations %q / %q (want gelu)", c.HiddenAct, top.ProjectorHiddenAct)
	}
	if len(c.LayerTypes) != c.NumLayers || c.HiddenSize%c.NumHeads != 0 || c.MergeSize < 1 {
		return nil, fmt.Errorf("muse glimmer vision: incomplete config %+v", c)
	}
	if c.RopeParameters.Theta == 0 {
		c.RopeParameters.Theta = 10000
	}
	if c.LayerNormEps == 0 {
		c.LayerNormEps = 1e-5
	}
	top.Vision = c
	m := &MuseGlimmerVision{Cfg: c, Top: top, TextHidden: textHidden, TextEps: textEps,
		Video: MuseGlimmerVideoConfig{}.withDefaults()}
	var err error
	lin := func(name string, bias bool) *nn.Linear {
		if err != nil {
			return nil
		}
		w, ok := hf[prefix+name+".weight"]
		if !ok {
			err = fmt.Errorf("muse glimmer vision: no %s%s.weight", prefix, name)
			return nil
		}
		var l *nn.Linear
		if l, err = nn.NewLinearUninit(w.Dim(1), w.Dim(0), bias, dtype.F32, dev); err != nil {
			return nil
		}
		if err = copyExactCast(l.W, hf, prefix+name+".weight"); err == nil && bias {
			err = copyExactCast(l.B, hf, prefix+name+".bias")
		}
		return l
	}
	ln := func(name string, eps float64) *nn.LayerNorm {
		if err != nil {
			return nil
		}
		var l *nn.LayerNorm
		if l, err = nn.NewLayerNorm(c.HiddenSize, eps, dev); err != nil {
			return nil
		}
		if err = copyExactCast(l.Gamma, hf, prefix+name+".weight"); err == nil {
			err = copyExactCast(l.Beta, hf, prefix+name+".bias")
		}
		return l
	}
	vt := "vision_tower."
	m.PatchEmbed = lin(vt+"patch_embedder.patch_embedding", false)
	m.LnPre, m.LnPost = ln(vt+"ln_pre", c.LayerNormEps), ln(vt+"ln_post", c.LayerNormEps)
	for i := range c.NumLayers {
		p := fmt.Sprintf("%slayers.%d.", vt, i)
		m.Blocks = append(m.Blocks, &museVisionBlock{
			// The encoder layer's norms are fixed at eps 1e-5.
			Norm1: ln(p+"norm1", 1e-5), Norm2: ln(p+"norm2", 1e-5),
			Q: lin(p+"attn.q_proj", true), K: lin(p+"attn.k_proj", true), V: lin(p+"attn.v_proj", true),
			Proj: lin(p+"attn.proj", true), FC1: lin(p+"mlp.fc1", true), FC2: lin(p+"mlp.fc2", true),
			full: c.LayerTypes[i] == "full_attention",
		})
	}
	m.AdapterFC1, m.AdapterFC2 = lin("vision_adapter.fc1", false), lin("vision_adapter.fc2", false)
	m.Projection = lin("vision_projection", false)
	if err != nil {
		return nil, err
	}
	pt, ok := hf[prefix+vt+"patch_embedder.position_embedding_table.weight"]
	if !ok {
		return nil, fmt.Errorf("muse glimmer vision: no position_embedding_table")
	}
	if pt, err = pt.To(device.CPU()); err != nil {
		return nil, err
	}
	if pt.DType() != dtype.F32 {
		if pt, err = ops.Cast(pt, dtype.F32); err != nil {
			return nil, err
		}
	}
	if pt.Dim(0) != c.PosEmbHeight*c.PosEmbWidth || pt.Dim(1) != c.HiddenSize {
		return nil, fmt.Errorf("muse glimmer vision: position table %v", pt.Shape().Dims())
	}
	m.PosTable = pt
	m.posTableValues = tensor.MustSlice[float32](pt)
	if m.PatchEmbed.W.Dim(1) != c.PatchDim() {
		return nil, fmt.Errorf("muse glimmer vision: patch embedding takes %d, config says %d", m.PatchEmbed.W.Dim(1), c.PatchDim())
	}
	return m, nil
}

// museAxisTaps is _interpolation_axis_taps_weights for bilinear,
// align_corners=False, zero padding: the two source taps of target index i
// on an axis of size n resampled from side, and their weights.
func museAxisTaps(i, n, side int) (taps [2]int, w [2]float32) {
	src := (float32(i)+0.5)*float32(side)/float32(n) - 0.5
	fl := float32(math.Floor(float64(src)))
	for k := range 2 {
		raw := int(fl) + k
		d := src - fl - float32(k)
		if d < 0 {
			d = -d
		}
		wt := 1 - d
		if wt < 0 {
			wt = 0
		}
		if raw < 0 || raw > side-1 {
			wt = 0
		}
		taps[k], w[k] = min(max(raw, 0), side-1), wt
	}
	return taps, w
}

// positions is the resampled position table for every patch, (N, D). As
// transformers 5.27 does (grid_thw[:, [0, 2, 1]]), the table is sampled
// for a width × height grid scanned in the image's raster order: raster
// index k takes table row k / h of w and column k % h of h.
func (m *MuseGlimmerVision) positions(grid [][3]int, dev device.Device) (*tensor.Tensor, error) {
	D, side := m.Cfg.HiddenSize, m.Cfg.PosEmbHeight
	var out []float32
	for _, g := range grid {
		gh, gw := g[1], g[2]
		frame := make([]float32, gh*gw*D)
		for k := range gh * gw {
			ht, hw := museAxisTaps(k/gh, gw, side)
			wt, ww := museAxisTaps(k%gh, gh, side)
			dst := frame[k*D : (k+1)*D]
			for a := range 2 {
				for b := range 2 {
					wgt := hw[a] * ww[b]
					src := m.posTableValues[(ht[a]*side+wt[b])*D:]
					for j := range D {
						dst[j] += src[j] * wgt
					}
				}
			}
		}
		for range g[0] {
			out = append(out, frame...)
		}
	}
	return tensor.New(out, []int{len(out) / D, D}, dev)
}

// Forward runs the image path on patches (N, PatchDim) for images with grids
// (t, h, w) in patches, returning (N / merge², text hidden) features in the
// processor's order, ready to replace the <|patch|> tokens.
func (m *MuseGlimmerVision) Forward(pixels *tensor.Tensor, grid [][3]int) (*tensor.Tensor, error) {
	dev := pixels.Device()
	c := m.Cfg
	H, D := c.NumHeads, c.HiddenSize
	Dh := D / H
	var rows, cols, frames []int
	for _, g := range grid {
		if g[1]%c.MergeSize != 0 || g[2]%c.MergeSize != 0 {
			return nil, fmt.Errorf("muse glimmer vision: grid %v is not a multiple of the merge size", g)
		}
		for range g[0] {
			for r := range g[1] {
				for cl := range g[2] {
					rows, cols = append(rows, r), append(cols, cl)
				}
			}
			frames = append(frames, g[1]*g[2])
		}
	}
	N := len(rows)
	if N != pixels.Dim(0) {
		return nil, fmt.Errorf("muse glimmer vision: grids cover %d patches, pixels have %d", N, pixels.Dim(0))
	}
	h, err := m.PatchEmbed.Forward(pixels)
	if err != nil {
		return nil, err
	}
	pos, err := m.positions(grid, dev)
	if err != nil {
		return nil, err
	}
	if h, err = ops.Add(h, pos); err != nil {
		return nil, err
	}
	m.trace("embed", h)
	if h, err = m.LnPre.Forward(h); err != nil {
		return nil, err
	}
	m.trace("ln_pre", h)
	order, windows := qwen25Windows(grid, 1, c.PosEmbHeight)
	if h, err = permuteRows(h, order, 1); err != nil {
		return nil, err
	}
	// RoPE on (w + 1, h + 1): the reference flips its (h, w) ids and adds 1.
	wr, wc := make([]int, N), make([]int, N)
	for i, o := range order {
		wr[i], wc[i] = cols[o]+1, rows[o]+1
	}
	cos, sin, err := (&Qwen35Vision{Cfg: Qwen35VisionConfig{HiddenSize: D, NumHeads: H}}).visionRoPE(wr, wc, dev)
	if err != nil {
		return nil, err
	}
	if c.RopeParameters.Theta != 10000 {
		return nil, fmt.Errorf("muse glimmer vision: rope_theta %g not supported", c.RopeParameters.Theta)
	}
	split := func(l *nn.Linear, n *tensor.Tensor) (*tensor.Tensor, error) {
		t, err := l.Forward(n)
		if err != nil {
			return nil, err
		}
		return t.Reshape(N, H, Dh)
	}
	for i, b := range m.Blocks {
		segs := windows
		if b.full {
			segs = frames
		}
		n, err := b.Norm1.Forward(h)
		if err != nil {
			return nil, err
		}
		q, err := split(b.Q, n)
		if err != nil {
			return nil, err
		}
		k, err := split(b.K, n)
		if err != nil {
			return nil, err
		}
		v, err := split(b.V, n)
		if err != nil {
			return nil, err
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
				if s, err = autograd.Permute(s, 1, 0, 2); err != nil {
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
				return nil, fmt.Errorf("muse glimmer vision block %d: %w", i, err)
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
		f, err := b.FC1.Forward(n)
		if err != nil {
			return nil, err
		}
		if f, err = ops.GeluErf(f); err != nil {
			return nil, err
		}
		if f, err = b.FC2.Forward(f); err != nil {
			return nil, err
		}
		if h, err = ops.Add(h, f); err != nil {
			return nil, err
		}
		m.trace(fmt.Sprintf("layer.%d", i), h)
	}
	back := make([]int, len(order))
	for i, o := range order {
		back[o] = i
	}
	if h, err = permuteRows(h, back, 1); err != nil {
		return nil, err
	}
	if h, err = m.LnPost.Forward(h); err != nil {
		return nil, err
	}
	m.trace("ln_post", h)
	// Pixel shuffle: each merge×merge block's rows, channel-interleaved
	// (feature j·merge² + p is channel j of block row p).
	mg := c.MergeSize
	var shuffle []int
	base := 0
	for _, g := range grid {
		for f := range g[0] {
			for br := range g[1] / mg {
				for bc := range g[2] / mg {
					for ir := range mg {
						for ic := range mg {
							shuffle = append(shuffle, base+f*g[1]*g[2]+(br*mg+ir)*g[2]+bc*mg+ic)
						}
					}
				}
			}
		}
		base += g[0] * g[1] * g[2]
	}
	if h, err = permuteRows(h, shuffle, 1); err != nil {
		return nil, err
	}
	unit := mg * mg
	if h, err = h.Reshape(N/unit, unit, D); err != nil {
		return nil, err
	}
	if h, err = autograd.Permute(h, 0, 2, 1); err != nil {
		return nil, err
	}
	if h, err = h.Contiguous(); err != nil {
		return nil, err
	}
	if h, err = h.Reshape(N/unit, D*unit); err != nil {
		return nil, err
	}
	for _, l := range []*nn.Linear{m.AdapterFC1, m.AdapterFC2} {
		if h, err = l.Forward(h); err != nil {
			return nil, err
		}
		if h, err = ops.GeluErf(h); err != nil {
			return nil, err
		}
	}
	if h, err = m.Projection.Forward(h); err != nil {
		return nil, err
	}
	return museRMSNoScale(h, m.TextEps)
}

// museRMSNoScale is MuseGlimmerRMSNorm(with_scale=False): x / sqrt(mean(x²) + eps).
func museRMSNoScale(x *tensor.Tensor, eps float64) (*tensor.Tensor, error) {
	ones, err := tensor.Ones(x.DType(), []int{x.Dim(x.Rank() - 1)}, x.Device())
	if err != nil {
		return nil, err
	}
	n := &nn.RMSNorm{Weight: ones, Eps: eps}
	return n.Forward(x)
}

// LoadMuseGlimmerVisionFromHF loads the image path of a Muse Glimmer 1.5
// checkpoint (model.vision_tower.*, model.vision_adapter.*,
// model.vision_projection.*) at F32 on dev, reading only the shards that
// hold them.
func LoadMuseGlimmerVisionFromHF(repo string, dev device.Device) (*MuseGlimmerVision, error) {
	cp, err := hub.Download(repo, "main", "config.json")
	if err != nil {
		return nil, err
	}
	raw, err := os.ReadFile(cp)
	if err != nil {
		return nil, err
	}
	var c struct {
		MuseGlimmerVisionTop
		Text struct {
			HiddenSize int     `json:"hidden_size"`
			RMSNormEps float64 `json:"rms_norm_eps"`
		} `json:"text_config"`
	}
	if err := json.Unmarshal(raw, &c); err != nil {
		return nil, fmt.Errorf("%s config.json: %w", repo, err)
	}
	if c.Vision.HiddenSize == 0 {
		return nil, fmt.Errorf("%s: no vision_config", repo)
	}
	vision := func(name string) bool {
		return strings.HasPrefix(name, "model.vision_tower.") || strings.HasPrefix(name, "model.vision_adapter.") ||
			strings.HasPrefix(name, "model.vision_projection.")
	}
	var paths []string
	if ip, err := hub.Download(repo, "main", "model.safetensors.index.json"); err == nil {
		ib, err := os.ReadFile(ip)
		if err != nil {
			return nil, err
		}
		var ix struct {
			WeightMap map[string]string `json:"weight_map"`
		}
		if err := json.Unmarshal(ib, &ix); err != nil {
			return nil, fmt.Errorf("%s index: %w", repo, err)
		}
		seen := map[string]bool{}
		var files []string
		for name, f := range ix.WeightMap {
			if vision(name) && !seen[f] {
				seen[f] = true
				files = append(files, f)
			}
		}
		sort.Strings(files)
		for _, f := range files {
			p, err := hub.Download(repo, "main", f)
			if err != nil {
				return nil, err
			}
			paths = append(paths, p)
		}
	} else if paths, err = hub.DownloadModelSafetensors(repo, "main"); err != nil {
		return nil, err
	}
	hf, _, err := safetensors.LoadFiles(paths, device.CPU())
	if err != nil {
		return nil, err
	}
	if c.Text.RMSNormEps == 0 {
		c.Text.RMSNormEps = 1e-6
	}
	m, err := newMuseGlimmerVision(c.MuseGlimmerVisionTop, c.Text.HiddenSize, c.Text.RMSNormEps, hf, "model.", dev)
	if err != nil {
		return nil, err
	}
	m.Video = loadMuseGlimmerVideoConfig(repo)
	return m, nil
}

// MuseGlimmerImageSize is the image processor's smart_resize: the patch
// grid (in units of patch × merge pixels) closest to the image's aspect
// ratio within maxTokens such units, in pixels.
func MuseGlimmerImageSize(h, w, unit, maxTokens int) (rh, rw int) {
	ih, iw := float64(h)/float64(unit), float64(w)/float64(unit)
	ratio := 1.0
	if ih > 0 {
		ratio = iw / ih
	}
	if ih*iw > float64(maxTokens) {
		ih = math.Sqrt(float64(maxTokens) / ratio)
		iw = ih * ratio
	}
	type cand struct{ h, w int }
	var cs []cand
	seen := map[cand]bool{}
	for _, a := range []int{int(math.Floor(ih)), int(math.Ceil(ih))} {
		for _, b := range []int{int(math.Floor(iw)), int(math.Ceil(iw))} {
			c := cand{a, b}
			if !seen[c] && a >= 1 && b >= 1 && a*b <= maxTokens {
				seen[c] = true
				cs = append(cs, c)
			}
		}
	}
	if len(cs) == 0 {
		cs = []cand{{max(1, int(math.Round(ih))), max(1, int(math.Round(iw)))}}
	}
	// min() keeps the first of equal keys; Python's set order is not
	// defined, so ties (equal aspect errors) are rare and broken by order.
	best, bestErr := cs[0], math.Inf(1)
	for _, c := range cs {
		if e := math.Abs(float64(c.h)/float64(c.w) - float64(h)/float64(w)); e < bestErr {
			best, bestErr = c, e
		}
	}
	return best.h * unit, best.w * unit
}

// MuseGlimmerImagePatches is MuseGlimmerImageProcessor for one image: RGB,
// resized (Lanczos) to the smart_resize grid of at most maxTokens merged
// tokens, scaled to [-1, 1], cut into patch × patch patches in raster order,
// each repeated over the temporal patch. It returns the rows (N, PatchDim)
// and the grid (1, h, w) in patches.
func MuseGlimmerImagePatches(img image.Image, c MuseGlimmerVisionConfig, maxTokens int) ([]float32, [3]int, error) {
	if maxTokens <= 0 {
		maxTokens = 4096
	}
	rgb, w, h := rgbBytes(img)
	P, T := c.PatchSize, c.PatchTemporal
	rh, rw := MuseGlimmerImageSize(h, w, P*c.MergeSize, maxTokens)
	if rh != h || rw != w {
		rgb = ResizeRGBLanczos(rgb, w, h, rw, rh)
	}
	gh, gw := rh/P, rw/P
	dim := c.PatchDim()
	out := make([]float32, gh*gw*dim)
	for py := range gh {
		for px := range gw {
			o := out[(py*gw+px)*dim:]
			for t := range T {
				for ch := range 3 {
					for y := range P {
						for x := range P {
							v := rgb[((py*P+y)*rw+px*P+x)*3+ch]
							o[((t*3+ch)*P+y)*P+x] = (float32(v) - 127.5) / 127.5
						}
					}
				}
			}
		}
	}
	return out, [3]int{1, gh, gw}, nil
}

func (m *MuseGlimmerVision) trace(name string, t *tensor.Tensor) {
	if m.Trace != nil {
		m.Trace(name, t)
	}
}
