package models

import (
	"bufio"
	"encoding/binary"
	"fmt"
	"math"
	"os"
	"sort"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/nn"
	"github.com/sushvibez/light/ops"
	"github.com/sushvibez/light/tensor"
)

// The LiTo tokenizer's Gaussian decoder (point_decoder.GaussianDecoderXv as
// FLiTo configures it): each occupied voxel centre, Fourier-encoded, becomes
// a query; a perceiver cross-attends to the latent tokens (globally) and
// self-attends within 0.25-wide voxel windows (shifted by half a window on
// every second layer); two output MLPs give 64 Gaussians per voxel.

// FLiToGSConfig holds GaussianDecoderXv's output settings.
type FLiToGSConfig struct {
	Expansion      int     // Gaussians per voxel (64)
	SHDegree       int     // 3
	RegionScaling  float32 // 0.05: the offset range around the voxel centre
	ScalingScalar  float32 // 0.01
	MinScaling     float32 // 0.001
	OpacityScale   float32 // 1
	OpacityBias    float32 // 0.1
	CellWidth      float32 // 0.25: the self-attention windows
	SelfAttnPerBlk int
	Heads          int
}

// FLiToGSDefault is lito.yaml's gs_decoder_config.
var FLiToGSDefault = FLiToGSConfig{Expansion: 64, SHDegree: 3, RegionScaling: 0.05, ScalingScalar: 0.01, MinScaling: 0.001,
	OpacityScale: 1, OpacityBias: 0.1, CellWidth: 0.25, SelfAttnPerBlk: 2, Heads: 8}

// flitoOutMLP is get_output_mlp with one layer: LayerNorm, the fused
// SwiGLU (no residual), FinalLayer.
type flitoOutMLP struct {
	LN        flitoLN
	MLP       flitoMLP
	FinalNorm flitoLN
	FinalLin  *nn.Linear
}

func (l *flitoLoader) outMLP(name string) flitoOutMLP {
	return flitoOutMLP{LN: l.ln(name + ".0"), MLP: l.mlp(name+".1", false, true), FinalNorm: l.ln(name + ".2.norm_final"),
		FinalLin: l.lin(name+".2.linear", true)}
}

func (m flitoOutMLP) forward(x *tensor.Tensor) (*tensor.Tensor, error) {
	h, err := m.LN.forward(x, 1e-6)
	if err == nil {
		h, err = m.MLP.forward(h)
	}
	if err == nil {
		h, err = m.FinalNorm.forward(h, 1e-6)
	}
	if err != nil {
		return nil, err
	}
	return m.FinalLin.Forward(h)
}

// FLiToGSDecoder is GaussianDecoderXv.
type FLiToGSDecoder struct {
	Cfg      FLiToGSConfig
	Freqs    []float32
	PointLin *nn.Linear
	PointMLP flitoOutMLP
	KVLin    []*nn.Linear // each block's kv_linear (no bias)
	Blocks   []flitoPerceiverBlock
	ShapeMLP flitoOutMLP
	ColorMLP flitoOutMLP
}

func loadFLiToGSDecoder(cfg FLiToGSConfig, get func(string) (*tensor.Tensor, error), prefix string, nBlocks int, dev device.Device) (*FLiToGSDecoder, error) {
	l := &flitoLoader{get: func(n string) (*tensor.Tensor, error) { return get(prefix + n) }, dev: dev}
	m := &FLiToGSDecoder{Cfg: cfg, PointLin: l.lin("point_linear", true), PointMLP: l.outMLP("point_mlp"),
		ShapeMLP: l.outMLP("gs_output_shape_mlp"), ColorMLP: l.outMLP("gs_output_color_mlp")}
	fb := l.raw("xyz_encoding.freq_bands")
	for i := range nBlocks {
		p := fmt.Sprintf("perceiver.blocks.%d", i)
		m.KVLin = append(m.KVLin, l.lin(p+".kv_linear", false))
		m.Blocks = append(m.Blocks, l.perceiverBlock(p, cfg.SelfAttnPerBlk, cfg.Heads, cfg.Heads, true, false, true))
	}
	if l.err != nil {
		return nil, l.err
	}
	fb, err := fb.To(device.CPU())
	if err != nil {
		return nil, err
	}
	m.Freqs = append([]float32(nil), tensor.MustSlice[float32](fb)...)
	return m, nil
}

// FLiToGaussians are the decoder's outputs, flat per Gaussian (voxel-major,
// Expansion per voxel): XYZ (3), Scaling (3), Rotation (4, the release's
// x, y, z, w order, unit norm), Opacity (1), SH ((deg+1)², 3 per row: the
// coefficient-major layout of rgb_sh).
type FLiToGaussians struct {
	XYZ, Scaling, Rotation, Opacity, SH []float32
	SHDegree                            int
}

// voxelGroups returns the points' order sorted by window (the release's
// torch.unique over (b, k, j, i), so i moves fastest) and each window's
// [start, end) in that order.
func voxelGroups(pts [][3]float32, cell, shift float32) ([]int, [][2]int) {
	type key [3]int64
	keys := make([]key, len(pts))
	for n, p := range pts {
		for d := range 3 {
			keys[n][2-d] = int64(math.Floor(float64((p[d] + shift) / cell)))
		}
	}
	order := make([]int, len(pts))
	for i := range order {
		order[i] = i
	}
	less := func(a, b key) bool {
		for d := range 3 {
			if a[d] != b[d] {
				return a[d] < b[d]
			}
		}
		return false
	}
	sort.SliceStable(order, func(i, j int) bool { return less(keys[order[i]], keys[order[j]]) })
	var groups [][2]int
	for i := 0; i < len(order); {
		j := i + 1
		for j < len(order) && keys[order[j]] == keys[order[i]] {
			j++
		}
		groups = append(groups, [2]int{i, j})
		i = j
	}
	return order, groups
}

// voxelAttention is the windowed self-attention of one SA layer for x (1, N,
// D) over points grouped by groups (an order and its windows).
func voxelAttention(a flitoSA, x *tensor.Tensor, order []int, groups [][2]int) (*tensor.Tensor, error) {
	p, err := a.qkv(x)
	if err != nil {
		return nil, err
	}
	N, H, Dh := x.Dim(1), p[0].Dim(2), p[0].Dim(3)
	fwd := make([]int64, N)
	back := make([]int64, N)
	for i, o := range order {
		fwd[i] = int64(o)
		back[o] = int64(i)
	}
	dev := x.Device()
	fi, err := tensor.New(fwd, []int{N}, dev)
	if err != nil {
		return nil, err
	}
	bi, err := tensor.New(back, []int{N}, dev)
	if err != nil {
		return nil, err
	}
	for i := range p {
		if p[i], err = p[i].Reshape(N, H, Dh); err == nil {
			p[i], err = ops.IndexSelect(p[i], fi)
		}
		if err != nil {
			return nil, err
		}
	}
	outs := make([]*tensor.Tensor, 0, len(groups))
	for _, g := range groups {
		var s [3]*tensor.Tensor
		for i := range s {
			if s[i], err = narrowContig(p[i], 0, g[0], g[1]-g[0]); err == nil {
				s[i], err = s[i].Reshape(1, g[1]-g[0], H, Dh)
			}
			if err != nil {
				return nil, err
			}
		}
		o, err := attendRotated(s[0], s[1], s[2], a.QKV.Mixed16)
		if err == nil {
			o, err = o.Reshape(g[1]-g[0], H*Dh)
		}
		if err != nil {
			return nil, err
		}
		outs = append(outs, o)
	}
	o, err := ops.Concat(outs, 0)
	if err == nil {
		o, err = ops.IndexSelect(o, bi)
	}
	if err == nil {
		o, err = o.Reshape(1, N, H*Dh)
	}
	if err != nil {
		return nil, err
	}
	return a.Out.Forward(o)
}

// Decode returns the Gaussians for FLiTo's unnormalised latent tokens (1, L,
// 32) at the occupied voxel centres pts.
func (m *FLiToGSDecoder) Decode(tokens *tensor.Tensor, pts [][3]float32) (*FLiToGaussians, error) {
	cfg := m.Cfg
	N, nf := len(pts), len(m.Freqs)
	if N == 0 {
		return nil, fmt.Errorf("flito: no occupied voxels")
	}
	dim := 3 + 6*nf
	enc := make([]float32, N*dim)
	for n, p := range pts {
		row := enc[n*dim:][:dim]
		for d := range 3 {
			row[d] = p[d]
			for f, fr := range m.Freqs {
				a := float64(p[d] * fr)
				row[3+d*nf+f] = float32(math.Sin(a))
				row[3+3*nf+d*nf+f] = float32(math.Cos(a))
			}
		}
	}
	dev := tokens.Device()
	x, err := tensor.New(enc, []int{1, N, dim}, dev)
	if err == nil {
		x, err = m.PointLin.Forward(x)
	}
	if err == nil {
		x, err = m.PointMLP.forward(x)
	}
	if err != nil {
		return nil, err
	}
	var groups [2]struct {
		order []int
		g     [][2]int
	}
	for s := range groups {
		groups[s].order, groups[s].g = voxelGroups(pts, cfg.CellWidth, 0.5*float32(s)*cfg.CellWidth)
	}
	for i := range m.Blocks {
		kv, err := m.KVLin[i].Forward(tokens)
		if err != nil {
			return nil, err
		}
		if x, err = m.Blocks[i].forward(x, kv, func(j int, a flitoSA, h *tensor.Tensor) (*tensor.Tensor, error) {
			gr := groups[j%2]
			return voxelAttention(a, h, gr.order, gr.g)
		}); err != nil {
			return nil, fmt.Errorf("flito gs block %d: %w", i, err)
		}
	}
	shape, err := m.ShapeMLP.forward(x)
	if err != nil {
		return nil, err
	}
	color, err := m.ColorMLP.forward(x)
	if err != nil {
		return nil, err
	}
	sv, err := flitoHost(shape)
	if err != nil {
		return nil, err
	}
	cv, err := flitoHost(color)
	if err != nil {
		return nil, err
	}
	K := cfg.Expansion
	nsh := (cfg.SHDegree + 1) * (cfg.SHDegree + 1)
	sw, cw := len(sv)/(N*K), len(cv)/(N*K)
	if sw != 10 || cw != 1+3*nsh {
		return nil, fmt.Errorf("flito: output widths %d, %d; want 10, %d", sw, cw, 1+3*nsh)
	}
	g := &FLiToGaussians{SHDegree: cfg.SHDegree, XYZ: make([]float32, 3*N*K), Scaling: make([]float32, 3*N*K),
		Rotation: make([]float32, 4*N*K), Opacity: make([]float32, N*K), SH: make([]float32, 3*nsh*N*K)}
	sig := func(v float32) float32 { return float32(1 / (1 + math.Exp(-float64(v)))) }
	for n := range N {
		for k := range K {
			i := n*K + k
			s := sv[i*sw:][:sw]
			for d := range 3 {
				g.XYZ[3*i+d] = (sig(s[d])*2-1)*cfg.RegionScaling + pts[n][d]
			}
			var qn float64
			for d := range 4 {
				qn += float64(s[3+d]) * float64(s[3+d])
			}
			qn = math.Max(math.Sqrt(qn), 1e-12)
			for d := range 4 {
				g.Rotation[4*i+d] = float32(float64(s[3+d]) / qn)
			}
			for d := range 3 {
				sc := sig(s[7+d]) * cfg.ScalingScalar
				if cfg.MinScaling > 1e-8 {
					sc = float32(math.Sqrt(float64(sc*sc + cfg.MinScaling*cfg.MinScaling)))
				}
				g.Scaling[3*i+d] = sc
			}
			c := cv[i*cw:][:cw]
			g.Opacity[i] = sig(cfg.OpacityScale*c[0] + cfg.OpacityBias)
			copy(g.SH[3*nsh*i:][:3*nsh], c[1:])
		}
	}
	return g, nil
}

func flitoHost(t *tensor.Tensor) ([]float32, error) {
	h, err := t.To(device.CPU())
	if err == nil {
		h, err = h.Contiguous()
	}
	if err != nil {
		return nil, err
	}
	return tensor.MustSlice[float32](h), nil
}

// WritePLY writes g as the release's Gaussians.save_ply does: a binary
// little-endian 3DGS PLY with x, y, z, zero normals, f_dc_0..2 and
// f_rest_0..44 (each channel's coefficients together: all of red, then
// green, then blue), opacity as a logit, scale_0..2 as logs and rot_0..3
// as the decoder's quaternion in its x, y, z, w order. The frame is the
// model's own (no axis change). An opacity of exactly 0 or 1 (an infinite
// logit in torch) is clamped to ±16.64 so the file stays finite.
func (g *FLiToGaussians) WritePLY(path string) error {
	n := len(g.Opacity)
	nsh := (g.SHDegree + 1) * (g.SHDegree + 1)
	names := []string{"x", "y", "z", "nx", "ny", "nz", "f_dc_0", "f_dc_1", "f_dc_2"}
	for i := range 3 * (nsh - 1) {
		names = append(names, fmt.Sprintf("f_rest_%d", i))
	}
	names = append(names, "opacity", "scale_0", "scale_1", "scale_2", "rot_0", "rot_1", "rot_2", "rot_3")
	f, err := os.Create(path)
	if err != nil {
		return err
	}
	w := bufio.NewWriter(f)
	fmt.Fprintf(w, "ply\nformat binary_little_endian 1.0\nelement vertex %d\n", n)
	for _, s := range names {
		fmt.Fprintf(w, "property float %s\n", s)
	}
	fmt.Fprint(w, "end_header\n")
	row := make([]float32, 0, len(names))
	var b [4]byte
	for i := range n {
		row = append(row[:0], g.XYZ[3*i], g.XYZ[3*i+1], g.XYZ[3*i+2], 0, 0, 0)
		sh := g.SH[i*nsh*3:][:nsh*3]
		for c := range 3 {
			row = append(row, sh[c])
		}
		for c := range 3 {
			for k := 1; k < nsh; k++ {
				row = append(row, sh[k*3+c])
			}
		}
		p := float64(g.Opacity[i])
		l := math.Log(p / (1 - p))
		if math.IsInf(l, 0) || math.IsNaN(l) {
			l = math.Copysign(16.635532, p-0.5)
		}
		row = append(row, float32(l))
		for k := range 3 {
			row = append(row, float32(math.Log(float64(g.Scaling[3*i+k]))))
		}
		row = append(row, g.Rotation[4*i:4*i+4]...)
		for _, v := range row {
			binary.LittleEndian.PutUint32(b[:], math.Float32bits(v))
			if _, err := w.Write(b[:]); err != nil {
				f.Close()
				return err
			}
		}
	}
	if err := w.Flush(); err != nil {
		f.Close()
		return err
	}
	return f.Close()
}
