package models

import (
	"encoding/json"
	"errors"
	"fmt"
	"io/fs"
	"math"
	"os"
	"path/filepath"
	"strings"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/nn"
	"github.com/sushvibez/light/npy"
	"github.com/sushvibez/light/ops"
	"github.com/sushvibez/light/safetensors"
	"github.com/sushvibez/light/tensor"
)

// MotionBricks is NVIDIA's real-time motion in-betweening model
// (NVlabs/motionbricks) for the SOMA human skeleton (30 joints) and the
// Unitree G1 robot (34 model joints, 29 hinges). One generation fills in the
// motion between four context poses and up to four target poses at 30 Hz:
//
//   - the root network (a transformer) picks the length, 6 to 16 tokens of
//     four frames, and predicts the root path through a conditioned
//     convolutional decoder;
//   - the pose network (a masked token transformer) predicts the motion
//     tokens along that path, one step with argmax as in the release;
//   - the VQ-VAE decoder turns the tokens into motion features, conditioned
//     on the target poses and the root velocities.
//
// It follows the exporter's graph (tools/onnx/models): Predict is the
// feature-space core; PredictSOMA adds the SOMA T-pose change around it and
// PredictG1 the G1 joint-coordinate encoding and decoding. Batch size one.
type MotionBricks struct {
	Cfg MotionBricksConfig
	// J is the number of model joints: 30 (SOMA) or 34 (G1).
	J                    int
	MinTokens, MaxTokens int

	dev       device.Device
	mean, std []float32 // dual-layout statistics (global root 5, local root 4, body)
	sd        []float32 // sqrt(std² + 1e-5)

	root mbRootNet
	pose mbPoseNet
	dec  *mbDecoder

	codebook                []float32 // (heads, codes, dim)
	vqHeads, vqCodes, vqDim int
}

// MotionBricksConfig holds what the checkpoints do not record. A
// motionbricks.json next to them may set it; the defaults are the released
// models'.
type MotionBricksConfig struct {
	Rig                string `json:"rig"` // "soma" or "g1"; default from the statistics' size
	RootHeads          int    `json:"root_heads"`
	PoseHeads          int    `json:"pose_heads"`
	DilationGrowthRate int    `json:"dilation_growth_rate"`
}

const (
	mbFrames   = 4 // poses per token
	mbSlots    = 8 // context and target poses
	mbFPS      = 30
	mbStatsEps = 1e-5
	mbLNEps    = 1e-5
	// G1 joint coordinates: root position, root rotation (x, y, z, w), 29 hinges.
	MotionBricksG1Coords = 36
)

// MotionBricksInputs is one request in the networks' feature space, the SOMA
// ONNX interface: eight slots, four context poses then the target poses, in
// model space (y up, metres).
type MotionBricksInputs struct {
	GlobalRoot []float32 // (8, 5): root x, y, z, then cos and sin of the heading
	LocalRoot  []float32 // (8, 4): heading rate (rad/s), ground velocity x, z (m/s), root height
	// LocalPoses is (8, P): the J-1 non-root joint positions relative to the
	// root's ground point, then a 6D rotation (first two matrix columns) per
	// joint.
	LocalPoses                           []float32
	HasGlobalRoot, HasLocalRoot, HasPose [mbSlots]bool
	// Allowed[i] allows MinTokens+i tokens; nil allows all.
	Allowed []bool
}

// MotionBricksResult is one generation: 4·NumTokens frames of the 64 hold
// motion; the first token is the context, the last the targets.
type MotionBricksResult struct {
	// Motion is (64, 5 + (J-1)·3 + J·6 + J·3 + 4) global features per frame:
	// root position and heading (cos, sin), joint positions relative to the
	// root's ground point, 6D rotations, joint velocities, foot contacts.
	Motion    []float32
	NumTokens int

	// Intermediates: the root network's token-count logits (-Inf where not
	// allowed), its root path (64, 5, normalised), the pose tokens (16,
	// heads), the decoder's output (64, local features, normalised) and
	// Motion before a rig's output step.
	NumTokenLogits []float32
	RootValues     []float32
	PoseTokens     []int
	Recon          []float32
	Core           []float32
}

// Frames is the number of generated frames, 4·NumTokens.
func (r *MotionBricksResult) Frames() int { return mbFrames * r.NumTokens }

// PoseDim is P, the per-slot width of LocalPoses.
func (m *MotionBricks) PoseDim() int { return (m.J-1)*3 + m.J*6 }

// MotionDim is the width of a Motion frame.
func (m *MotionBricks) MotionDim() int { return 5 + m.bodyDim() }

func (m *MotionBricks) bodyDim() int { return (m.J-1)*3 + m.J*6 + m.J*3 + 4 }

// --- loading -------------------------------------------------------------------

// LoadMotionBricks loads a MotionBricks model from a folder holding the three
// released checkpoints (the pose, root and vqvae .safetensors, found by their
// paths as in nvidia/motionbricks' soma/ or g1/ folder) and the motion
// statistics mean.npy and std.npy. Weights are kept at F32 on dev.
func LoadMotionBricks(dir string, dev device.Device) (*MotionBricks, error) {
	files := map[string]string{}
	var mean, std string
	err := filepath.WalkDir(dir, func(p string, d fs.DirEntry, err error) error {
		if err != nil || d.IsDir() {
			return err
		}
		rel, _ := filepath.Rel(dir, p)
		low := strings.ToLower(filepath.ToSlash(rel))
		switch {
		case strings.HasSuffix(low, ".safetensors"):
			kind := "pose"
			if strings.Contains(low, "vqvae") {
				kind = "vqvae"
			} else if strings.Contains(low, "root") {
				kind = "root"
			} else if !strings.Contains(low, "pose") {
				return nil
			}
			if files[kind] != "" {
				return fmt.Errorf("motionbricks: two %s checkpoints in %s: %s and %s", kind, dir, files[kind], p)
			}
			files[kind] = p
		case filepath.Base(low) == "mean.npy" && mean == "":
			mean = p
		case filepath.Base(low) == "std.npy" && std == "":
			std = p
		}
		return nil
	})
	if err != nil {
		return nil, err
	}
	for _, k := range []string{"pose", "root", "vqvae"} {
		if files[k] == "" {
			return nil, fmt.Errorf("motionbricks: no %s checkpoint (.safetensors) in %s", k, dir)
		}
	}
	if mean == "" || std == "" {
		return nil, fmt.Errorf("motionbricks: no mean.npy / std.npy in %s", dir)
	}
	cfg := MotionBricksConfig{RootHeads: 16, PoseHeads: 16, DilationGrowthRate: 3}
	if raw, err := os.ReadFile(filepath.Join(dir, "motionbricks.json")); err == nil {
		if err := json.Unmarshal(raw, &cfg); err != nil {
			return nil, fmt.Errorf("motionbricks.json: %w", err)
		}
	} else if !errors.Is(err, fs.ErrNotExist) {
		return nil, err
	}
	m := &MotionBricks{Cfg: cfg, dev: dev}
	for i, p := range []string{mean, std} {
		t, err := npy.ReadFile(p, device.CPU())
		if err != nil {
			return nil, err
		}
		if t.DType() != dtype.F32 {
			if t, err = ops.Cast(t, dtype.F32); err != nil {
				return nil, err
			}
		}
		v := append([]float32(nil), tensor.MustSlice[float32](t)...)
		if i == 0 {
			m.mean = v
		} else {
			m.std = v
		}
	}
	D := len(m.mean)
	if len(m.std) != D || (D-10)%12 != 0 || D < 22 {
		return nil, fmt.Errorf("motionbricks: statistics of size %d / %d", D, len(m.std))
	}
	m.J = (D - 10) / 12
	switch m.Cfg.Rig {
	case "":
		switch m.J {
		case 30:
			m.Cfg.Rig = "soma"
		case 34:
			m.Cfg.Rig = "g1"
		default:
			return nil, fmt.Errorf("motionbricks: %d joints; set rig in motionbricks.json", m.J)
		}
	case "soma", "g1":
	default:
		return nil, fmt.Errorf("motionbricks: unknown rig %q", m.Cfg.Rig)
	}
	if want := map[string]int{"soma": 30, "g1": 34}[m.Cfg.Rig]; m.J != want {
		return nil, fmt.Errorf("motionbricks: the %s rig has %d joints, the statistics %d", m.Cfg.Rig, want, m.J)
	}
	m.sd = make([]float32, D)
	for i, s := range m.std {
		m.sd[i] = float32(math.Sqrt(float64(s*s + mbStatsEps)))
	}

	ld := map[string]*mbLoader{}
	for k, p := range files {
		hf, _, err := safetensors.LoadFiles([]string{p}, device.CPU())
		if err != nil {
			return nil, err
		}
		pre := "pose_net."
		if k != "vqvae" {
			pre = "backbone_net."
			for name := range hf {
				if strings.HasPrefix(name, "mmm_net.") {
					pre = "mmm_net."
					break
				}
			}
		}
		ld[k] = &mbLoader{hf: hf, pre: pre, dev: dev, dgr: cfg.DilationGrowthRate}
	}
	if err := m.loadRoot(ld["root"]); err != nil {
		return nil, err
	}
	if err := m.loadPose(ld["pose"]); err != nil {
		return nil, err
	}
	if err := m.loadVQ(ld["vqvae"]); err != nil {
		return nil, err
	}
	return m, nil
}

func (m *MotionBricks) loadRoot(l *mbLoader) error {
	r := &m.root
	r.projPose, r.projLocal, r.projGlobal = l.lin("_proj_local_pose"), l.lin("_proj_local_root_value"), l.lin("_proj_global_root_value")
	r.noPose, r.noLocal, r.noGlobal = l.host("_no_local_pose_emb"), l.host("_no_local_root_emb"), l.host("_no_global_root_emb")
	r.convNoFrame = l.host("_conv_no_frame_emb")
	r.start, r.end = l.fc("_proj_start_input"), l.fc("_proj_end_input")
	r.inPos = l.host("_input_position_emb.weight")
	r.numTokEmb = l.host("_proj_input_num_tokens.weight")
	if l.has("_middle_token_emb.weight") {
		r.midTokEmb = l.host("_middle_token_emb.weight")
	}
	r.pe = l.host("_position_emb.embed")
	r.logit = l.lin("_proj_num_token_output_logit")
	r.shared = l.encoder("_shared_transformer_model", m.Cfg.RootHeads)
	if l.has("_root_token_transformer_model.layers.0.linear1.weight") {
		r.rootTok = l.encoder("_root_token_transformer_model", m.Cfg.RootHeads)
	}
	r.conv = l.decoder("_conv_output.")
	if l.err != nil {
		return fmt.Errorf("motionbricks root: %w", l.err)
	}
	r.E = len(r.convNoFrame)
	m.MaxTokens = len(r.pe) / r.E
	m.MinTokens = m.MaxTokens + 3 - len(r.numTokEmb)/r.E
	if m.MaxTokens*r.E != len(r.pe) || len(r.inPos) != 2*mbFrames*r.E || m.MinTokens < 1 || m.MinTokens > m.MaxTokens ||
		r.projPose.W.Dim(1) != m.PoseDim()+1 || r.projGlobal.W.Dim(1) != 5 || r.projLocal.W.Dim(1) != 4 ||
		r.logit.W.Dim(0) != m.MaxTokens-m.MinTokens+2 || r.E%m.Cfg.RootHeads != 0 {
		return fmt.Errorf("motionbricks root: unexpected shapes (E %d, %d joints)", r.E, m.J)
	}
	if r.midTokEmb == nil && r.rootTok != nil {
		return fmt.Errorf("motionbricks root: a root-token transformer without _middle_token_emb")
	}
	return nil
}

func (m *MotionBricks) loadPose(l *mbLoader) error {
	p := &m.pose
	p.tokEmb = l.host("_pose_token_emb.weight")
	tokShape := l.shape("_pose_token_emb.weight")
	p.projTok = l.fc("_proj_pose_token_emb")
	p.projRoot, p.projPose = l.lin("_proj_local_root_values"), l.lin("_proj_local_pose")
	p.numValid = l.host("_proj_num_valid_positions.weight")
	p.projIn = l.lin("_proj_input.0")
	p.pe = l.host("_position_emb.embed")
	p.logit = l.lin("_proj_pose_output_logit")
	p.enc = l.encoder("_transformer_model", m.Cfg.PoseHeads)
	if l.err != nil {
		return fmt.Errorf("motionbricks pose: %w", l.err)
	}
	p.tdim = tokShape[1]
	p.E = p.projIn.W.Dim(0)
	p.pfw = p.projTok.proj.W.Dim(0)
	p.rfw = p.projRoot.W.Dim(0)
	p.tlw = len(p.numValid) / (m.MaxTokens - m.MinTokens + 1)
	if len(p.pe) != m.MaxTokens*p.E || p.pfw%mbFrames != 0 || p.projPose.W.Dim(0) != p.pfw/mbFrames ||
		p.projPose.W.Dim(1) != m.PoseDim()+1 || p.projRoot.W.Dim(1) != 4*mbFrames ||
		p.projIn.W.Dim(1) != p.pfw+p.rfw+p.tlw || p.E%m.Cfg.PoseHeads != 0 {
		return fmt.Errorf("motionbricks pose: unexpected shapes")
	}
	return nil
}

func (m *MotionBricks) loadVQ(l *mbLoader) error {
	m.codebook = l.host("quantizer.vq._codebook.embed")
	sh := l.shape("quantizer.vq._codebook.embed")
	m.dec = l.decoder("decoder.")
	if l.err != nil {
		return fmt.Errorf("motionbricks vqvae: %w", l.err)
	}
	if len(sh) != 3 {
		return fmt.Errorf("motionbricks vqvae: codebook shape %v", sh)
	}
	m.vqHeads, m.vqCodes, m.vqDim = sh[0], sh[1], sh[2]
	p := &m.pose
	if len(p.tokEmb) != m.vqHeads*(m.vqCodes+1)*p.tdim || p.logit.W.Dim(0) != m.vqHeads*m.vqCodes ||
		p.projTok.layers[0].W.Dim(1) != m.vqHeads*p.tdim || m.dec.in.cin != m.vqHeads*m.vqDim ||
		m.dec.out.cout != 4+m.bodyDim() {
		return fmt.Errorf("motionbricks vqvae: codebook %v does not fit the pose network or the decoder", sh)
	}
	return nil
}

// mbLoader builds layers from one checkpoint's tensors under a key prefix.
type mbLoader struct {
	hf  map[string]*tensor.Tensor
	pre string
	dev device.Device
	dgr int
	err error
}

func (l *mbLoader) has(name string) bool { _, ok := l.hf[l.pre+name]; return ok }

func (l *mbLoader) shape(name string) []int {
	t, ok := l.hf[l.pre+name]
	if !ok {
		return nil
	}
	return t.Shape().Dims()
}

func (l *mbLoader) host(name string) []float32 {
	if l.err != nil {
		return nil
	}
	t, ok := l.hf[l.pre+name]
	if !ok {
		l.err = fmt.Errorf("missing %s%s", l.pre, name)
		return nil
	}
	if t.DType() != dtype.F32 {
		if t, l.err = ops.Cast(t, dtype.F32); l.err != nil {
			return nil
		}
	}
	return append([]float32(nil), tensor.MustSlice[float32](t)...)
}

func (l *mbLoader) up(v []float32, dims ...int) *tensor.Tensor {
	if l.err != nil {
		return nil
	}
	t, err := tensor.New(v, dims, l.dev)
	l.err = err
	return t
}

// linWB builds a Linear from a (out, in) weight and an optional bias.
func (l *mbLoader) linWB(wname, bname string) *nn.Linear {
	sh := l.shape(wname)
	w := l.host(wname)
	if l.err != nil {
		return nil
	}
	if len(sh) != 2 {
		l.err = fmt.Errorf("%s%s: shape %v, want a matrix", l.pre, wname, sh)
		return nil
	}
	lin, err := nn.NewLinearPlaceholder(sh[1], sh[0], false, l.dev)
	if err != nil {
		l.err = err
		return nil
	}
	if l.err = lin.SetWeight(l.up(w, sh...)); l.err != nil {
		return nil
	}
	if l.has(bname) {
		lin.B = l.up(l.host(bname), sh[0])
	}
	return lin
}

func (l *mbLoader) lin(name string) *nn.Linear { return l.linWB(name+".weight", name+".bias") }

func (l *mbLoader) fc(name string) mbFC {
	var f mbFC
	for i := 0; l.has(fmt.Sprintf("%s.fc_layers.%d.weight", name, i)); i++ {
		f.layers = append(f.layers, l.lin(fmt.Sprintf("%s.fc_layers.%d", name, i)))
	}
	f.proj = l.lin(name + ".forward_projection")
	if len(f.layers) == 0 && l.err == nil {
		l.err = fmt.Errorf("missing %s%s.fc_layers", l.pre, name)
	}
	return f
}

func (l *mbLoader) encoder(name string, heads int) *mbEncoder {
	e := &mbEncoder{heads: heads}
	for i := 0; l.has(fmt.Sprintf("%s.layers.%d.linear1.weight", name, i)); i++ {
		p := fmt.Sprintf("%s.layers.%d.", name, i)
		e.layers = append(e.layers, &mbTLayer{
			inProj:  l.linWB(p+"self_attn.in_proj_weight", p+"self_attn.in_proj_bias"),
			outProj: l.lin(p + "self_attn.out_proj"),
			l1:      l.lin(p + "linear1"), l2: l.lin(p + "linear2"),
			n1w: l.up(l.host(p+"norm1.weight"), l.shape(p+"norm1.weight")...),
			n1b: l.up(l.host(p+"norm1.bias"), l.shape(p+"norm1.bias")...),
			n2w: l.up(l.host(p+"norm2.weight"), l.shape(p+"norm2.weight")...),
			n2b: l.up(l.host(p+"norm2.bias"), l.shape(p+"norm2.bias")...),
		})
	}
	if len(e.layers) == 0 && l.err == nil {
		l.err = fmt.Errorf("missing %s%s.layers", l.pre, name)
	}
	return e
}

// conv loads a Conv1d (Cout, Cin, k) as the (Cout, k·Cin) matrix of its
// im2col form; padding keeps the length (k odd).
func (l *mbLoader) conv(name string, dil int) *mbConv {
	sh := l.shape(name + ".weight")
	w := l.host(name + ".weight")
	b := l.host(name + ".bias")
	if l.err != nil {
		return nil
	}
	if len(sh) != 3 || sh[2]%2 != 1 || len(b) != sh[0] {
		l.err = fmt.Errorf("%s%s: weight shape %v", l.pre, name, sh)
		return nil
	}
	cout, cin, k := sh[0], sh[1], sh[2]
	wc := make([]float32, len(w))
	for o := range cout {
		for c := range cin {
			for j := range k {
				wc[o*k*cin+j*cin+c] = w[(o*cin+c)*k+j]
			}
		}
	}
	return &mbConv{w: l.up(wc, cout, k*cin), b: l.up(b, cout, 1), k: k, dil: dil, cin: cin, cout: cout}
}

// decoder loads a DoubleCondDecoder under prefix p (".model.0" ...).
func (l *mbLoader) decoder(p string) *mbDecoder {
	d := &mbDecoder{}
	if l.err != nil {
		return d
	}
	d.in = l.conv(p+"model.0", 1)
	for i := 0; l.has(fmt.Sprintf("%smodel.%d.2.weight", p, 2+i)); i++ {
		d.downT++
	}
	depth := 0
	for l.has(fmt.Sprintf("%smodel.2.0.model.%d.conv1.weight", p, depth)) {
		depth++
	}
	if d.downT == 0 || depth == 0 {
		l.err = fmt.Errorf("missing %smodel.2 blocks", l.pre+p)
		return d
	}
	for i := range d.downT {
		s := mbStage{}
		q := fmt.Sprintf("%smodel.%d.", p, 2+i)
		for b := range depth {
			dil := 1
			for range depth - 1 - b {
				dil *= l.dgr
			}
			s.res = append(s.res, mbRes{
				c1: l.conv(fmt.Sprintf("%s0.model.%d.conv1", q, b), dil),
				c2: l.conv(fmt.Sprintf("%s0.model.%d.conv2", q, b), 1),
			})
		}
		s.up = l.conv(q+"2", 1)
		if n := fmt.Sprintf("%starget_cond_blocks.%d", p, 2*i); l.has(n + ".weight") {
			s.tc = l.lin(n)
		}
		if n := fmt.Sprintf("%sexternal_cond_blocks.%d", p, 2*i); l.has(n + ".weight") {
			s.ec = l.lin(n)
		}
		d.stages = append(d.stages, s)
	}
	d.mid = l.conv(fmt.Sprintf("%smodel.%d", p, 2+d.downT), 1)
	d.out = l.conv(fmt.Sprintf("%smodel.%d", p, 4+d.downT), 1)
	if l.err == nil {
		d.width = d.in.cout
	}
	return d
}

// --- layers --------------------------------------------------------------------

type mbConv struct {
	w, b              *tensor.Tensor // (Cout, k·Cin), (Cout, 1)
	k, dil, cin, cout int
}

// fwd runs the convolution on x (Cin, T).
func (c *mbConv) fwd(o *iop, x *tensor.Tensor) *tensor.Tensor {
	cols := o.do(func() (*tensor.Tensor, error) {
		if c.k == 1 {
			return x.Contiguous()
		}
		return ops.Im2Col1d(x, c.k, c.dil, c.dil*(c.k-1)/2, 0, x.Dim(1))
	})
	return o.add(o.do(func() (*tensor.Tensor, error) { return ops.MatMul(c.w, cols) }), c.b)
}

// mbFC is FCBlock: Linear + LeakyReLU(0.01) layers, then a projection.
type mbFC struct {
	layers []*nn.Linear
	proj   *nn.Linear
}

func (f mbFC) fwd(o *iop, x *tensor.Tensor) *tensor.Tensor {
	for _, l := range f.layers {
		y := o.lin(l, x)
		x = o.do(func() (*tensor.Tensor, error) { return ops.LeakyReLU(y, 0.01) })
	}
	return o.lin(f.proj, x)
}

// mbTLayer is nn.TransformerEncoderLayer: post-norm, ReLU feed-forward.
type mbTLayer struct {
	inProj, outProj, l1, l2 *nn.Linear
	n1w, n1b, n2w, n2b      *tensor.Tensor
}

type mbEncoder struct {
	layers []*mbTLayer
	heads  int
}

// fwd runs the encoder on x (S, E); masked keys (true) are left out of
// every query's attention (src_key_padding_mask).
func (e *mbEncoder) fwd(o *iop, x *tensor.Tensor, masked []bool, dev device.Device) *tensor.Tensor {
	if o.err != nil {
		return nil
	}
	S, E := x.Dim(0), x.Dim(1)
	H := e.heads
	D := E / H
	var mask *tensor.Tensor
	if masked != nil {
		mv := make([]float32, S*S)
		for q := range S {
			for k := range S {
				if masked[k] {
					mv[q*S+k] = -1e9
				}
			}
		}
		mask = o.do(func() (*tensor.Tensor, error) { return tensor.New(mv, []int{S, S}, dev) })
	}
	for _, L := range e.layers {
		qkv := o.lin(L.inProj, x)
		head := func(i int) *tensor.Tensor {
			return o.reshape(o.perm(o.reshape(o.narrow(qkv, 1, i*E, E), S, H, D), 1, 0, 2), 1, H, S, D)
		}
		q, k, v := head(0), head(1), head(2)
		a := o.do(func() (*tensor.Tensor, error) { return nn.SDPA(q, k, v, mask) })
		a = o.reshape(o.perm(o.reshape(a, H, S, D), 1, 0, 2), S, E)
		x = o.ln(o.add(x, o.lin(L.outProj, a)), L.n1w, L.n1b, mbLNEps)
		f := o.lin(L.l2, o.un(ops.Relu, o.lin(L.l1, x)))
		x = o.ln(o.add(x, f), L.n2w, L.n2b, mbLNEps)
	}
	return x
}

type mbRes struct{ c1, c2 *mbConv }

type mbStage struct {
	res    []mbRes
	up     *mbConv
	tc, ec *nn.Linear // target / external condition fusion, or nil
}

// mbDecoder is DoubleCondDecoder (cond_fusion_last_layer off): convolutions
// upsampling tokens to frames, with the target poses written over the
// hidden state at their frames and an external per-frame condition fused in
// before each upsampling stage.
type mbDecoder struct {
	in       *mbConv
	stages   []mbStage
	mid, out *mbConv
	width    int
	downT    int
}

// fwd decodes x (Cin, T0) to (Cout, T0·2^downT). ext is (T, extDim) and
// target (T, tdim) with hasTarget (T) for T = T0·2^downT frames; mask (T0)
// is the token mask (1 valid, 0 padding).
func (d *mbDecoder) fwd(o *iop, dev device.Device, x *tensor.Tensor, ext []float32, extDim int, target []float32, tdim int, hasTarget []bool, mask []float32) *tensor.Tensor {
	if o.err != nil {
		return nil
	}
	up := func(v []float32, dims ...int) *tensor.Tensor {
		return o.do(func() (*tensor.Tensor, error) { return tensor.New(v, dims, dev) })
	}
	mt := up(mask, 1, len(mask))
	h := o.un(ops.Relu, d.in.fwd(o, o.mul(x, mt)))
	W := d.width
	for i, s := range d.stages {
		nfp := 1 << (d.downT - i)
		npos := len(mask)
		hT := mbTranspose(mbDown(o, h), W, npos) // (npos, W)
		if s.tc != nil && target != nil {
			cw := W / nfp
			htc := mbDown(o, o.un(ops.Relu, o.lin(s.tc, up(target, len(hasTarget), tdim))))
			for r, on := range hasTarget {
				if on && o.err == nil {
					copy(hT[r*cw:(r+1)*cw], htc[r*cw:(r+1)*cw])
				}
			}
		}
		if s.ec != nil && o.err == nil {
			ed := nfp * extDim
			in := make([]float32, npos*(W+ed))
			for p := range npos {
				copy(in[p*(W+ed):], hT[p*W:(p+1)*W])
				copy(in[p*(W+ed)+W:], ext[p*ed:(p+1)*ed])
			}
			hT = mbDown(o, o.un(ops.Relu, o.lin(s.ec, up(in, npos, W+ed))))
		}
		if o.err != nil {
			return nil
		}
		h = up(mbTranspose(hT, npos, W), W, npos)
		for _, r := range s.res {
			h = o.mul(h, mt)
			t := o.mul(o.un(ops.Relu, h), mt)
			t = o.mul(o.un(ops.Relu, r.c1.fwd(o, t)), mt)
			h = o.mul(o.add(r.c2.fwd(o, t), h), mt)
		}
		// nearest 2x upsampling of the frames and the mask
		hv := mbDown(o, h)
		if o.err != nil {
			return nil
		}
		hu := make([]float32, 2*len(hv))
		for c := range W {
			for p := range npos {
				hu[c*2*npos+2*p] = hv[c*npos+p]
				hu[c*2*npos+2*p+1] = hv[c*npos+p]
			}
		}
		m2 := make([]float32, 2*npos)
		for p, v := range mask {
			m2[2*p], m2[2*p+1] = v, v
		}
		mask, mt = m2, up(m2, 1, 2*npos)
		h = s.up.fwd(o, o.mul(up(hu, W, 2*npos), mt))
	}
	h = o.un(ops.Relu, d.mid.fwd(o, o.mul(h, mt)))
	return o.mul(d.out.fwd(o, o.mul(h, mt)), mt)
}

type mbRootNet struct {
	projPose, projLocal, projGlobal        *nn.Linear
	noPose, noLocal, noGlobal, convNoFrame []float32
	start, end                             mbFC
	inPos, numTokEmb, midTokEmb, pe        []float32
	logit                                  *nn.Linear
	shared, rootTok                        *mbEncoder
	conv                                   *mbDecoder
	E                                      int
}

type mbPoseNet struct {
	tokEmb, numValid, pe       []float32
	projTok                    mbFC
	projRoot, projPose, projIn *nn.Linear
	logit                      *nn.Linear
	enc                        *mbEncoder
	tdim, E, pfw, rfw, tlw     int
}

// --- host helpers ----------------------------------------------------------------

func mbDown(o *iop, t *tensor.Tensor) []float32 {
	c := o.do(func() (*tensor.Tensor, error) {
		c, err := t.Contiguous() // a view with an offset copies
		if err != nil {
			return nil, err
		}
		return c.To(device.CPU())
	})
	if o.err != nil {
		return nil
	}
	return append([]float32(nil), tensor.MustSlice[float32](c)...)
}

// mbTranspose turns a row-major (r, c) matrix into (c, r).
func mbTranspose(v []float32, r, c int) []float32 {
	out := make([]float32, len(v))
	for i := range r {
		for j := range c {
			out[j*r+i] = v[i*c+j]
		}
	}
	return out
}

func mbAtan2(y, x float32) float32 { return float32(math.Atan2(float64(y), float64(x))) }

func mbArgmax(v []float32) int {
	best := 0
	for i, x := range v {
		if x > v[best] {
			best = i
		}
	}
	return best
}

func (m *MotionBricks) norm(x float32, i int) float32   { return (x - m.mean[i]) / m.sd[i] }
func (m *MotionBricks) unnorm(x float32, i int) float32 { return x*m.sd[i] + m.mean[i] }

// --- inference -------------------------------------------------------------------

// Predict runs one generation in feature space (the exporter's
// motion_inference.predict with the release configuration).
func (m *MotionBricks) Predict(in MotionBricksInputs) (*MotionBricksResult, error) {
	const F, S = mbFrames, mbSlots
	P, Dg, Dl := m.PoseDim(), m.MotionDim(), 4+m.bodyDim()
	T := m.MaxTokens * F
	nT := m.MaxTokens - m.MinTokens + 1
	if len(in.GlobalRoot) != S*5 || len(in.LocalRoot) != S*4 || len(in.LocalPoses) != S*P {
		return nil, fmt.Errorf("motionbricks: inputs (%d, %d, %d), want (8·5, 8·4, 8·%d)", len(in.GlobalRoot), len(in.LocalRoot), len(in.LocalPoses), P)
	}
	allowed := in.Allowed
	if allowed == nil {
		allowed = make([]bool, nT)
		for i := range allowed {
			allowed[i] = true
		}
	}
	if len(allowed) != nT {
		return nil, fmt.Errorf("motionbricks: %d allowed token counts, want %d", len(allowed), nT)
	}
	some := false
	for _, a := range allowed {
		some = some || a
	}
	if !some {
		return nil, fmt.Errorf("motionbricks: no token count allowed")
	}
	o := &iop{}
	dev := m.dev
	up := func(v []float32, dims ...int) *tensor.Tensor {
		return o.do(func() (*tensor.Tensor, error) { return tensor.New(v, dims, dev) })
	}

	// Recentre on the first context root's ground point; normalise.
	offX, offZ := in.GlobalRoot[0], in.GlobalRoot[2]
	head0 := mbAtan2(in.GlobalRoot[4], in.GlobalRoot[3])
	rec := append([]float32(nil), in.GlobalRoot...)
	gN := make([]float32, S*5)
	lN := make([]float32, S*4)
	pn := make([]float32, S*(P+1))
	for t := range S {
		rec[t*5] -= offX
		rec[t*5+2] -= offZ
		for c := range 5 {
			gN[t*5+c] = m.norm(rec[t*5+c], c)
		}
		for c := range 4 {
			lN[t*4+c] = m.norm(in.LocalRoot[t*4+c], 5+c)
		}
		pn[t*(P+1)] = m.norm(rec[t*5+1], 8)
		for i := range P {
			pn[t*(P+1)+1+i] = m.norm(in.LocalPoses[t*P+i], 9+i)
		}
	}

	// Root network: the token count, then the root path.
	r := &m.root
	E := r.E
	blend := func(x []float32, no []float32, has [S]bool) []float32 {
		w := len(no)
		for t := range S {
			if !has[t] {
				copy(x[t*w:(t+1)*w], no)
			}
		}
		return x
	}
	lpe := blend(mbDown(o, o.lin(r.projPose, up(pn, S, P+1))), r.noPose, in.HasPose)
	lre := blend(mbDown(o, o.lin(r.projLocal, up(lN, S, 4))), r.noLocal, in.HasLocalRoot)
	gre := blend(mbDown(o, o.lin(r.projGlobal, up(gN, S, 5))), r.noGlobal, in.HasGlobalRoot)
	if o.err != nil {
		return nil, o.err
	}
	dp, dl, dg := len(r.noPose), len(r.noLocal), len(r.noGlobal)
	w := dp + dl + dg
	cat := make([]float32, S*w)
	for t := range S {
		copy(cat[t*w:], lpe[t*dp:(t+1)*dp])
		copy(cat[t*w+dp:], lre[t*dl:(t+1)*dl])
		copy(cat[t*w+dp+dl:], gre[t*dg:(t+1)*dg])
	}
	frame := append(mbDown(o, r.start.fwd(o, up(cat[:F*w], F, w))), mbDown(o, r.end.fwd(o, up(cat[F*w:], F, w)))...)
	if o.err != nil {
		return nil, o.err
	}
	positioned := make([]float32, S*E)
	for i := range positioned {
		positioned[i] = frame[i] + r.inPos[i]
	}
	masked := m.MaxTokens + 2
	seq1 := append(append([]float32(nil), r.numTokEmb[(masked-m.MinTokens)*E:(masked-m.MinTokens+1)*E]...), positioned...)
	out1 := r.shared.fwd(o, up(seq1, S+1, E), nil, dev)
	logits := mbDown(o, o.lin(r.logit, o.narrow(out1, 0, 0, 1)))
	if o.err != nil {
		return nil, o.err
	}
	ml := append([]float32(nil), logits...)
	ml[m.MaxTokens+1-m.MinTokens] = float32(math.Inf(-1))
	for i := range nT {
		if !allowed[i] {
			ml[i] = float32(math.Inf(-1))
		}
	}
	chosen := mbArgmax(ml)
	ntok := chosen + m.MinTokens
	L := ntok * F

	second := r.pe
	if r.rootTok != nil {
		seq2 := append(append(append([]float32(nil), r.midTokEmb[chosen*E:(chosen+1)*E]...), positioned...), r.pe...)
		km := make([]bool, 1+S+m.MaxTokens)
		for p := range m.MaxTokens {
			km[1+S+p] = p >= ntok
		}
		out2 := r.rootTok.fwd(o, up(seq2, 1+S+m.MaxTokens, E), km, dev)
		second = mbDown(o, o.narrow(out2, 0, 1+S, m.MaxTokens))
	}
	tokMask := make([]float32, m.MaxTokens)
	for p := range ntok {
		tokMask[p] = 1
	}
	var hasFrame [S]bool
	for t := range S {
		hasFrame[t] = in.HasPose[t] || in.HasGlobalRoot[t] || in.HasLocalRoot[t]
	}
	frameC := func(t int) []float32 {
		if hasFrame[t] {
			return frame[t*E : (t+1)*E]
		}
		return r.convNoFrame
	}
	denseFrame := make([]float32, T*E)
	denseRoot := make([]float32, T*5)
	denseHas := make([]bool, T)
	for f := range T {
		copy(denseFrame[f*E:], r.convNoFrame)
	}
	for i := range F {
		copy(denseFrame[i*E:], frameC(i))
		copy(denseRoot[i*5:], gN[i*5:(i+1)*5])
		denseHas[i] = in.HasGlobalRoot[i]
	}
	for i := range F {
		f := L - F + i
		copy(denseFrame[f*E:], frameC(F+i))
		copy(denseRoot[f*5:], gN[(F+i)*5:(F+i+1)*5])
		denseHas[f] = in.HasGlobalRoot[F+i]
	}
	xr := up(mbTranspose(second, m.MaxTokens, E), E, m.MaxTokens)
	rootVals := mbTranspose(mbDown(o, r.conv.fwd(o, dev, xr, denseFrame, E, denseRoot, 5, denseHas, tokMask)), 5, T)
	if o.err != nil {
		return nil, o.err
	}

	// Local root features of the predicted path; the last frame takes the
	// target's own when given.
	lr := m.globalRootToLocal(rootVals, L)
	if in.HasLocalRoot[S-1] {
		copy(lr[(L-1)*4:L*4], lN[(S-1)*4:S*4])
	}

	// Pose network: one masked-token step, argmax.
	poseCond := make([]float32, T*(P+1))
	hasPC := make([]bool, T)
	copy(poseCond, pn[:F*(P+1)])
	copy(hasPC, in.HasPose[:F])
	for i := range F {
		f := L - F + i
		for c := range P + 1 {
			poseCond[f*(P+1)+c] += pn[(F+i)*(P+1)+c]
		}
		hasPC[f] = hasPC[f] || in.HasPose[F+i]
	}
	tokens, err := m.poseTokens(o, rootVals, poseCond, hasPC, ntok)
	if err != nil {
		return nil, err
	}

	// Decode the tokens into local features.
	H, cdh := m.vqHeads, m.vqDim
	xq := make([]float32, H*cdh*m.MaxTokens)
	for p := range m.MaxTokens {
		for h := range H {
			code := m.codebook[(h*m.vqCodes+tokens[p*H+h])*cdh:]
			for d := range cdh {
				xq[(h*cdh+d)*m.MaxTokens+p] = code[d]
			}
		}
	}
	ext := make([]float32, T*2)
	for f := range T {
		ext[f*2], ext[f*2+1] = lr[f*4+1], lr[f*4+2]
	}
	recon := mbTranspose(mbDown(o, m.dec.fwd(o, dev, up(xq, H*cdh, m.MaxTokens), ext, 2, poseCond, P+1, hasPC, tokMask)), Dl, T)
	if o.err != nil {
		return nil, o.err
	}
	motion := m.localToGlobal(recon, T)

	if m.Cfg.Rig == "soma" {
		m.heightCorrection(motion, rootVals, gN, in.HasGlobalRoot, ntok)
	}
	// Restore the first context root's ground point and heading.
	for f := range T {
		g := motion[f*Dg:]
		a := mbAtan2(g[4], g[3]) + head0
		g[3], g[4] = float32(math.Cos(float64(a))), float32(math.Sin(float64(a)))
		g[0] += offX
		g[2] += offZ
	}
	return &MotionBricksResult{Motion: motion, NumTokens: ntok, NumTokenLogits: ml, RootValues: rootVals,
		PoseTokens: tokens, Recon: recon, Core: append([]float32(nil), motion...)}, nil
}

// poseTokens runs the pose network once on all-masked tokens and returns the
// argmax token per (position, head).
func (m *MotionBricks) poseTokens(o *iop, rootVals, poseCond []float32, hasPC []bool, ntok int) ([]int, error) {
	const F = mbFrames
	p := &m.pose
	dev := m.dev
	up := func(v []float32, dims ...int) *tensor.Tensor {
		return o.do(func() (*tensor.Tensor, error) { return tensor.New(v, dims, dev) })
	}
	P := m.PoseDim()
	T := m.MaxTokens * F
	H, cph := m.vqHeads, m.vqCodes
	// root condition: position x, z and heading of the global root path
	rc := make([]float32, T*4)
	for f := range T {
		rc[f*4], rc[f*4+1], rc[f*4+2], rc[f*4+3] = rootVals[f*5], rootVals[f*5+2], rootVals[f*5+3], rootVals[f*5+4]
	}
	re := mbDown(o, o.lin(p.projRoot, up(rc, m.MaxTokens, F*4)))
	pce := mbDown(o, o.lin(p.projPose, up(poseCond, T, P+1)))
	tok := make([]float32, H*p.tdim)
	for h := range H {
		id := h*(cph+1) + cph // the mask token
		copy(tok[h*p.tdim:], p.tokEmb[id*p.tdim:(id+1)*p.tdim])
	}
	tokIn := make([]float32, m.MaxTokens*H*p.tdim)
	for q := range m.MaxTokens {
		copy(tokIn[q*H*p.tdim:], tok)
	}
	te := mbDown(o, p.projTok.fwd(o, up(tokIn, m.MaxTokens, H*p.tdim)))
	if o.err != nil {
		return nil, o.err
	}
	cw := p.pfw / F
	poseEmb := te
	for f := range T {
		if hasPC[f] {
			copy(poseEmb[f*cw:(f+1)*cw], pce[f*cw:(f+1)*cw])
		}
	}
	nte := p.numValid[(ntok-m.MinTokens)*p.tlw : (ntok-m.MinTokens+1)*p.tlw]
	wi := p.pfw + p.rfw + p.tlw
	inp := make([]float32, m.MaxTokens*wi)
	for q := range m.MaxTokens {
		copy(inp[q*wi:], poseEmb[q*p.pfw:(q+1)*p.pfw])
		copy(inp[q*wi+p.pfw:], re[q*p.rfw:(q+1)*p.rfw])
		copy(inp[q*wi+p.pfw+p.rfw:], nte)
	}
	h := o.add(o.un(ops.Relu, o.lin(p.projIn, up(inp, m.MaxTokens, wi))), up(p.pe, m.MaxTokens, p.E))
	km := make([]bool, m.MaxTokens)
	for q := range km {
		km[q] = q >= ntok
	}
	logits := mbDown(o, o.lin(p.logit, p.enc.fwd(o, h, km, dev)))
	if o.err != nil {
		return nil, o.err
	}
	tokens := make([]int, m.MaxTokens*H)
	for q := range m.MaxTokens {
		for hh := range H {
			tokens[q*H+hh] = mbArgmax(logits[(q*H+hh)*cph : (q*H+hh+1)*cph])
		}
	}
	return tokens, nil
}

// globalRootToLocal converts the normalised global root path (T, 5) to
// normalised local root features (T, 4): heading rate, ground velocity and
// height, the velocities at the last of the L frames repeating the frame
// before (global_root_to_local_onnx_compatible).
func (m *MotionBricks) globalRootToLocal(g []float32, L int) []float32 {
	T := len(g) / 5
	ang := make([]float32, T)
	pos := make([]float32, T*3)
	for f := range T {
		for c := range 3 {
			pos[f*3+c] = m.unnorm(g[f*5+c], c)
		}
		a := mbAtan2(m.unnorm(g[f*5+4], 4), m.unnorm(g[f*5+3], 3))
		ang[f] = mbAtan2(float32(math.Sin(float64(a/2))), float32(math.Cos(float64(a/2)))) * 2
	}
	av := make([]float32, T)
	vel := make([]float32, T*3)
	for f := range T - 1 {
		c0, s0 := float32(math.Cos(float64(ang[f]))), float32(math.Sin(float64(ang[f])))
		c1, s1 := float32(math.Cos(float64(ang[f+1]))), float32(math.Sin(float64(ang[f+1])))
		av[f] = mbFPS * mbAtan2(s1*c0-c1*s0, c1*c0+s1*s0)
		for c := range 3 {
			vel[f*3+c] = mbFPS * (pos[(f+1)*3+c] - pos[f*3+c])
		}
	}
	if L >= 2 {
		av[L-1] = av[L-2]
		copy(vel[(L-1)*3:L*3], vel[(L-2)*3:(L-1)*3])
	}
	out := make([]float32, T*4)
	for f := range T {
		out[f*4] = m.norm(av[f], 5)
		out[f*4+1] = m.norm(vel[f*3], 6)
		out[f*4+2] = m.norm(vel[f*3+2], 7)
		out[f*4+3] = m.norm(pos[f*3+1], 8)
	}
	return out
}

// localToGlobal integrates normalised local features (T, 4 + body) into
// global features (T, 5 + body), unnormalised (DualRootLocalBody.local_to_global).
func (m *MotionBricks) localToGlobal(l []float32, T int) []float32 {
	B := m.bodyDim()
	Dl, Dg := 4+B, 5+B
	out := make([]float32, T*Dg)
	var ang, px, pz float64 // cumulative sums (PyTorch accumulates in double on CPU)
	for f := range T {
		x := l[f*Dl:]
		if f > 0 {
			prev := l[(f-1)*Dl:]
			ang += float64(m.unnorm(prev[0], 5) / mbFPS)
			px += float64(m.unnorm(prev[1], 6) / mbFPS)
			pz += float64(m.unnorm(prev[2], 7) / mbFPS)
		}
		a := float32(ang)
		qw, qy := float32(math.Cos(float64(a/2))), float32(math.Sin(float64(a/2)))
		h := mbAtan2(qy, qw) * 2
		g := out[f*Dg:]
		g[0], g[1], g[2] = float32(px), m.unnorm(x[3], 8), float32(pz)
		g[3], g[4] = float32(math.Cos(float64(h))), float32(math.Sin(float64(h)))
		for i := range B {
			g[5+i] = m.unnorm(x[4+i], 9+i)
		}
	}
	return out
}

// heightCorrection is SOMA's final_root_pred_mode
// from_height_constraint_violation: when the decoded root misses the
// targets' height by more than 5 cm and the root network's path is closer,
// the root path replaces the decoded root.
func (m *MotionBricks) heightCorrection(motion, rootVals, gN []float32, hasG [mbSlots]bool, ntok int) {
	const F = mbFrames
	Dg := m.MotionDim()
	var errPose, errRoot, n float32
	for i := range F {
		f := (ntok-1)*F + i
		target := m.unnorm(gN[(F+i)*5+1], 1)
		if hasG[F+i] {
			errPose += float32(math.Abs(float64(motion[f*Dg+1] - target)))
			errRoot += float32(math.Abs(float64(m.unnorm(rootVals[f*5+1], 1) - target)))
			n++
		}
	}
	errPose, errRoot = errPose/n, errRoot/n // NaN without target roots: no replacement
	if !(errRoot < errPose && errPose > 0.05) {
		return
	}
	T := len(rootVals) / 5
	for f := range T {
		for c := range 5 {
			motion[f*Dg+c] = m.unnorm(rootVals[f*5+c], c)
		}
	}
}

// PredictSOMA runs Predict for the SOMA rig: the input rotations move from
// the capture T pose to the networks' standard one and the output rotations
// back (BatchedSOMA).
func (m *MotionBricks) PredictSOMA(in MotionBricksInputs) (*MotionBricksResult, error) {
	if m.Cfg.Rig != "soma" {
		return nil, fmt.Errorf("motionbricks: PredictSOMA on a %s model", m.Cfg.Rig)
	}
	P := m.PoseDim()
	ro := (m.J - 1) * 3
	if len(in.LocalPoses) != mbSlots*P {
		return nil, fmt.Errorf("motionbricks: local poses of %d values, want 8·%d", len(in.LocalPoses), P)
	}
	lp := append([]float32(nil), in.LocalPoses...)
	for t := range mbSlots {
		for j := range m.J {
			mbRetarget(lp[t*P+ro+j*6:t*P+ro+j*6+6], mbSomaCaptureOffsets[j*9:], mbSomaStandardOffsets[j*9:])
		}
	}
	in.LocalPoses = lp
	res, err := m.Predict(in)
	if err != nil {
		return nil, err
	}
	Dg := m.MotionDim()
	for f := range len(res.Motion) / Dg {
		for j := range m.J {
			o := f*Dg + 5 + ro + j*6
			mbRetarget(res.Motion[o:o+6], mbSomaStandardOffsets[j*9:], mbSomaCaptureOffsets[j*9:])
		}
	}
	return res, nil
}

// mbSixToMat turns a 6D rotation (two vectors) into a row-major matrix whose
// columns are x = a/|a|, y = z × x, z = (x × b)/|x × b|.
func mbSixToMat(v []float32) [9]float64 {
	a := [3]float64{float64(v[0]), float64(v[1]), float64(v[2])}
	b := [3]float64{float64(v[3]), float64(v[4]), float64(v[5])}
	x := mbNormalize(a)
	z := mbNormalize(mbCross(x, b))
	y := mbCross(z, x)
	return [9]float64{x[0], y[0], z[0], x[1], y[1], z[1], x[2], y[2], z[2]}
}

func mbCross(a, b [3]float64) [3]float64 {
	return [3]float64{a[1]*b[2] - a[2]*b[1], a[2]*b[0] - a[0]*b[2], a[0]*b[1] - a[1]*b[0]}
}

func mbNormalize(a [3]float64) [3]float64 {
	n := math.Sqrt(a[0]*a[0] + a[1]*a[1] + a[2]*a[2])
	return [3]float64{a[0] / n, a[1] / n, a[2] / n}
}

// mbMul3 multiplies row-major 3x3 matrices.
func mbMul3(a, b [9]float64) [9]float64 {
	var c [9]float64
	for i := range 3 {
		for j := range 3 {
			c[i*3+j] = a[i*3]*b[j] + a[i*3+1]*b[3+j] + a[i*3+2]*b[6+j]
		}
	}
	return c
}

func mbT3(a [9]float64) [9]float64 {
	return [9]float64{a[0], a[3], a[6], a[1], a[4], a[7], a[2], a[5], a[8]}
}

func mbMat32(v []float32) [9]float64 {
	var m [9]float64
	for i := range 9 {
		m[i] = float64(v[i])
	}
	return m
}

// mbRetarget rewrites a 6D rotation R as R·from·toᵀ.
func mbRetarget(six []float32, from, to []float32) {
	r := mbMul3(mbMul3(mbSixToMat(six), mbMat32(from)), mbT3(mbMat32(to)))
	for i := range 3 {
		six[i] = float32(r[i*3])
		six[3+i] = float32(r[i*3+1])
	}
}
