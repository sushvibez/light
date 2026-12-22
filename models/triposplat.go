package models

import (
	"math/bits"
	"strings"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/tensor"
)

// TripoSplat (VAST-AI-Research/TripoSplat, weights VAST-AI/TripoSplat, MIT):
// one image to 3D Gaussians. Its networks are the ones Idol runs (same
// classes in upstream's model.py: LatentSeqMMFlowModel, the octree decoder,
// ElasticGaussianFixedlenDecoder), with different weights and packaging:
//
//	diffusion_models/triposplat_fp16.safetensors   the flow model (FP16, no
//	                                               pos_pe: upstream draws it
//	                                               from a scrambled Sobol
//	                                               engine, TripoSplatSobol)
//	vae/triposplat_vae_decoder_fp16.safetensors    octree.* and gs.* decoders
//	clip_vision/dino_v3_vit_h.safetensors          DINOv3 ViT-H+/16 (BF16)
//	vae/flux2-vae.safetensors                      the FLUX.2 autoencoder
//	background_removal/birefnet.safetensors        BiRefNet
//
// The constructor arguments are fixed in upstream's triposplat.py
// (FLOW_MODEL_ARGS, OCTREE_DECODER_ARGS, GS_DECODER_ARGS); TripoSplatConfig
// holds them.

// TripoSplatConfig returns the released model's configuration in Idol's
// form: image size 1024, octree depth 8, 32 Gaussians per anchor.
func TripoSplatConfig() *IdolConfig {
	c := &IdolConfig{ImageSize: 1024, MaxVoxelLevel: 8}
	c.Denoiser.Args = IdolDenoiserArgs{QTokenLength: 8192, InChannels: 16, CamChannels: 5, ModelChannels: 1024,
		CondChannels: 1280, Cond2Channels: 128, NumBlocks: 24, NumRefinerBlocks: 2, NumHeads: 16, MLPRatio: 4}
	c.Decoder.Args = IdolDecoderArgs{ModelChannels: 1024, CondChannels: 16, NumBlocks: 4, NumHeads: 16, MLPRatio: 4}
	gs := IdolDecoderArgs{InChannels: 3, ModelChannels: 1024, CondChannels: 16, NumBlocks: 16, NumHeads: 16, MLPRatio: 4}
	r := &gs.Representation
	r.NumGaussians = 32
	r.LR = map[string]float64{"_xyz": 1, "_features_dc": 1, "_opacity": 1, "_scaling": 1, "_rotation": 0.1}
	r.PerturbeSize, r.FilterKernelSize, r.ScalingBias, r.OpacityBias = 1.5, 0.0009, 0.004, 0.1
	c.DecoderGS.Args = gs
	return c
}

// TripoSplatDINOv3 is the DINOv3 ViT-H+/16 configuration of
// dino_v3_vit_h.safetensors (upstream's DinoV3ViT defaults).
var TripoSplatDINOv3 = DINOv3Config{HiddenSize: 1280, NumLayers: 32, NumHeads: 20, IntermediateSize: 5120,
	HiddenAct: "silu", LayerNormEps: 1e-5, PatchSize: 16, NumRegisterTokens: 4, RopeTheta: 100, UseGatedMLP: true}

// TripoSplatVAEBNEps is the latent BatchNorm's eps in TripoSplat's
// Flux2VAEEncoder (BatchNorm1d's 1e-5; diffusers' FLUX.2 config says 1e-4).
const TripoSplatVAEBNEps = 1e-5

// LoadTripoSplat loads the flow model and the octree / Gaussian decoders
// (the released files, or tiny ones of the same layout) for cfg onto dev.
// Under nn.WithWeightStorage16 the linears keep 16-bit weights.
func LoadTripoSplat(flowPath, decoderPath string, cfg *IdolConfig, dev device.Device) (*Idol, error) {
	m := &Idol{Cfg: cfg}
	l, err := newIdolLoader(flowPath)
	if err != nil {
		return nil, err
	}
	l.dev = dev
	if m.Denoiser, err = loadIdolDenoiserFrom(l, cfg.Denoiser.Args, TripoSplatSobol(cfg.Denoiser.Args.QTokenLength)); err != nil {
		return nil, err
	}
	if l, err = newIdolLoader(decoderPath); err != nil {
		return nil, err
	}
	l.dev = dev
	if m.Octree, err = loadIdolOctreeFrom(l.prefixed("octree."), cfg.Decoder.Args); err != nil {
		return nil, err
	}
	if m.Gaussian, err = loadIdolGaussianFrom(l.prefixed("gs."), cfg.DecoderGS.Args); err != nil {
		return nil, err
	}
	return m, nil
}

// prefixed returns a loader over the tensors named prefix + name, as name.
func (l *idolLoader) prefixed(prefix string) *idolLoader {
	hf := map[string]*tensor.Tensor{}
	for k, v := range l.hf {
		if rest, ok := strings.CutPrefix(k, prefix); ok {
			hf[rest] = v
		}
	}
	return &idolLoader{hf: hf, dev: l.dev, fp8Block: l.fp8Block}
}

// The state of torch.quasirandom.SobolEngine(dimension=3, scramble=True,
// seed=123) after scrambling: the direction numbers (30 bits per dimension)
// and the digital shift, read from torch 2.15 (TestTripoSplatSobol checks
// the resulting draw against torch's).
var (
	tripoSobolState = [3][30]int64{
		{881784071, 432322164, 158602359, 132908316, 46523641, 19268227, 13621687, 5109695, 3566457, 1153818, 662889, 305300, 221947, 81210, 65415, 30030, 14972, 4870, 3691, 1962, 826, 318, 176, 112, 57, 24, 13, 5, 3, 1},
		{720611329, 1052949533, 556160749, 827032918, 672277382, 1036040556, 595239289, 848616780, 718482005, 1056198859, 554696051, 829614104, 674287209, 1039508017, 592574192, 850306982, 720607500, 1052939024, 556165420, 827040374, 672272610, 1036031423, 595237994, 848623949, 718478178, 1056210925, 554680962, 829607711, 674299188, 1039503051},
		{853573731, 711412213, 293788962, 880084048, 540041995, 477776231, 810737800, 722525734, 318405134, 909074104, 566718585, 525026526, 854880649, 709568619, 297605658, 879283920, 538627383, 474495152, 809876247, 725512297, 314847574, 909213153, 569364175, 527973973, 853582727, 711415092, 293792104, 880093894, 540047248, 477788737},
	}
	tripoSobolShift = [3]int64{96906626, 623962702, 437811466}
)

// TripoSplatSobol is the flow model's pos_pe: the first n points (n × 3) of
// SobolEngine(3, scramble=True, seed=123).draw(n) — the shift, then the
// Gray-code walk XOR-ing the direction number of each index's lowest zero
// bit, scaled by 2⁻³⁰.
func TripoSplatSobol(n int) []float32 {
	q := tripoSobolShift
	out := make([]float32, 3*n)
	for i := range n {
		if i > 0 {
			l := bits.TrailingZeros(^uint(i - 1))
			for d := range q {
				q[d] ^= tripoSobolState[d][l]
			}
		}
		for d := range q {
			out[3*i+d] = float32(float64(q[d]) * 0x1p-30)
		}
	}
	return out
}
