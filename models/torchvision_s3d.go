package models

import (
	"fmt"

	"github.com/sushvibez/light/ops"
	"github.com/sushvibez/light/tensor"
)

// Torchvision's S3D (torchvision.models.video.s3d): separable 3-D
// convolutions ((1, k, k) then (k, 1, 1)) and SepInceptionBlock3D, BatchNorm
// eps 1e-3, a (2, 7, 7) average pool and a 1 x 1 x 1 classifier conv
// averaged over what is left. Widths come from the weights.

func init() {
	tvVideoArchs["s3d"] = buildTVS3D
	tvVideoWeightsTable = append(tvVideoWeightsTable, TVVideoWeights{Arch: "s3d", Name: "KINETICS400_V1",
		URL:       "https://download.pytorch.org/models/s3d-d76dad2f.pth",
		Transform: TVVideoTransform{Crop: [2]int{224, 224}, Resize: [2]int{256, 256}, Mean: tvKineticsMean, Std: tvKineticsStd},
		Acc1:      68.368, Params: 8320048, Default: true})
}

// tvSepConv is TemporalSeparableConv: (1, k, k) conv + BN + ReLU, then
// (k, 1, 1) conv + BN + ReLU.
type tvSepConv struct{ S, T *tvConv3 }

func (l *tvLoader) sepConv(p string, s int) *tvSepConv {
	return &tvSepConv{S: l.conv3(p+".0.0", p+".0.1", s, 1e-3), T: l.conv3(p+".1.0", p+".1.1", s, 1e-3)}
}

func (c *tvSepConv) forward(o *iop, x *tensor.Tensor) *tensor.Tensor {
	x = o.un(ops.Relu, c.S.forward(o, x))
	return o.un(ops.Relu, c.T.forward(o, x))
}

// tvSepInception is SepInceptionBlock3D: four branches concatenated.
type tvSepInception struct {
	B0, B1a, B2a, B3 *tvConv3
	B1b, B2b         *tvSepConv
}

// tvS3DStage is one entry of S3D.features: a MaxPool3d (pool: kernel,
// stride, padding), a Conv3dNormActivation, a TemporalSeparableConv or an
// inception block.
type tvS3DStage struct {
	pool *[3][3]int
	conv *tvConv3
	sep  *tvSepConv
	inc  *tvSepInception
}

type tvS3D struct {
	Stages []tvS3DStage
	Cls    *tvConv3
}

func buildTVS3D(l *tvLoader, _ string, _ TVOptions) (tvNet, error) {
	const eps = 1e-3
	m := &tvS3D{}
	pools := map[int][3][3]int{
		1: {{1, 3, 3}, {1, 2, 2}, {0, 1, 1}}, 4: {{1, 3, 3}, {1, 2, 2}, {0, 1, 1}},
		7: {{3, 3, 3}, {2, 2, 2}, {1, 1, 1}}, 13: {{2, 2, 2}, {2, 2, 2}, {0, 0, 0}},
	}
	for i := range 16 {
		p := fmt.Sprintf("features.%d", i)
		var st tvS3DStage
		if pl, ok := pools[i]; ok {
			st.pool = &pl
		} else {
			switch i {
			case 0:
				st.sep = l.sepConv(p, 2)
			case 2:
				st.conv = l.conv3(p+".0", p+".1", 1, eps)
			case 3:
				st.sep = l.sepConv(p, 1)
			default:
				st.inc = &tvSepInception{
					B0:  l.conv3(p+".branch0.0", p+".branch0.1", 1, eps),
					B1a: l.conv3(p+".branch1.0.0", p+".branch1.0.1", 1, eps), B1b: l.sepConv(p+".branch1.1", 1),
					B2a: l.conv3(p+".branch2.0.0", p+".branch2.0.1", 1, eps), B2b: l.sepConv(p+".branch2.1", 1),
					B3: l.conv3(p+".branch3.1.0", p+".branch3.1.1", 1, eps),
				}
			}
		}
		if l.err != nil {
			return nil, l.err
		}
		m.Stages = append(m.Stages, st)
	}
	m.Cls = l.conv3("classifier.1", "", 1, 0)
	return m, l.err
}

func (m *tvS3D) forward(o *iop, x *tensor.Tensor) *tensor.Tensor {
	relu := func(c *tvConv3, x *tensor.Tensor) *tensor.Tensor { return o.un(ops.Relu, c.forward(o, x)) }
	for _, st := range m.Stages {
		switch {
		case st.pool != nil:
			x = tvMaxPool3d(o, x, st.pool[0], st.pool[1], st.pool[2])
		case st.sep != nil:
			x = st.sep.forward(o, x)
		case st.conv != nil:
			x = relu(st.conv, x)
		default:
			b := st.inc
			x0 := relu(b.B0, x)
			x1 := b.B1b.forward(o, relu(b.B1a, x))
			x2 := b.B2b.forward(o, relu(b.B2a, x))
			x3 := relu(b.B3, tvMaxPool3d(o, x, [3]int{3, 3, 3}, [3]int{1, 1, 1}, [3]int{1, 1, 1}))
			x = o.cat(1, x0, x1, x2, x3)
		}
	}
	if o.err != nil {
		return nil
	}
	// AvgPool3d((2, 7, 7), stride 1), the 1 x 1 x 1 classifier conv, mean
	// over (T, H, W): the conv is affine, so it runs on the mean.
	B, C, T, H, W := x.Dim(0), x.Dim(1), x.Dim(2), x.Dim(3), x.Dim(4)
	if T < 2 || H < 7 || W < 7 {
		o.err = fmt.Errorf("s3d: features %dx%dx%d are smaller than the (2, 7, 7) average pool (clip too short or small)", T, H, W)
		return nil
	}
	y := o.reshape(x, B, C*T, H, W)
	y = o.do(func() (*tensor.Tensor, error) { return ops.AvgPool2d(y, [2]int{7, 7}, [2]int{1, 1}, [2]int{0, 0}) })
	if o.err != nil {
		return nil
	}
	H, W = y.Dim(2), y.Dim(3)
	y = o.reshape(y, B*C, 1, T, H*W)
	y = o.do(func() (*tensor.Tensor, error) { return ops.AvgPool2d(y, [2]int{2, 1}, [2]int{1, 1}, [2]int{0, 0}) })
	if o.err != nil {
		return nil
	}
	y = o.reshape(y, B, C, y.Dim(2), H, W)
	g := o.reshape(tvGAP3(o, y), B, C, 1, 1, 1)
	z := m.Cls.forward(o, g)
	if o.err != nil {
		return nil
	}
	return o.reshape(z, B, z.Dim(1))
}
