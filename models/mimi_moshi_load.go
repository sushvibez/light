package models

import (
	"fmt"
	"strconv"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/tensor"
)

// LoadMimiMoshi loads a Mimi checkpoint saved under the `moshi` package's
// own names (MimiModel.state_dict(): encoder.model.N.conv.conv.weight,
// encoder_transformer.transformer.layers.N.self_attn.in_proj_weight,
// quantizer.rvq_first.vq.layers.N._codebook.embedding_sum, ...), the file
// Kyutai ships next to its LMs (mimi-pytorch-e351c8d8@125.safetensors in
// kyutai/stt-*, kyutai/moshiko-pytorch-*). cfg gives the shapes
// (DefaultMimiConfig for every release so far).
//
// The fused attention projection is split into q, k and v, and the rows of
// q and k are reordered within each head from moshi's interleaved RoPE pairs
// (2i, 2i+1) to the rotate-half pairs (i, i+headDim/2) this Mimi applies,
// as transformers' Mimi conversion does: q·k is unchanged.
func LoadMimiMoshi(path string, cfg MimiConfig, dev device.Device) (*Mimi, error) {
	idx, err := openSafetensorsIndex([]string{path})
	if err != nil {
		return nil, err
	}
	defer idx.Close()
	m, err := NewMimi(cfg, dev)
	if err != nil {
		return nil, err
	}
	cp := func(dst *tensor.Tensor, name string) error { return idx.copyInto(dst, name) }
	conv := func(c *mimiConv, name string) error {
		if err := cp(c.W, name+".conv.conv.weight"); err != nil {
			return err
		}
		if c.B != nil {
			return cp(c.B, name+".conv.conv.bias")
		}
		return nil
	}
	seanet := func(prefix string, ls []*mimiSeanetLayer) error {
		for i, l := range ls {
			p := prefix + ".model." + strconv.Itoa(i)
			switch {
			case l.conv != nil:
				if err := conv(l.conv, p); err != nil {
					return err
				}
			case l.convT != nil:
				if err := cp(l.convT.W, p+".convtr.convtr.weight"); err != nil {
					return err
				}
				if l.convT.B != nil {
					if err := cp(l.convT.B, p+".convtr.convtr.bias"); err != nil {
						return err
					}
				}
			case l.resnet != nil:
				if err := conv(l.resnet.Conv1, p+".block.1"); err != nil {
					return err
				}
				if err := conv(l.resnet.Conv2, p+".block.3"); err != nil {
					return err
				}
			}
		}
		return nil
	}
	tf := func(prefix string, t *mimiTransformer) error {
		for i, l := range t.Layers {
			p := prefix + ".transformer.layers." + strconv.Itoa(i) + "."
			for _, pr := range []struct {
				dst  *tensor.Tensor
				name string
			}{
				{l.InNorm.Gamma, "norm1.weight"}, {l.InNorm.Beta, "norm1.bias"},
				{l.PostAttnNorm.Gamma, "norm2.weight"}, {l.PostAttnNorm.Beta, "norm2.bias"},
				{l.OProj.W, "self_attn.out_proj.weight"},
				{l.FC1.W, "linear1.weight"}, {l.FC2.W, "linear2.weight"},
				{l.AttnScale, "layer_scale_1.scale"}, {l.MLPScale, "layer_scale_2.scale"},
			} {
				if err := cp(pr.dst, p+pr.name); err != nil {
					return err
				}
			}
			if err := loadMoshiQKV(idx, p+"self_attn.in_proj_weight", cfg, [3]*tensor.Tensor{l.QProj.W, l.KProj.W, l.VProj.W}, dev); err != nil {
				return err
			}
		}
		return nil
	}
	rvq := func(prefix string, q *mimiRVQ) error {
		if q.InProj != nil {
			if err := cp(q.InProj, prefix+".input_proj.weight"); err != nil {
				return err
			}
			if err := cp(q.OutProj, prefix+".output_proj.weight"); err != nil {
				return err
			}
		}
		for i, cb := range q.Layers {
			p := prefix + ".vq.layers." + strconv.Itoa(i) + "._codebook."
			if err := cp(cb.EmbedSum, p+"embedding_sum"); err != nil {
				return err
			}
			if err := cp(cb.ClusterUsage, p+"cluster_usage"); err != nil {
				return err
			}
		}
		return nil
	}
	if err := seanet("encoder", m.Encoder); err != nil {
		return nil, err
	}
	if err := tf("encoder_transformer", m.EncoderTF); err != nil {
		return nil, err
	}
	if m.Downsample != nil {
		if err := cp(m.Downsample.W, "downsample.conv.conv.conv.weight"); err != nil {
			return nil, err
		}
		if err := cp(m.Upsample.W, "upsample.convtr.convtr.convtr.weight"); err != nil {
			return nil, err
		}
	}
	if err := rvq("quantizer.rvq_first", m.Semantic); err != nil {
		return nil, err
	}
	if err := rvq("quantizer.rvq_rest", m.Acoustic); err != nil {
		return nil, err
	}
	if err := tf("decoder_transformer", m.DecoderTF); err != nil {
		return nil, err
	}
	if err := seanet("decoder", m.Decoder); err != nil {
		return nil, err
	}
	return m, nil
}

// loadMoshiQKV splits a moshi fused attention projection (3·heads·headDim,
// hidden) into q, k and v, reordering the rows of q and k within each head
// from moshi's interleaved RoPE pairs (2i, 2i+1) to the rotate-half pairs
// (i, i+headDim/2) that ops.RoPE applies, as transformers' conversions do:
// q·k is unchanged.
func loadMoshiQKV(idx *safetensorsIndex, name string, cfg MimiConfig, dsts [3]*tensor.Tensor, dev device.Device) error {
	NH, HD, D := cfg.NumHeads, cfg.HeadDim, cfg.HiddenSize
	inner := NH * HD
	qkv, err := idx.load(name, dtype.F32, device.CPU())
	if err != nil {
		return err
	}
	if qkv.Rank() != 2 || qkv.Dim(0) != 3*inner || qkv.Dim(1) != D {
		return fmt.Errorf("%s: shape %v, want [%d %d]", name, qkv.Shape(), 3*inner, D)
	}
	if qkv, err = qkv.Contiguous(); err != nil {
		return err
	}
	all := tensor.MustSlice[float32](qkv)
	for j, dst := range dsts {
		part := all[j*inner*D : (j+1)*inner*D]
		rows := make([]float32, inner*D)
		for h := range NH {
			for r := range HD {
				src := h*HD + r
				if j < 2 { // q, k: interleaved pair (2i, 2i+1) → (i, i+HD/2)
					if r < HD/2 {
						src = h*HD + 2*r
					} else {
						src = h*HD + 2*(r-HD/2) + 1
					}
				}
				copy(rows[(h*HD+r)*D:(h*HD+r+1)*D], part[src*D:(src+1)*D])
			}
		}
		w, err := tensor.New(rows, []int{inner, D}, dev)
		if err != nil {
			return err
		}
		if err := dst.CopyFrom(w); err != nil {
			return fmt.Errorf("%s: %w", name, err)
		}
	}
	return nil
}
