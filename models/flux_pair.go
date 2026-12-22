package models

import (
	"fmt"
	"os"
	"strings"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/nn"
	"github.com/sushvibez/light/ops"
	"github.com/sushvibez/light/safetensors"
	"github.com/sushvibez/light/tensor"
)

// OmniTry (Kunbyte/OmniTry) runs FLUX.1 Fill as a pair: the person and the
// garment (on a white canvas the person's size) go through the transformer
// side by side, each with its own LoRA (vtryon_lora for the person,
// garment_lora for the garment), and in every attention the person's
// queries also see the garment's image keys and values (its text tokens
// left out); the garment attends only to itself. Both rows are denoised;
// the person's is the result.

// FluxPairLoRA is OmniTry's two-adapter file: Person and Garment.
type FluxPairLoRA struct {
	Person, Garment *FluxLoRA
}

// LoadFluxPairLoRA reads an OmniTry LoRA (keys
// "<module>.lora_A.vtryon_lora.weight" and ".garment_lora.").
func LoadFluxPairLoRA(path string) (*FluxPairLoRA, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	defer f.Close()
	ts, _, err := safetensors.Load(f, device.CPU())
	if err != nil {
		return nil, fmt.Errorf("lora %s: %w", path, err)
	}
	return ParseFluxPairLoRA(ts)
}

// ParseFluxPairLoRA splits an OmniTry state dict into its two adapters.
func ParseFluxPairLoRA(ts map[string]*tensor.Tensor) (*FluxPairLoRA, error) {
	part := map[string]map[string]*tensor.Tensor{"vtryon_lora": {}, "garment_lora": {}}
	for k, t := range ts {
		found := false
		for name, m := range part {
			if s := "." + name + "."; strings.Contains(k, s) {
				m[strings.Replace(k, s, ".", 1)] = t
				found = true
			}
		}
		if !found {
			return nil, fmt.Errorf("omnitry lora: %s is neither vtryon_lora nor garment_lora", k)
		}
	}
	var p FluxPairLoRA
	var err error
	if len(part["vtryon_lora"]) == 0 || len(part["garment_lora"]) == 0 {
		return nil, fmt.Errorf("omnitry lora: want both vtryon_lora and garment_lora keys")
	}
	if p.Person, err = ParseFluxLoRA(part["vtryon_lora"]); err != nil {
		return nil, err
	}
	if p.Garment, err = ParseFluxLoRA(part["garment_lora"]); err != nil {
		return nil, err
	}
	return &p, nil
}

// fluxPair is an attached pair: the two adapters' side paths by module
// name ([0] person, [1] garment), and the garment's rotated image keys and
// values handed to the person in the same attention.
type fluxPair struct {
	loras map[string][2]*nn.LoRA
	mode  int // 0 off, pairRecord (the garment), pairExtend (the person)
	St    int // text tokens in front of the image tokens
	k, v  *tensor.Tensor
}

const (
	pairRecord = 1
	pairExtend = 2
)

// SetPairLoRA attaches OmniTry's adapters for ForwardPair (nil detaches).
// Not with ApplyLoRA adapters.
func (m *FluxTransformer) SetPairLoRA(p *FluxPairLoRA) error {
	if p == nil {
		m.pair = nil
		return nil
	}
	if m.stream != nil && len(m.stream.loras) > 0 {
		return fmt.Errorf("flux: a try-on pair does not mix with other LoRAs")
	}
	names := map[string]bool{}
	for n := range m.topLinears() {
		names[n] = true
	}
	for i := range m.Cfg.NumLayers {
		for n := range (&fluxDoubleBlock{}).linears(i) {
			names[n] = true
		}
	}
	for i := range m.Cfg.NumSingleLayers {
		for n := range (&fluxSingleBlock{}).linears(i) {
			names[n] = true
		}
	}
	dev := m.XEmbed.W.Device()
	ls := map[string][2]*nn.LoRA{}
	for s, ad := range []*FluxLoRA{p.Person, p.Garment} {
		if err := ad.missingIn(func(n string) bool { return names[n] }, fmt.Sprintf("%d double, %d single blocks", m.Cfg.NumLayers, m.Cfg.NumSingleLayers)); err != nil {
			return err
		}
		for n, mod := range ad.Modules {
			scale := 1.0
			if mod.Alpha != 0 {
				scale = mod.Alpha / float64(mod.A.Dim(0))
			}
			l, err := nn.NewLoRA(mod.A, mod.B, scale, dev)
			if err != nil {
				return fmt.Errorf("lora: %s: %w", n, err)
			}
			pr := ls[n]
			pr[s] = l
			ls[n] = pr
		}
	}
	m.pair = &fluxPair{loras: ls}
	return nil
}

// use puts side s's adapters on lins (checking their sizes).
func (p *fluxPair) use(lins map[string]*nn.Linear, s int) error {
	for n, l := range lins {
		if l == nil {
			continue
		}
		ad := p.loras[n][s]
		if ad != nil {
			in, out := ad.AT.Dim(0), ad.BT.Dim(1)
			if in != l.InFeatures() || out != l.OutFeatures() {
				return fmt.Errorf("lora: %s: (%d → %d) for a (%d → %d) layer", n, in, out, l.InFeatures(), l.OutFeatures())
			}
		}
		l.LoRA = ad
	}
	return nil
}

// attendPair is attendOpt with the pair's sharing: the garment's image
// keys and values (after RoPE) are kept, and the person's attention
// appends them.
func (m *FluxTransformer) attendPair(q, k, v, cos, sin *tensor.Tensor, bf16 bool) (*tensor.Tensor, error) {
	p := m.pair
	if p == nil || p.mode == 0 {
		return attendOpt(q, k, v, cos, sin, bf16)
	}
	var err error
	if q, err = applyFluxRoPE(q, cos, sin); err != nil {
		return nil, err
	}
	if k, err = applyFluxRoPE(k, cos, sin); err != nil {
		return nil, err
	}
	switch p.mode {
	case pairRecord:
		if p.k, err = k.Narrow(1, p.St, k.Dim(1)-p.St); err != nil {
			return nil, err
		}
		if p.v, err = v.Narrow(1, p.St, v.Dim(1)-p.St); err != nil {
			return nil, err
		}
	case pairExtend:
		if p.k == nil {
			return nil, fmt.Errorf("flux pair: the garment did not run first")
		}
		if k, err = ops.Concat([]*tensor.Tensor{k, p.k}, 1); err != nil {
			return nil, err
		}
		if v, err = ops.Concat([]*tensor.Tensor{v, p.v}, 1); err != nil {
			return nil, err
		}
		p.k, p.v = nil, nil
	}
	return attendRotated(q, k, v, bf16)
}

// shiftPairIDs gives the garment row OmniTry's positions: axis 0 is 1 for
// its text and image tokens, and its image columns move right by the
// largest column id (FluxTransformer2DModel.forward's "shift pos id", row
// b = 1), so RoPE places the garment beside the person.
func shiftPairIDs(in FluxInputs, axes int) (FluxInputs, error) {
	if axes != 3 || len(in.ImgIDs)%3 != 0 || len(in.TxtIDs)%3 != 0 {
		return in, fmt.Errorf("flux pair: want 3 position axes (frame, row, column)")
	}
	maxW := float32(0)
	for i := 2; i < len(in.ImgIDs); i += 3 {
		maxW = max(maxW, in.ImgIDs[i])
	}
	img := append([]float32(nil), in.ImgIDs...)
	for i := 0; i < len(img); i += 3 {
		img[i] = 1
		img[i+2] += maxW
	}
	txt := append([]float32(nil), in.TxtIDs...)
	for i := 0; i < len(txt); i += 3 {
		txt[i] = 1
	}
	in.ImgIDs, in.TxtIDs = img, txt
	return in, nil
}

// pairState is one row's activations through ForwardPair.
type pairState struct {
	in                         FluxInputs
	x, ctx, h, stemb, cos, sin *tensor.Tensor
}

// ForwardPair is OmniTry's transformer pass: the velocities of the person
// and the garment rows (SetPairLoRA first). Both rows need the same text
// length and take the same position ids (the garment's are shifted here);
// block by block the garment runs first, then the person with the
// garment's image keys and values.
func (m *FluxTransformer) ForwardPair(person, garment FluxInputs) (*tensor.Tensor, *tensor.Tensor, error) {
	p := m.pair
	if p == nil {
		return nil, nil, fmt.Errorf("flux: ForwardPair without SetPairLoRA")
	}
	if person.Text.Dim(1) != garment.Text.Dim(1) {
		return nil, nil, fmt.Errorf("flux pair: text lengths %d and %d", person.Text.Dim(1), garment.Text.Dim(1))
	}
	if person.IPTokens != nil || garment.IPTokens != nil || person.ControlDouble != nil || person.ControlSingle != nil {
		return nil, nil, fmt.Errorf("flux pair: no IP-Adapter or ControlNet")
	}
	defer func() {
		p.mode, p.k, p.v = 0, nil, nil
		clearLoRAs(m.topLinears())
	}()
	p.St = person.Text.Dim(1)
	var err error
	if garment, err = shiftPairIDs(garment, len(m.Cfg.AxesDims)); err != nil {
		return nil, nil, err
	}
	rows := [2]*pairState{{in: person}, {in: garment}}
	for s, r := range rows {
		if err := p.use(m.topLinears(), s); err != nil {
			return nil, nil, err
		}
		var err error
		if r.x, r.ctx, r.stemb, r.cos, r.sin, err = m.embedInputs(r.in); err != nil {
			return nil, nil, err
		}
	}
	// garment (1, recording) then person (0, extending)
	order := [2]struct{ s, mode int }{{1, pairRecord}, {0, pairExtend}}
	double := func(i int, b *fluxDoubleBlock) error {
		for _, o := range order {
			if err := p.use(b.linears(i), o.s); err != nil {
				return err
			}
			p.mode = o.mode
			r := rows[o.s]
			var err error
			if r.x, r.ctx, err = m.doubleBlock(b, i, r.x, r.ctx, r.stemb, r.cos, r.sin, nil); err != nil {
				return fmt.Errorf("flux: double block %d: %w", i, err)
			}
		}
		clearLoRAs(b.linears(i))
		return nil
	}
	single := func(i int, b *fluxSingleBlock) error {
		for _, o := range order {
			if err := p.use(b.linears(i), o.s); err != nil {
				return err
			}
			p.mode = o.mode
			r := rows[o.s]
			var err error
			if r.h, err = m.singleBlock(b, r.h, r.stemb, r.cos, r.sin); err != nil {
				return fmt.Errorf("flux: single block %d: %w", i, err)
			}
		}
		clearLoRAs(b.linears(i))
		return nil
	}
	if m.stream != nil {
		err = m.stream.double.Each(seq(m.Cfg.NumLayers), double)
	} else {
		for i, b := range m.Double {
			if err = double(i, b); err != nil {
				break
			}
		}
	}
	if err != nil {
		return nil, nil, err
	}
	for _, r := range rows {
		if r.h, err = ops.Concat([]*tensor.Tensor{r.ctx, r.x}, 1); err != nil {
			return nil, nil, err
		}
	}
	if m.stream != nil {
		err = m.stream.single.Each(seq(m.Cfg.NumSingleLayers), single)
	} else {
		for i, b := range m.Single {
			if err = single(i, b); err != nil {
				break
			}
		}
	}
	if err != nil {
		return nil, nil, err
	}
	p.mode = 0
	var out [2]*tensor.Tensor
	for s, r := range rows {
		if err := p.use(m.topLinears(), s); err != nil {
			return nil, nil, err
		}
		if out[s], err = m.finishOutput(r.h, p.St, r.stemb); err != nil {
			return nil, nil, err
		}
	}
	return out[0], out[1], nil
}
