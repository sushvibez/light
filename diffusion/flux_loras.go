package diffusion

import (
	"fmt"
	"path/filepath"

	"github.com/sushvibez/light/models"
)

// loraTransformer is a Flux-family transformer that takes LoRAs as a side
// path (models.FluxTransformer, models.Flux2Transformer).
type loraTransformer interface {
	ApplyLoRA(ad *models.FluxLoRA, strength float32) error
	ClearLoRAs()
}

// SetLoras replaces the transformer's LoRAs with ls (none: the base
// model), without reloading it: a resident transformer drops its adapters
// and takes the new ones (a streamed one rebuilds its blocks with them);
// one loaded per image takes them at its next load. Files already parsed
// are reused. On an error the previous LoRAs stay. The text encoder is
// untouched (a LoRA file's text-encoder part is skipped), so the prompt
// embedding cache stays valid.
func (p *Flux) SetLoras(ls []FluxLoRA) error {
	var tr loraTransformer
	if p.Transformer != nil {
		tr = p.Transformer
	}
	ads, err := swapLoras(tr, p.opts.Loras, p.loras, ls, models.LoadFluxLoRA)
	if err != nil {
		return err
	}
	p.opts.Loras, p.loras = append([]FluxLoRA(nil), ls...), ads
	return nil
}

// SetLoras is Flux.SetLoras for FLUX.2.
func (p *Flux2) SetLoras(ls []FluxLoRA) error {
	var tr loraTransformer
	if p.Transformer != nil {
		tr = p.Transformer
	}
	ads, err := swapLoras(tr, p.opts.Loras, p.loras, ls, models.LoadFlux2LoRA)
	if err != nil {
		return err
	}
	p.opts.Loras, p.loras = append([]FluxLoRA(nil), ls...), ads
	return nil
}

// swapLoras parses ls (reusing old's parsed adapters oldAds by path) and,
// when tr is loaded, moves it from old to ls; on an error it puts old back.
func swapLoras(tr loraTransformer, old []FluxLoRA, oldAds []*models.FluxLoRA, ls []FluxLoRA, load func(string) (*models.FluxLoRA, error)) ([]*models.FluxLoRA, error) {
	ads := make([]*models.FluxLoRA, len(ls))
	for i, l := range ls {
		for j, o := range old {
			if j < len(oldAds) && o.Path == l.Path {
				ads[i] = oldAds[j]
				break
			}
		}
		if ads[i] == nil {
			ad, err := load(l.Path)
			if err != nil {
				return nil, fmt.Errorf("lora %s: %w", filepath.Base(l.Path), err)
			}
			ads[i] = ad
		}
	}
	if tr == nil {
		return ads, nil
	}
	apply := func(ls []FluxLoRA, ads []*models.FluxLoRA) error {
		tr.ClearLoRAs()
		for i, l := range ls {
			if i >= len(ads) {
				break
			}
			if err := tr.ApplyLoRA(ads[i], l.Scale); err != nil {
				return fmt.Errorf("lora %s: %w", filepath.Base(l.Path), err)
			}
		}
		return nil
	}
	if err := apply(ls, ads); err != nil {
		if rerr := apply(old, oldAds); rerr != nil {
			return nil, fmt.Errorf("%w (restoring the previous LoRAs: %v)", err, rerr)
		}
		return nil, err
	}
	return ads, nil
}

// applyLoadedLoras applies ls to a freshly loaded transformer, parsing
// each file once (ads caches the parsed adapters by position).
func applyLoadedLoras(tr loraTransformer, ls []FluxLoRA, ads *[]*models.FluxLoRA, load func(string) (*models.FluxLoRA, error)) error {
	for i, l := range ls {
		if len(*ads) <= i {
			ad, err := load(l.Path)
			if err != nil {
				return fmt.Errorf("lora %s: %w", filepath.Base(l.Path), err)
			}
			*ads = append(*ads, ad)
		}
		if err := tr.ApplyLoRA((*ads)[i], l.Scale); err != nil {
			return fmt.Errorf("lora %s: %w", filepath.Base(l.Path), err)
		}
	}
	return nil
}

// SetLoras is Flux.SetLoras for Z-Image.
func (p *ZImage) SetLoras(ls []FluxLoRA) error {
	var tr loraTransformer
	if p.Transformer != nil {
		tr = p.Transformer
	}
	ads, err := swapLoras(tr, p.opts.Loras, p.loras, ls, models.LoadZImageLoRA)
	if err != nil {
		return err
	}
	p.opts.Loras, p.loras = append([]FluxLoRA(nil), ls...), ads
	return nil
}

// SetLoras is Flux.SetLoras for FLUX 3.
func (p *Flux3) SetLoras(ls []FluxLoRA) error {
	var tr loraTransformer
	if p.Transformer != nil {
		tr = p.Transformer
	}
	ads, err := swapLoras(tr, p.opts.Loras, p.loras, ls, models.LoadFlux3LoRA)
	if err != nil {
		return err
	}
	p.opts.Loras, p.loras = append([]FluxLoRA(nil), ls...), ads
	return nil
}

// SetLoras is Flux.SetLoras for Qwen-Image 2.1.
func (p *QwenImage21) SetLoras(ls []FluxLoRA) error {
	var tr loraTransformer
	if p.Transformer != nil {
		tr = p.Transformer
	}
	ads, err := swapLoras(tr, p.opts.Loras, p.loras, ls, models.LoadQwenImage21LoRA)
	if err != nil {
		return err
	}
	p.opts.Loras, p.loras = append([]FluxLoRA(nil), ls...), ads
	return nil
}
