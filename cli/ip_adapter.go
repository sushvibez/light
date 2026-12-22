package cli

import (
	"fmt"
	"os"
	"path"
	"path/filepath"
	"strings"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/hub"
	"github.com/sushvibez/light/models"
)

// The default adapters: h94/IP-Adapter's for SD 1.5 and SDXL (with their
// CLIP vision encoder folders), XLabs' v2 for FLUX.1 (Apache-2.0; v1 is
// XLabs-AI/flux-ip-adapter) with openai/clip-vit-large-patch14.
const (
	ipAdapterRepo     = "h94/IP-Adapter"
	fluxIPAdapter     = "XLabs-AI/flux-ip-adapter-v2/ip_adapter.safetensors"
	fluxIPEncoderRepo = "openai/clip-vit-large-patch14"
)

// ipFamily is the model family an IP-Adapter is for.
type ipFamily int

const (
	ipSD15 ipFamily = iota
	ipSDXL
	ipFlux
)

// resolveIPAdapter finds the IP-Adapter file and its image encoder folder:
// spec is a local .safetensors file or "org/repo/path/file.safetensors"
// ("" means h94/IP-Adapter's ip-adapter_sd15 / ip-adapter_sdxl, XLabs'
// flux-ip-adapter-v2 for FLUX.1), encoder a local folder or "org/repo/path"
// ("" means the image_encoder folder beside the file; h94's *_vit-h SDXL
// files use models/image_encoder, its ip-adapter_sd15_vit-G
// sdxl_models/image_encoder; XLabs' files openai/clip-vit-large-patch14).
func resolveIPAdapter(fam ipFamily, spec, encoder string) (file, encDir string, err error) {
	switch {
	case spec != "":
	case fam == ipFlux:
		spec = fluxIPAdapter
	case fam == ipSDXL:
		spec = ipAdapterRepo + "/sdxl_models/ip-adapter_sdxl.safetensors"
	default:
		spec = ipAdapterRepo + "/models/ip-adapter_sd15.safetensors"
	}
	repo, rel := "", ""
	if _, serr := os.Stat(spec); serr == nil {
		file = spec
	} else {
		parts := strings.Split(spec, "/")
		if len(parts) < 3 || !strings.HasSuffix(spec, ".safetensors") {
			return "", "", fmt.Errorf("-ip-adapter %q: want a .safetensors file or org/repo/path/file.safetensors", spec)
		}
		repo, rel = parts[0]+"/"+parts[1], path.Join(parts[2:]...)
		if file, err = hub.Download(repo, "main", rel); err != nil {
			return "", "", err
		}
	}
	if encoder == "" {
		switch {
		case strings.HasPrefix(repo, "XLabs-AI/"):
			encoder = fluxIPEncoderRepo
		case repo != "" && strings.Contains(path.Base(rel), "vit-h"):
			encoder = repo + "/models/image_encoder"
		case repo != "" && strings.Contains(path.Base(rel), "vit-G"):
			encoder = repo + "/sdxl_models/image_encoder"
		case repo != "":
			encoder = repo + "/" + path.Join(path.Dir(rel), "image_encoder")
		default:
			encoder = filepath.Join(filepath.Dir(file), "image_encoder")
		}
	}
	if st, serr := os.Stat(encoder); serr == nil && st.IsDir() {
		return file, encoder, nil
	}
	parts := strings.Split(encoder, "/")
	if len(parts) < 2 {
		return "", "", fmt.Errorf("-ip-encoder %q: want a folder or org/repo[/path]", encoder)
	}
	erepo, sub := parts[0]+"/"+parts[1], path.Join(parts[2:]...)
	var cfg string
	for _, f := range []string{"config.json", "model.safetensors"} {
		p, err := hub.Download(erepo, "main", path.Join(sub, f))
		if err != nil {
			return "", "", fmt.Errorf("ip-adapter image encoder: %w", err)
		}
		if f == "config.json" {
			cfg = p
		}
	}
	return file, filepath.Dir(cfg), nil
}

// loadIPAdapter is resolveIPAdapter + models.LoadIPAdapter.
func loadIPAdapter(fam ipFamily, spec, encoder string, dev device.Device) (*models.IPAdapter, error) {
	file, enc, err := resolveIPAdapter(fam, spec, encoder)
	if err != nil {
		return nil, err
	}
	a, err := models.LoadIPAdapter(file, enc, dev)
	if err != nil {
		return nil, fmt.Errorf("%s: %w", filepath.Base(file), err)
	}
	return a, nil
}
