package cli

import (
	"fmt"
	"os"
	"path"
	"path/filepath"
	"strings"

	"light/device"
	"light/hub"
	"light/models"
)

// h94/IP-Adapter's default files: the adapter and its CLIP vision encoder
// folder for SD 1.5 and SDXL.
const ipAdapterRepo = "h94/IP-Adapter"

// resolveIPAdapter finds the IP-Adapter file and its image encoder folder:
// spec is a local .safetensors file or "org/repo/path/file.safetensors"
// ("" means h94/IP-Adapter's ip-adapter_sd15 / ip-adapter_sdxl), encoder a
// local folder or "org/repo/path" ("" means the image_encoder folder beside
// the file; h94's *_vit-h SDXL files use models/image_encoder, its
// ip-adapter_sd15_vit-G sdxl_models/image_encoder).
func resolveIPAdapter(xl bool, spec, encoder string) (file, encDir string, err error) {
	if spec == "" {
		spec = ipAdapterRepo + "/models/ip-adapter_sd15.safetensors"
		if xl {
			spec = ipAdapterRepo + "/sdxl_models/ip-adapter_sdxl.safetensors"
		}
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
func loadIPAdapter(xl bool, spec, encoder string, dev device.Device) (*models.IPAdapter, error) {
	file, enc, err := resolveIPAdapter(xl, spec, encoder)
	if err != nil {
		return nil, err
	}
	a, err := models.LoadIPAdapter(file, enc, dev)
	if err != nil {
		return nil, fmt.Errorf("%s: %w", filepath.Base(file), err)
	}
	return a, nil
}
