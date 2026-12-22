package cli

import (
	"fmt"
	"os"
	"path"
	"strconv"
	"strings"

	"github.com/sushvibez/light/diffusion"
	"github.com/sushvibez/light/hub"
)

// parseLoRAs resolves -lora specs: "<file or Hub repo>[:strength]", where
// a Hub spec is "org/repo" (its one .safetensors, or
// pytorch_lora_weights.safetensors) or "org/repo/<file in the repo>", and
// the strength defaults to 1.
func parseLoRAs(specs []string) ([]diffusion.FluxLoRA, error) {
	var out []diffusion.FluxLoRA
	for _, spec := range specs {
		src, scale := spec, float32(1)
		if i := strings.LastIndex(spec, ":"); i > 0 {
			if v, err := strconv.ParseFloat(spec[i+1:], 32); err == nil {
				src, scale = spec[:i], float32(v)
			}
		}
		p, err := resolveLoRA(src)
		if err != nil {
			return nil, fmt.Errorf("-lora %s: %w", spec, err)
		}
		out = append(out, diffusion.FluxLoRA{Path: p, Scale: scale})
	}
	return out, nil
}

func resolveLoRA(src string) (string, error) {
	if st, err := os.Stat(src); err == nil {
		if st.IsDir() {
			return "", fmt.Errorf("a folder; give the .safetensors file")
		}
		return src, nil
	}
	parts := strings.Split(strings.ReplaceAll(src, "\\", "/"), "/")
	if len(parts) < 2 || parts[0] == "" || parts[1] == "" || parts[0] == "." || parts[0] == ".." {
		return "", fmt.Errorf("no such file, and not a Hub repo (org/repo[/file.safetensors])")
	}
	repo := parts[0] + "/" + parts[1]
	if len(parts) > 2 {
		if !strings.HasSuffix(src, ".safetensors") { // some repos keep checkpoints of 10 GB beside their LoRA
			return "", fmt.Errorf("name a .safetensors file of %s", repo)
		}
		return hub.Download(repo, "main", path.Join(parts[2:]...))
	}
	files, err := hub.ListFiles(repo, "main")
	if err != nil {
		return "", err
	}
	var st []string
	for _, f := range files {
		if strings.HasSuffix(f.Name, ".safetensors") {
			if f.Name == "pytorch_lora_weights.safetensors" {
				return hub.Download(repo, "main", f.Name)
			}
			st = append(st, f.Name)
		}
	}
	switch len(st) {
	case 0:
		return "", fmt.Errorf("%s has no .safetensors file", repo)
	case 1:
		return hub.Download(repo, "main", st[0])
	}
	return "", fmt.Errorf("%s has %d .safetensors files; name one as %s/<file>: %s", repo, len(st), repo, strings.Join(st, ", "))
}
