package models

import (
	"encoding/json"
	"fmt"
	"image"
	"math"
	"os"
	"path/filepath"
	"strings"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/hub"
	"github.com/sushvibez/light/nn"
	"github.com/sushvibez/light/tensor"
)

// LLaVA 1.5 (model_type llava) and LLaVA-NeXT / 1.6 (llava_next) on a CLIP
// tower, and Pixtral 12B (llava with a pixtral vision_config, see
// Pixtral). The text model is a plain Llama / Mistral decoder that
// LoadCausalLMFromHF loads from language_model.*; Llava is the vision
// side: the tower's hidden state at vision_feature_layer (the class token
// dropped for the "default" strategy), LlavaMultiModalProjector (linear_1,
// GELU, linear_2) and, for LLaVA-NeXT, anyres tiling: the base view plus
// the tiles of the best grid pinpoint, the tile features stitched into one
// grid, the padding rows / columns cut again (unpad_image) and
// image_newline appended to each row.

// LlavaConfig is the vision side of a llava / llava_next config.json.
type LlavaConfig struct {
	ModelType    string   // llava or llava_next
	ImageTokenID int64    // image_token_index
	FeatureLayer int      // vision_feature_layer (negative: from the end)
	Strategy     string   // vision_feature_select_strategy: default (drop CLS) or full
	ProjAct      string   // projector_hidden_act
	Pinpoints    [][2]int // image_grid_pinpoints as (height, width); llava_next
	TextDim      int
}

// Llava is a LLaVA checkpoint's vision tower and projector. Exactly one
// of CLIP and Pixtral is set.
type Llava struct {
	Cfg        LlavaConfig
	CLIP       *VisionTower // layers past vision_feature_layer dropped
	Pixtral    *Pixtral     // Pixtral 12B (tower and its LLaVA projector)
	Lin1, Lin2 *nn.Linear
	Newline    []float32 // image_newline (TextDim); llava_next
	Proc       ImageProcessorConfig
	dev        device.Device
}

// llavaTopConfig is the part of a llava / llava_next config.json Light reads.
type llavaTopConfig struct {
	ModelType    string          `json:"model_type"`
	ImageToken   *int64          `json:"image_token_index"`
	ImageTokenID *int64          `json:"image_token_id"`
	FeatureLayer any             `json:"vision_feature_layer"`
	Strategy     string          `json:"vision_feature_select_strategy"`
	ProjAct      string          `json:"projector_hidden_act"`
	ProjBias     *bool           `json:"multimodal_projector_bias"`
	Pinpoints    [][2]int        `json:"image_grid_pinpoints"`
	Newline      *bool           `json:"use_image_newline_parameter"`
	Vision       json.RawMessage `json:"vision_config"`
	Text         json.RawMessage `json:"text_config"`
}

// LlavaVisionType returns the vision_config model_type of a llava /
// llava_next repo ("clip_vision_model", "pixtral", ...), or "" when repo
// is not one.
func LlavaVisionType(repo string) string {
	path, err := hub.Download(repo, "main", "config.json")
	if err != nil {
		return ""
	}
	raw, err := os.ReadFile(path)
	if err != nil {
		return ""
	}
	var c struct {
		ModelType string `json:"model_type"`
		Vision    struct {
			ModelType string `json:"model_type"`
		} `json:"vision_config"`
	}
	if json.Unmarshal(raw, &c) != nil || (c.ModelType != "llava" && c.ModelType != "llava_next") {
		return ""
	}
	if c.Vision.ModelType == "" {
		return "clip_vision_model" // LlavaConfig's default tower
	}
	return c.Vision.ModelType
}

// LoadLlavaFromHF loads the vision tower and projector of a llava /
// llava_next checkpoint at F32 on dev, with its image processor
// (preprocessor_config.json over CLIPImageProcessor's defaults).
func LoadLlavaFromHF(repo string, dev device.Device) (*Llava, error) {
	path, err := hub.Download(repo, "main", "config.json")
	if err != nil {
		return nil, err
	}
	raw, err := os.ReadFile(path)
	if err != nil {
		return nil, err
	}
	var c llavaTopConfig
	if err := json.Unmarshal(raw, &c); err != nil {
		return nil, fmt.Errorf("llava: config.json: %w", err)
	}
	if c.ModelType != "llava" && c.ModelType != "llava_next" {
		return nil, fmt.Errorf("llava: model_type %q (want llava or llava_next)", c.ModelType)
	}
	m := &Llava{dev: dev, Cfg: LlavaConfig{ModelType: c.ModelType, ImageTokenID: 32000, FeatureLayer: -2,
		Strategy: "default", ProjAct: "gelu", Pinpoints: c.Pinpoints}}
	if c.ImageTokenID != nil {
		m.Cfg.ImageTokenID = *c.ImageTokenID
	} else if c.ImageToken != nil {
		m.Cfg.ImageTokenID = *c.ImageToken
	}
	if c.Strategy != "" {
		m.Cfg.Strategy = c.Strategy
	}
	if c.ProjAct != "" {
		m.Cfg.ProjAct = c.ProjAct
	}
	if c.FeatureLayer != nil {
		fl, ok := c.FeatureLayer.(float64)
		if !ok {
			return nil, fmt.Errorf("llava: vision_feature_layer %v not supported (one layer)", c.FeatureLayer)
		}
		m.Cfg.FeatureLayer = int(fl)
	}
	var vt struct {
		ModelType string `json:"model_type"`
	}
	if len(c.Vision) > 0 {
		_ = json.Unmarshal(c.Vision, &vt)
	}
	if vt.ModelType == "pixtral" {
		if c.ModelType != "llava" {
			return nil, fmt.Errorf("llava: a pixtral tower under %s is not supported", c.ModelType)
		}
		if m.Pixtral, err = LoadPixtralFromHF(repo, dev); err != nil {
			return nil, err
		}
		m.Cfg.TextDim = m.Pixtral.Cfg.TextDim
		return m, nil
	}
	if vt.ModelType != "" && vt.ModelType != "clip_vision_model" {
		return nil, fmt.Errorf("llava: vision tower %q not supported (clip_vision_model, pixtral)", vt.ModelType)
	}
	if m.Cfg.Strategy != "default" && m.Cfg.Strategy != "full" {
		return nil, fmt.Errorf("llava: vision_feature_select_strategy %q", m.Cfg.Strategy)
	}
	if c.ProjBias != nil && !*c.ProjBias {
		return nil, fmt.Errorf("llava: a projector without biases is not supported")
	}
	if c.ModelType == "llava_next" {
		if len(m.Cfg.Pinpoints) == 0 {
			m.Cfg.Pinpoints = [][2]int{{336, 672}, {672, 336}, {672, 672}, {1008, 336}, {336, 1008}}
		}
		if c.Newline != nil && !*c.Newline {
			return nil, fmt.Errorf("llava: llava_next without image_newline is not supported")
		}
	}
	// LlavaConfig's CLIP defaults (llava-hf configs list most fields, not all).
	vc := vtTowerConfig{HiddenSize: 1024, IntermediateSize: 4096, NumLayers: 24, NumHeads: 16, ImageSize: 336,
		PatchSize: 14, NumChannels: 3, LayerNormEps: 1e-5, HiddenAct: "quick_gelu"}
	if len(c.Vision) > 0 {
		if err := json.Unmarshal(c.Vision, &vc); err != nil {
			return nil, fmt.Errorf("llava: vision_config: %w", err)
		}
	}
	m.Cfg.TextDim = llavaTextHidden(c.Text)
	fl := m.Cfg.FeatureLayer
	if fl < 0 {
		fl += vc.NumLayers + 1 // hidden_states holds the embeddings, then each layer's output
	}
	if fl < 0 || fl > vc.NumLayers {
		return nil, fmt.Errorf("llava: vision_feature_layer %d out of range for %d layers", m.Cfg.FeatureLayer, vc.NumLayers)
	}
	all, err := loadSafetensorsAuto(repo)
	if err != nil {
		return nil, fmt.Errorf("llava: %w", err)
	}
	hf := vlmVisionTensors(all)
	// Only the layers up to the feature layer run.
	keep := vc
	keep.NumLayers = fl
	l := &idolLoader{hf: hf, dev: dev}
	if m.CLIP, err = loadVisionTower(l, keep, false, "vision_tower.", dev); err != nil {
		return nil, fmt.Errorf("llava: %w", err)
	}
	m.CLIP.Cfg.NumLayers = fl
	m.Lin1, m.Lin2 = l.linear("multi_modal_projector.linear_1"), l.linear("multi_modal_projector.linear_2")
	if c.ModelType == "llava_next" {
		m.Newline = l.host("image_newline")
	}
	if l.err != nil {
		return nil, fmt.Errorf("llava: %w", l.err)
	}
	if m.Lin1.W.Dim(1) != vc.HiddenSize || m.Lin2.W.Dim(0) != m.Cfg.TextDim {
		return nil, fmt.Errorf("llava: projector %v / %v does not map %d to %d", m.Lin1.W.Shape(), m.Lin2.W.Shape(), vc.HiddenSize, m.Cfg.TextDim)
	}
	m.Proc = DefaultImageProcessor("clip")
	m.Proc.Size = map[string]int{"shortest_edge": vc.ImageSize}
	m.Proc.CropSize = map[string]int{"height": vc.ImageSize, "width": vc.ImageSize}
	if p, err := hub.Download(repo, "main", "preprocessor_config.json"); err == nil {
		if m.Proc, err = LoadImageProcessor(filepath.Dir(p), "clip"); err != nil {
			return nil, err
		}
		var pp struct {
			Pinpoints [][2]int `json:"image_grid_pinpoints"`
		}
		if raw, err := os.ReadFile(p); err == nil && json.Unmarshal(raw, &pp) == nil && len(pp.Pinpoints) > 0 && c.ModelType == "llava_next" {
			m.Cfg.Pinpoints = pp.Pinpoints
		}
	}
	return m, nil
}

// llavaTextHidden is the text model's hidden size (Llama / Mistral
// default 4096 when the sparse llava-hf text_config omits it).
func llavaTextHidden(text json.RawMessage) int {
	var t struct {
		HiddenSize int `json:"hidden_size"`
	}
	if len(text) > 0 && json.Unmarshal(text, &t) == nil && t.HiddenSize > 0 {
		return t.HiddenSize
	}
	return 4096
}

// vlmVisionTensors returns a VLM checkpoint's vision-side tensors under
// the hub names: vision_tower.*, multi_modal_projector.*, image_newline,
// whether saved that way or under model. (transformers >= 4.52), with
// a CLIP / SigLIP tower's vision_model. level removed.
func vlmVisionTensors(hf map[string]*tensor.Tensor) map[string]*tensor.Tensor {
	out := map[string]*tensor.Tensor{}
	for k, t := range hf {
		k = strings.TrimPrefix(k, "model.")
		if !strings.HasPrefix(k, "vision_tower.") && !strings.HasPrefix(k, "multi_modal_projector.") && k != "image_newline" {
			continue
		}
		out[strings.Replace(k, "vision_tower.vision_model.", "vision_tower.", 1)] = t
	}
	return out
}

// withTextDefaults fills a multimodal wrapper's sparse text_config (the
// llava-hf configs give only the fields that differ from LlamaConfig /
// MistralConfig) with transformers' defaults, so the decoder loaders read
// a complete config. Other configs are returned unchanged.
func withTextDefaults(raw []byte) []byte {
	var top map[string]json.RawMessage
	if json.Unmarshal(raw, &top) != nil {
		return raw
	}
	var mt string
	if json.Unmarshal(top["model_type"], &mt) != nil || (mt != "llava" && mt != "llava_next") {
		return raw
	}
	text := map[string]json.RawMessage{}
	if t, ok := top["text_config"]; ok && json.Unmarshal(t, &text) != nil {
		return raw
	}
	var tt string
	_ = json.Unmarshal(text["model_type"], &tt)
	defs := map[string]any{"vocab_size": 32000, "hidden_size": 4096, "intermediate_size": 11008, "num_hidden_layers": 32,
		"num_attention_heads": 32, "max_position_embeddings": 2048, "rms_norm_eps": 1e-6, "rope_theta": 10000.0,
		"tie_word_embeddings": false, "model_type": "llama"}
	if tt == "mistral" {
		defs["intermediate_size"], defs["num_key_value_heads"] = 14336, 8
		defs["max_position_embeddings"], defs["sliding_window"] = 4096*32, 4096
	}
	if _, ok := text["rope_parameters"]; ok {
		delete(defs, "rope_theta") // transformers 5 nests it there
	}
	for k, v := range defs {
		if _, ok := text[k]; !ok {
			b, _ := json.Marshal(v)
			text[k] = b
		}
	}
	b, err := json.Marshal(text)
	if err != nil {
		return raw
	}
	top["text_config"] = b
	if out, err := json.Marshal(top); err == nil {
		return out
	}
	return raw
}

// LlavaImage is one preprocessed image: Tiles x (3, S, S) pixels (LLaVA
// 1.5: one view; LLaVA-NeXT: the base view then the grid tiles, row by
// row), the original size, and the Pixtral input for Pixtral 12B.
type LlavaImage struct {
	Pixels       []float32
	Tiles, S     int
	OrigH, OrigW int
	Best         [2]int // llava_next: the chosen pinpoint (h, w)
	Pixtral      PixtralImage
}

// Preprocess runs the checkpoint's image processor: CLIPImageProcessor
// (shortest-edge resize, center crop, normalise) for LLaVA 1.5,
// LlavaNextImageProcessor's anyres tiling for LLaVA-NeXT, Pixtral's
// processor for Pixtral 12B; all as transformers 5's torchvision backend.
func (m *Llava) Preprocess(img image.Image) (LlavaImage, error) {
	if m.Pixtral != nil {
		p, err := m.Pixtral.PixtralPreprocess(img)
		return LlavaImage{Pixtral: p, OrigH: p.H, OrigW: p.W}, err
	}
	rgb, w, h := rgbBytes(img)
	return m.preprocessRGB(rgb, w, h)
}

func (m *Llava) preprocessRGB(rgb []uint8, w, h int) (LlavaImage, error) {
	S := m.Proc.CropSize["height"]
	if m.Proc.DoCenterCrop != nil && !*m.Proc.DoCenterCrop || S == 0 {
		S = m.Proc.Size["shortest_edge"]
	}
	if S != m.CLIP.Cfg.ImageSize {
		return LlavaImage{}, fmt.Errorf("llava: processor size %d differs from the tower's image_size %d", S, m.CLIP.Cfg.ImageSize)
	}
	out := LlavaImage{S: S, OrigH: h, OrigW: w}
	add := func(rgb []uint8, w, h int) error {
		p, err := PreprocessRGB(rgb, w, h, m.Proc)
		if err != nil {
			return err
		}
		if p.H != S || p.W != S {
			return fmt.Errorf("llava: processed view %dx%d, want %dx%d", p.W, p.H, S, S)
		}
		out.Pixels = append(out.Pixels, p.Pixels...)
		out.Tiles++
		return nil
	}
	if m.Cfg.ModelType != "llava_next" {
		return out, add(rgb, w, h)
	}
	bicubic := m.Proc.Resample == nil || *m.Proc.Resample == pilBicubicIndex
	// The tiles: resize into the best pinpoint keeping the aspect ratio,
	// pad it centred with zeros, cut S x S tiles.
	best := selectBestResolution(h, w, m.Cfg.Pinpoints)
	out.Best = best
	nh, nw := patchOutputSize(h, w, best)
	rs := rgb
	if nh != h || nw != w {
		rs = TorchResizeRGB(rgb, w, h, nw, nh, bicubic)
	}
	bh, bw := best[0], best[1]
	px, py := (bw-nw)/2, (bh-nh)/2
	padded := make([]uint8, bh*bw*3)
	for y := range nh {
		copy(padded[((y+py)*bw+px)*3:((y+py)*bw+px+nw)*3], rs[y*nw*3:(y+1)*nw*3])
	}
	// The base view: the whole image squashed to S x S.
	base := rgb
	if h != S || w != S {
		base = TorchResizeRGB(rgb, w, h, S, S, bicubic)
	}
	if err := add(base, S, S); err != nil {
		return out, err
	}
	tile := make([]uint8, S*S*3)
	for ty := 0; ty < bh; ty += S {
		for tx := 0; tx < bw; tx += S {
			for y := range S {
				copy(tile[y*S*3:(y+1)*S*3], padded[((ty+y)*bw+tx)*3:((ty+y)*bw+tx+S)*3])
			}
			if err := add(append([]uint8(nil), tile...), S, S); err != nil {
				return out, err
			}
		}
	}
	return out, nil
}

// selectBestResolution is transformers' select_best_resolution: the
// pinpoint (h, w) keeping the most of the image's pixels, ties to the
// least waste.
func selectBestResolution(h, w int, pins [][2]int) [2]int {
	var best [2]int
	maxEff, minWaste := 0, math.MaxInt
	for _, p := range pins {
		scale := math.Min(float64(p[1])/float64(w), float64(p[0])/float64(h))
		dw, dh := int(float64(w)*scale), int(float64(h)*scale)
		eff := min(dw*dh, w*h)
		waste := p[0]*p[1] - eff
		if eff > maxEff || (eff == maxEff && waste < minWaste) {
			maxEff, minWaste, best = eff, waste, p
		}
	}
	return best
}

// patchOutputSize is transformers' get_patch_output_size: the image's
// size fitted into target (h, w) keeping the aspect ratio.
func patchOutputSize(h, w int, target [2]int) (int, int) {
	th, tw := target[0], target[1]
	sw, sh := float64(tw)/float64(w), float64(th)/float64(h)
	if sw < sh {
		return min(int(math.Ceil(float64(h)*sw)), th), tw
	}
	return th, min(int(math.Ceil(float64(w)*sh)), tw)
}

// unpadBox is unpad_image's crop of a (ch, cw) feature grid for an image
// of (oh, ow): the rows [r0, r1) and columns [c0, c1) that hold the image.
func unpadBox(ch, cw, oh, ow int) (r0, r1, c0, c1 int) {
	r0, r1, c0, c1 = 0, ch, 0, cw
	origAspect, curAspect := float64(ow)/float64(oh), float64(cw)/float64(ch)
	round7 := func(x float64) int { return int(math.RoundToEven(x*1e7) / 1e7) }
	if origAspect > curAspect {
		nh := round7(float64(oh) * (float64(cw) / float64(ow)))
		pad := (ch - nh) / 2
		return pad, ch - pad, c0, c1
	}
	nw := round7(float64(ow) * (float64(ch) / float64(oh)))
	pad := (cw - nw) / 2
	return r0, r1, pad, cw - pad
}

// Features returns an image's rows for the LM (n, TextDim), in the order
// the placeholders take them.
func (m *Llava) Features(im LlavaImage) (*tensor.Tensor, error) {
	if m.Pixtral != nil {
		return m.Pixtral.Forward([]PixtralImage{im.Pixtral}, m.dev)
	}
	S := im.S
	px, err := tensor.New(im.Pixels, []int{im.Tiles, 3, S, S}, m.dev)
	if err != nil {
		return nil, err
	}
	out, err := m.CLIP.Forward(px, false)
	if err != nil {
		return nil, err
	}
	o := &iop{}
	x := out.Last // (tiles, 1+P, D): the hidden state after FeatureLayer layers
	P := x.Dim(1) - 1
	if m.Cfg.Strategy == "default" {
		x = o.do(func() (*tensor.Tensor, error) { return o.narrow(x, 1, 1, P).Contiguous() })
	} else {
		P++
	}
	x = o.lin(m.Lin2, vtAct(o, m.Cfg.ProjAct, o.lin(m.Lin1, x)))
	if o.err != nil {
		return nil, o.err
	}
	T := m.Cfg.TextDim
	if m.Cfg.ModelType != "llava_next" {
		return o.reshape(x, im.Tiles*P, T), o.err
	}
	if m.Cfg.Strategy != "default" {
		return nil, fmt.Errorf("llava: llava_next with the %q strategy is not supported", m.Cfg.Strategy)
	}
	// pack_image_features on the host: the base rows, then the tile grid
	// (rows of tiles, each tile's rows) unpadded, image_newline after each row.
	hc, err := x.To(device.CPU())
	if err != nil {
		return nil, err
	}
	if hc, err = hc.Contiguous(); err != nil {
		return nil, err
	}
	f := tensor.MustSlice[float32](hc)
	s := int(math.Round(math.Sqrt(float64(P))))
	rows := append([]float32(nil), f[:P*T]...)
	if im.Tiles == 1 {
		rows = append(rows, m.Newline...)
	} else {
		gh, gw := im.Best[0]/S, im.Best[1]/S
		if gh*gw != im.Tiles-1 {
			return nil, fmt.Errorf("llava: %d tiles for a %dx%d grid", im.Tiles-1, gh, gw)
		}
		r0, r1, c0, c1 := unpadBox(gh*s, gw*s, im.OrigH, im.OrigW)
		for r := r0; r < r1; r++ {
			ty, y := r/s, r%s
			for c := c0; c < c1; c++ {
				tx, xx := c/s, c%s
				t := 1 + ty*gw + tx
				off := (t*P + y*s + xx) * T
				rows = append(rows, f[off:off+T]...)
			}
			rows = append(rows, m.Newline...)
		}
	}
	return tensor.New(rows, []int{len(rows) / T, T}, m.dev)
}

// ImageTokens is the placeholder run the processor writes for an image:
// n copies of the image token for LLaVA (n = Features' rows; LLaVA-NeXT's
// count depends on the image's size), Pixtral's [IMG] / [IMG_BREAK] /
// [IMG_END] layout for Pixtral 12B.
func (m *Llava) ImageTokens(im LlavaImage, img, brk, end int64) []int64 {
	if m.Pixtral != nil {
		return m.Pixtral.PixtralTokens(im.Pixtral, img, brk, end)
	}
	n := m.numFeatures(im)
	out := make([]int64, n)
	for i := range out {
		out[i] = img
	}
	return out
}

// numFeatures is the row count Features returns for im.
func (m *Llava) numFeatures(im LlavaImage) int {
	g := m.CLIP.Cfg.ImageSize / m.CLIP.Cfg.PatchSize
	P := g * g
	if m.Cfg.Strategy != "default" {
		P++
	}
	if m.Cfg.ModelType != "llava_next" {
		return im.Tiles * P
	}
	if im.Tiles == 1 {
		return P + 1
	}
	gh, gw := im.Best[0]/im.S, im.Best[1]/im.S
	r0, r1, c0, c1 := unpadBox(gh*g, gw*g, im.OrigH, im.OrigW)
	return P + (r1-r0)*(c1-c0+1)
}
