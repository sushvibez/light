package cli

import (
	"flag"
	"fmt"
	"image"
	"image/color"
	"image/png"
	"light/tensor"
	"math"
	"os"
	"path/filepath"
	"slices"
	"sort"
	"strconv"
	"strings"
	"time"

	"light/diffusion"
	"light/engine"
	"light/models"
)

// Try-on defaults: FLUX.2 klein 4B (Apache 2.0) with xocialize's try-on
// LoRA (Apache 2.0, trained on Pexels photos), its trigger prompt, and the
// clothes parser it was trained with (NVIDIA's SegFormer licence: research
// use only; -mask replaces it).
const (
	tryonRepo   = "black-forest-labs/FLUX.2-klein-4B"
	tryonLoRA   = "xocialize/tryon-FLUX.2-klein-4B-lora/tryon-klein-4b.safetensors"
	tryonParser = "mattmdjaga/segformer_b2_clothes"
	tryonPrompt = "TRYON a full-body photo of a person. Replace the outfit with the top and bottom as shown in the reference images. The final image is a full body shot."

	// OmniTry: FLUX.1 Fill dev (FLUX.1 [dev] Non-Commercial License) with
	// Kunbyte's LoRA pair (Apache 2.0); no mask, 20 steps at guidance 30.
	omnitryRepo = "black-forest-labs/FLUX.1-Fill-dev"
	omnitryLoRA = "Kunbyte/OmniTry/omnitry_v1_unified.safetensors"
)

// tryonClothes are the segformer_b2_clothes classes greyed out: upper
// clothes, skirt, pants, dress, belt, scarf.
var tryonClothes = map[string]bool{"Upper-clothes": true, "Skirt": true, "Pants": true, "Dress": true, "Belt": true, "Scarf": true}

// tryonParts are the parser classes for -part top / bottom: those greyed
// out (a top takes the arms too, so its own sleeves can be drawn: bare
// arms kept from a T-shirt made a long-sleeved kurta short-sleeved),
// and those kept and cropped as the other reference image.
var tryonParts = map[string]struct{ replace, keep map[string]bool }{
	"top":    {map[string]bool{"Upper-clothes": true, "Scarf": true, "Left-arm": true, "Right-arm": true}, map[string]bool{"Pants": true, "Skirt": true}},
	"bottom": {map[string]bool{"Pants": true, "Skirt": true, "Belt": true}, map[string]bool{"Upper-clothes": true}},
}

// cropKept is the person's kept clothes as a product shot: the box around
// them with a margin, everything else white.
func cropKept(img image.Image, kept []bool, w, h int) image.Image {
	x0, y0, x1, y1 := w, h, 0, 0
	for y := range h {
		for x := range w {
			if kept[y*w+x] {
				x0, y0, x1, y1 = min(x0, x), min(y0, y), max(x1, x+1), max(y1, y+1)
			}
		}
	}
	m := max(x1-x0, y1-y0) / 10
	x0, y0, x1, y1 = max(0, x0-m), max(0, y0-m), min(w, x1+m), min(h, y1+m)
	b := img.Bounds()
	out := image.NewRGBA(image.Rect(0, 0, x1-x0, y1-y0))
	white := color.RGBA{255, 255, 255, 255}
	for y := y0; y < y1; y++ {
		for x := x0; x < x1; x++ {
			if kept[y*w+x] {
				out.Set(x-x0, y-y0, img.At(b.Min.X+x, b.Min.Y+y))
			} else {
				out.SetRGBA(x-x0, y-y0, white)
			}
		}
	}
	return out
}

// cmdTryOn dresses a person in a garment (or a top and a bottom): the
// person's clothes are greyed out (clothing-agnostic, as the LoRA was
// trained), then FLUX.2 klein edits with the LoRA from the references
// [person, top, bottom].
func cmdTryOn(args []string) error {
	fs := flag.NewFlagSet("tryon", flag.ContinueOnError)
	model := fs.String("model", "klein", "klein (FLUX.2 klein 4B + a try-on LoRA, Apache 2.0), omnitry (FLUX.1 Fill dev + OmniTry, non-commercial), catvton (SD 1.5 inpainting + CatVTON, CC BY-NC-SA 4.0: research only), leffa (SD 1.5 inpainting + Leffa's reference UNet, MIT; trained on research-only photos), ootd (OOTDiffusion half body, tops), ootd-dc (OOTDiffusion full body: -part top, bottom, or none for a dress; both CC BY-NC-SA 4.0: research only), stableviton (SD 1.5 + StableVITON, CC BY-NC-SA 4.0: research only; needs -densepose), fitdit (SD3-style DiT try-on, CC BY-NC-SA 4.0: non-commercial; needs -pose), idm-vton (SDXL + IDM-VTON, CC BY-NC-SA 4.0: research only; needs -densepose), catv2ton (video: EasyAnimate V4 + CatV2TON, CC BY-NC-ND 4.0: non-commercial), klein9b-fal / klein9b-avisw (FLUX.2 klein base 9B, non-commercial, + fal's try-on LoRA, Apache 2.0; avisw's is the same file) or qwen-edit-tryon (Qwen-Image-Edit + FoxBaze's try-on LoRA, both Apache 2.0)")
	svFlags := stableVITONFlags(fs)
	catWeights := fs.String("weights", "", "catvton: the attention weights, mix-48k-1024 (default; any clothes), vitonhd-16k-512 (tops) or dresscode-16k-512; leffa: viton_hd (default; tops) or dress_code; catv2ton: 512-64K (default; 384 x 512) or 256-128K (192 x 256)")
	densepose := fs.String("densepose", "", "leffa, stableviton and idm-vton: the person's DensePose part map, rendered as VITON-HD's image-densepose (DensePose's fine segmentation; Leffa's and IDM-VTON's demos make it with detectron2's DensePose R-50 FPN; not in Light), at the person's size (leffa also takes the output's 3:4 size); leffa: default none (a black map), which loses quality; stableviton and idm-vton: required; catv2ton: a DensePose VIDEO of the person video, frame for frame (CatV2TON's AutoMasker visualisation; not in Light); default none (its PoseNet is skipped), which loses quality")
	refOnce := fs.Bool("ref-once", false, "leffa: run the reference UNet once at the middle step instead of every step (Leffa's ref_acceleration: about 30% faster)")
	class := fs.String("class", "", "omnitry: what is tried on (top clothes, bottom clothes, dress, shoe, earrings, bracelet, necklace, ring, sunglasses, glasses, belt, bag, hat, tie, bow tie)")
	guidance := fs.Float64("guidance", 0, "omnitry: distilled guidance (default 30); catvton and leffa: classifier-free guidance on the garment (default 2.5); catv2ton: classifier-free guidance on the garment (default 3); ootd: image guidance (default 2); fitdit: classifier-free guidance on the garment (default 2); idm-vton: classifier-free guidance (default 2); klein9b-*: classifier-free guidance, qwen-edit-tryon: true CFG (default 2.5)")
	pose := fs.String("pose", "", "fitdit: the person's DWPose skeleton image (FitDiT's preprocess/dwpose; Light cannot make it; not a DensePose map)")
	clip := fs.String("clip", models.OOTDImageEncoder, "ootd: the CLIP image encoder (repo or folder)")
	idm := addIDMVTONFlags(fs)
	dev := fs.String("device", "", "cpu, webgpu or gpu (default: CUDA when present, else cpu)")
	out := fs.String("o", "tryon.png", "output PNG (catv2ton: a video, default tryon.mp4)")
	repo := fs.String("repo", tryonRepo, "FLUX.2 klein pipeline (ootd: the OOTDiffusion repo or folder; fitdit: the FitDiT repo or folder; idm-vton: the IDM-VTON repo or folder)")
	lora := fs.String("lora", tryonLoRA, "try-on LoRA <file or org/repo/file>[:strength]")
	transformer := fs.String("transformer", "", "klein9b-* / qwen-edit-tryon: the transformer from this folder or .safetensors file (org/repo/file.safetensors from the Hub), as light image -transformer: e.g. lightx2v's scaled FP8 Qwen-Image-Edit-2511 (half the memory of BF16) with -repo Qwen/Qwen-Image-Edit-2511")
	prompt := fs.String("prompt", tryonPrompt, "the edit prompt (the LoRA's trigger first)")
	parser := fs.String("parser", tryonParser, "clothes parser (SegformerForSemanticSegmentation repo or folder; research use only)")
	mask := fs.String("mask", "", "your own clothes mask (white = clothes to replace) instead of the parser")
	grow := fs.Int("grow", 0, "pixels to widen the clothes mask by (default: 1% of the image's shorter side)")
	keep := fs.String("agnostic", "", "also write the clothing-agnostic person here")
	size := fs.Int("size", 1024, "the output's longer side (multiples of 16; the person's aspect ratio)")
	steps := fs.Int("steps", 0, "denoising steps (default: the pipeline's)")
	seed := fs.String("seed", "", "noise seed (default: random)")
	part := fs.String("part", "", "with one garment: top or bottom replaces only that part and keeps the person's other clothes (cropped from the photo as the other reference); default: the garment is the whole outfit (a dress, a saree)")
	subject := fs.String("subject", "person", "klein9b-* / qwen-edit-tryon: who is dressed, in the default prompt (the Qwen LoRA's card says woman or man)")
	maskStyle := fs.String("mask-style", "", "-part top: catvton (the default for -model catvton: CatVTON's own mask maker's recipe for tops, torso and arms without the hands, on the parser's labels) or simple (the parser's top and arms, widened by -grow; the default otherwise)")
	length := fs.String("length", "auto", "-part top: how far down the new top reaches over the person's bottoms: hip, thigh, knee, or auto (from the garment photo's shape: a tall one, like a kurta, reaches the knee)")
	vFPS := fs.Float64("fps", 24, "catv2ton: frames a second read from the person video (and written)")
	vFrames := fs.Int("frames", 0, "catv2ton: at most this many frames (default: all)")
	vSlice := fs.Int("slice", 0, "catv2ton: frames per clip (default 24; a multiple of 4)")
	vOverlap := fs.Int("overlap", 0, "catv2ton: frames each clip shares with the one before (default 8; a multiple of 4)")
	vNoAdaCN := fs.Bool("no-adacn", false, "catv2ton: clips back to back, without the overlap and its colour matching")
	fs.Usage = func() {
		fmt.Fprintln(os.Stderr, "usage: light tryon [flags] <person> <garment> | <person> <top> <bottom>\n       light tryon -model catv2ton [flags] <person video> <garment>\n       light tryon -model omnitry -class <class> [flags] <person> <object>\n       light tryon -model qwen-edit-tryon [flags] <person> <garment>...\n\nVirtual try-on with FLUX.2 klein 4B and a try-on LoRA. The person's clothes are\ngreyed out (a clothes parser, or -mask), then the person is redrawn wearing the\ngarment: one garment (a dress, or a full outfit) goes in both reference slots;\notherwise a top and a bottom. With one garment, -part top (or bottom) replaces\nonly that part: the person's other clothes stay, cropped as the other reference.\nGarments are product photos on a plain background.\n\n-model omnitry runs OmniTry (FLUX.1 Fill dev, non-commercial; no mask): one\ngarment or accessory per run, named by -class.\n\n-model catvton and -model leffa run SD 1.5 try-ons on the same clothes mask, one\ngarment per run; for catvton -part top the mask is shaped as CatVTON's own mask\nmaker shapes it (-mask-style). leffa also takes the person's DensePose map\n(-densepose).\n-model stableviton (SD 1.5 + StableVITON) needs that map (-densepose).\n-model idm-vton (SDXL + IDM-VTON) needs it too, and takes the garment's\ndescription (-desc).\n-model ootd (tops) and ootd-dc (-part top, bottom, or a dress) run OOTDiffusion\non that mask.\n\n-model klein9b-fal (or klein9b-avisw, the same LoRA) and qwen-edit-tryon run\ntry-on LoRAs with their cards' settings; the person goes in as photographed.\nklein9b: [person, top, bottom] references, 28 steps at guidance 2.5.\nqwen-edit-tryon: 1 to 4 garments in a row under the person, one picture,\n30 steps at true CFG 2.5.\n\n-model catv2ton takes a person video (ffmpeg reads it) and writes a video\n(-o, default tryon.mp4): each frame cropped to 3:4, its clothes found by the\nparser, the garment drawn in overlapping clips; -densepose is then a DensePose\nvideo, not an image.\n\nflags:")
		fs.PrintDefaults()
	}
	if err := parseFlags(fs, args); err != nil {
		return err
	}
	if *model == "catv2ton" {
		set := map[string]bool{}
		fs.Visit(func(f *flag.Flag) { set[f.Name] = true })
		for _, n := range []string{"prompt", "lora", "repo", "class", "mask", "agnostic", "size", "part", "length", "ref-once",
			"pose", "clip", "ckpt", "vae", "desc", "bf16", "subject", "mask-style"} {
			if set[n] {
				return fmt.Errorf("-%s is not for -model catv2ton", n)
			}
		}
		if fs.NArg() != 2 {
			return fmt.Errorf("-model catv2ton: a person video and one garment")
		}
		o := *out
		if !set["o"] {
			o = "tryon.mp4"
		}
		return tryOnCatV2TON(catv2tonArgs{person: fs.Arg(0), garment: fs.Arg(1), densepose: *densepose, weights: *catWeights,
			parser: *parser, out: o, dev: *dev, seed: *seed, grow: *grow, steps: *steps, frames: *vFrames, slice: *vSlice,
			overlap: *vOverlap, fps: *vFPS, guidance: *guidance, repaint: *svFlags.repaint, noAdaCN: *vNoAdaCN})
	}
	if *vFrames != 0 || *vSlice != 0 || *vOverlap != 0 || *vFPS != 24 || *vNoAdaCN {
		return fmt.Errorf("-fps, -frames, -slice, -overlap and -no-adacn are for -model catv2ton")
	}
	stableviton := *model == "stableviton"
	if err := svFlags.check(fs, stableviton, *densepose); err != nil {
		return err
	}
	idmVTON := *model == "idm-vton"
	if err := idm.check(fs, idmVTON, *densepose); err != nil {
		return err
	}
	if m, ok := tryonLoRAModels[*model]; ok {
		set := map[string]bool{}
		fs.Visit(func(f *flag.Flag) { set[f.Name] = true })
		person, garments, err := tryonLoRAArgs(fs, *model, m, set)
		if err != nil {
			return err
		}
		if !set["repo"] {
			*repo = m.repo
		}
		if !set["lora"] {
			*lora = m.lora
		}
		if !set["prompt"] {
			*prompt = fmt.Sprintf(m.prompt, *subject)
		}
		return tryOnLoRA(m, person, garments, *repo, *lora, *transformer, *prompt, *out, *dev, *seed, *size, *steps, *guidance)
	}
	if *transformer != "" {
		return fmt.Errorf("-transformer is for -model klein9b-fal, klein9b-avisw and qwen-edit-tryon")
	}
	if *subject != "person" {
		return fmt.Errorf("-subject is for -model klein9b-fal, klein9b-avisw and qwen-edit-tryon")
	}
	if *model == "omnitry" {
		set := map[string]bool{}
		fs.Visit(func(f *flag.Flag) { set[f.Name] = true })
		for _, n := range []string{"prompt", "parser", "mask", "grow", "agnostic", "size", "part", "length", "mask-style"} {
			if set[n] {
				return fmt.Errorf("-%s is for -model klein", n)
			}
		}
		if !set["repo"] {
			*repo = omnitryRepo
		}
		if !set["lora"] {
			*lora = omnitryLoRA
		}
		return tryOnOmni(fs, *repo, *lora, *class, *out, *dev, *steps, *guidance, *seed)
	}
	leffa := *model == "leffa"
	catvton := *model == "catvton" || leffa || stableviton // the SD 1.5 try-ons share the mask path
	ootd := *model == "ootd" || *model == "ootd-dc"
	fitdit := *model == "fitdit"
	if *model != "klein" && !catvton && !ootd && !fitdit && !idmVTON {
		return fmt.Errorf("-model %q: klein, omnitry, catvton, leffa, ootd, ootd-dc, stableviton, fitdit, idm-vton, catv2ton, klein9b-fal, klein9b-avisw or qwen-edit-tryon", *model)
	}
	if *class != "" || (*guidance != 0 && !catvton && !ootd && !fitdit && !idmVTON) {
		return fmt.Errorf("-class is for -model omnitry, -guidance for omnitry, catvton, leffa, ootd, stableviton, fitdit, idm-vton and catv2ton")
	}
	if *densepose != "" && !leffa && !stableviton && !idmVTON {
		return fmt.Errorf("-densepose is for -model leffa, stableviton, idm-vton and catv2ton")
	}
	if *pose != "" && !fitdit {
		return fmt.Errorf("-pose is for -model fitdit")
	}
	if *refOnce && !leffa {
		return fmt.Errorf("-ref-once is for -model leffa")
	}
	if *catWeights != "" && !catvton {
		return fmt.Errorf("-weights is for -model catvton, leffa and catv2ton")
	}
	if catvton || ootd || fitdit || idmVTON {
		set := map[string]bool{}
		fs.Visit(func(f *flag.Flag) { set[f.Name] = true })
		for _, n := range []string{"prompt", "lora", "repo"} {
			if set[n] && (n != "repo" || catvton) {
				return fmt.Errorf("-%s is for -model klein", n)
			}
		}
		if fs.NArg() != 2 {
			return fmt.Errorf("-model %s: a person and one garment", *model)
		}
		if !ootd && set["clip"] {
			return fmt.Errorf("-clip is for -model ootd")
		}
		if ootd && !set["repo"] {
			*repo = models.OOTDRepo
		}
		if *model == "ootd" && *part == "bottom" {
			return fmt.Errorf("-model ootd tries on tops only; use -model ootd-dc for -part bottom")
		}
		if fitdit && !set["repo"] {
			*repo = fitditRepo
		}
		if idmVTON && !set["repo"] {
			*repo = models.IDMVTONRepo
		}
	}
	if fs.NArg() != 2 && fs.NArg() != 3 {
		fs.Usage()
		return fmt.Errorf("want a person and one or two garments")
	}
	person, top, bottom := fs.Arg(0), fs.Arg(1), fs.Arg(1)
	if fs.NArg() == 3 {
		bottom = fs.Arg(2)
	}
	pt, partial := tryonParts[*part]
	switch {
	case *part != "" && !partial:
		return fmt.Errorf("-part %q: top or bottom", *part)
	case partial && fs.NArg() == 3:
		return fmt.Errorf("-part is for one garment (two are already a top and a bottom)")
	case partial && *mask != "":
		return fmt.Errorf("-part needs the clothes parser, not -mask")
	}
	reach, ok := tryonLengths[*length]
	if !ok && *length != "auto" {
		return fmt.Errorf("-length %q: hip, thigh, knee or auto", *length)
	}
	if *length != "auto" && *part != "top" {
		return fmt.Errorf("-length is for -part top")
	}
	style := *maskStyle
	switch style {
	case "":
		style = "simple"
		if *model == "catvton" && *part == "top" {
			style = "catvton"
		}
	case "simple":
	case "catvton":
		if *model != "catvton" || *part != "top" {
			return fmt.Errorf("-mask-style catvton is for -model catvton -part top")
		}
	default:
		return fmt.Errorf("-mask-style %q: catvton or simple", style)
	}
	if style == "catvton" && *grow != 0 {
		return fmt.Errorf("-grow is for -mask-style simple (the catvton mask grows by its own recipe)")
	}
	var cropMask []bool // -mask-style catvton: the mask on CatVTON's crop of the person
	img, err := engine.LoadImage(person)
	if err != nil {
		return err
	}
	b := img.Bounds()
	w, h := b.Dx(), b.Dy()
	var clothes []bool
	if *mask != "" {
		m, err := engine.LoadImage(*mask)
		if err != nil {
			return err
		}
		if m.Bounds().Dx() != w || m.Bounds().Dy() != h {
			return fmt.Errorf("-mask is %dx%d, the person %dx%d", m.Bounds().Dx(), m.Bounds().Dy(), w, h)
		}
		clothes = make([]bool, w*h)
		mb := m.Bounds()
		for y := range h {
			for x := range w {
				g := color.GrayModel.Convert(m.At(mb.Min.X+x, mb.Min.Y+y)).(color.Gray)
				clothes[y*w+x] = g.Y >= 128
			}
		}
	} else {
		d, err := engine.PickDevice(*dev)
		if err != nil {
			return err
		}
		dir, err := visionSnapshot(*parser)
		if err != nil {
			return err
		}
		t0 := time.Now()
		seg, err := models.LoadSegformer(dir, d)
		if err != nil {
			return err
		}
		labels, _, _, err := seg.Predict(img)
		if err != nil {
			return err
		}
		replace := tryonClothes
		if partial {
			replace = pt.replace
		} else if *model == "ootd" { // the half-body model replaces tops only
			replace = tryonParts["top"].replace
		}
		clothes = make([]bool, w*h)
		kept := make([]bool, w*h)
		found, nkept := 0, 0
		for i, l := range labels {
			if int(l) >= len(seg.Labels) {
				continue
			}
			if replace[seg.Labels[l]] {
				clothes[i] = true
				found++
			} else if partial && pt.keep[seg.Labels[l]] {
				kept[i] = true
				nkept++
			}
		}
		fmt.Fprintf(os.Stderr, "clothes parsed in %.1f s: %.0f%% of the picture\n", time.Since(t0).Seconds(), 100*float64(found)/float64(w*h))
		if found == 0 {
			return fmt.Errorf("no clothes to replace found on the person (give -mask, or leave out -part)")
		}
		if partial {
			if nkept < w*h/200 {
				return fmt.Errorf("-part %s: the person's other clothes were not found (a dress?); leave out -part", *part)
			}
			tmp, err := os.MkdirTemp("", "light-tryon")
			if err != nil {
				return err
			}
			defer os.RemoveAll(tmp)
			own := filepath.Join(tmp, "own.png")
			if err := writePNG(own, cropKept(img, kept, w, h)); err != nil {
				return err
			}
			if *part == "top" {
				name := *length
				if name == "auto" {
					g, err := engine.LoadImage(top)
					if err != nil {
						return err
					}
					name = garmentLength(g)
					reach = tryonLengths[name]
				}
				var n, area int
				if style == "catvton" {
					W, H := catvtonSize(*size)
					cropMask, clothes, n = catvtonTopMask(labels, seg.Labels, kept, w, h, W, H, reach)
					area = W * H
					fmt.Fprintf(os.Stderr, "CatVTON's mask for tops: %.0f%% of its crop\n", 100*float64(countTrue(cropMask))/float64(area))
				} else {
					n, area = coverBottoms(clothes, kept, w, h, reach), w*h
				}
				if n > 0 {
					fmt.Fprintf(os.Stderr, "the top reaches the %s: %.0f%% more of the picture greyed\n", name, 100*float64(n)/float64(area))
				}
				bottom = own
			} else {
				top = own
			}
			fmt.Fprintf(os.Stderr, "keeping the person's own %s\n", map[string]string{"top": "bottoms", "bottom": "top"}[*part])
		}
	}
	if cropMask == nil {
		r := *grow
		if r == 0 {
			r = max(2, min(w, h)/100)
		}
		clothes = dilate(clothes, w, h, r)
	}
	agn := image.NewRGBA(image.Rect(0, 0, w, h))
	grey := color.RGBA{128, 128, 128, 255}
	for y := range h {
		for x := range w {
			if clothes[y*w+x] {
				agn.SetRGBA(x, y, grey)
			} else {
				agn.Set(x, y, img.At(b.Min.X+x, b.Min.Y+y))
			}
		}
	}
	agnPath := *keep
	if agnPath == "" {
		tmp, err := os.MkdirTemp("", "light-tryon")
		if err != nil {
			return err
		}
		defer os.RemoveAll(tmp)
		agnPath = filepath.Join(tmp, "person.png")
	}
	if err := writePNG(agnPath, agn); err != nil {
		return err
	}
	if leffa {
		return tryOnLeffa(img, top, *densepose, clothes, *catWeights, *refOnce, *out, *dev, *size, *steps, *guidance, *seed)
	}
	if ootd {
		return tryOnOOTD(img, top, clothes, *model, *part, *repo, *clip, *out, *dev, *size, *steps, *guidance, *seed)
	}
	if stableviton {
		return tryOnStableVITON(img, agn, clothes, top, *densepose, svFlags, *out, *dev, *size, *steps, *guidance, *seed)
	}
	if idmVTON {
		return tryOnIDMVTON(img, top, *densepose, clothes, idm, *repo, *out, *dev, *size, *steps, *guidance, *seed)
	}
	if fitdit {
		return tryOnFitDiT(img, top, *pose, clothes, *repo, *out, *dev, *size, *steps, *guidance, *seed)
	}
	if catvton {
		if *catWeights == "" {
			*catWeights = "mix-48k-1024"
		}
		return tryOnCatVTON(img, top, clothes, cropMask, *catWeights, *out, *dev, *size, *steps, *guidance, *seed)
	}
	ow, oh := fitSize(w, h, *size)
	im := []string{"-o", *out, "-lora", *lora, "-image", agnPath, "-image", top, "-image", bottom,
		"-width", strconv.Itoa(ow), "-height", strconv.Itoa(oh)}
	if *dev != "" {
		im = append(im, "-device", *dev)
	}
	if *steps > 0 {
		im = append(im, "-steps", strconv.Itoa(*steps))
	}
	if *seed != "" {
		im = append(im, "-seed", *seed)
	}
	return cmdImage(append(im, *repo, *prompt))
}

// tryOnOmni runs OmniTry: the person resized as the demo does (at most
// 1024² pixels, sides multiples of 16), the object on a white canvas of
// that size, FLUX.1 Fill with the LoRA pair.
func tryOnOmni(fs *flag.FlagSet, repo, lora, class, out, dev string, steps int, guidance float64, seed string) error {
	if fs.NArg() != 2 {
		fs.Usage()
		return fmt.Errorf("-model omnitry: want a person and one object")
	}
	prompt, ok := diffusion.OmniTryPrompts[class]
	if !ok {
		var cs []string
		for c := range diffusion.OmniTryPrompts {
			cs = append(cs, c)
		}
		sort.Strings(cs)
		return fmt.Errorf("-class %q: one of %s", class, strings.Join(cs, ", "))
	}
	person, err := engine.LoadImage(fs.Arg(0))
	if err != nil {
		return err
	}
	obj, err := engine.LoadImage(fs.Arg(1))
	if err != nil {
		return err
	}
	p := diffusion.OmniTryPerson(person)
	W, H := p.Bounds().Dx(), p.Bounds().Dy()
	if W < 16 || H < 16 {
		return fmt.Errorf("the person's picture is too small")
	}
	tmp, err := os.MkdirTemp("", "light-omnitry")
	if err != nil {
		return err
	}
	defer os.RemoveAll(tmp)
	pp, gp := filepath.Join(tmp, "person.png"), filepath.Join(tmp, "object.png")
	if err := writePNG(pp, p); err != nil {
		return err
	}
	if err := writePNG(gp, diffusion.OmniTryCanvas(obj, W, H)); err != nil {
		return err
	}
	if steps == 0 {
		steps = 20 // the demo's
	}
	if guidance == 0 {
		guidance = 30
	}
	im := []string{"-o", out, "-image", pp, "-garment", gp, "-pair-lora", lora, "-width", strconv.Itoa(W), "-height", strconv.Itoa(H),
		"-steps", strconv.Itoa(steps), "-guidance", strconv.FormatFloat(guidance, 'g', -1, 64)}
	if dev != "" {
		im = append(im, "-device", dev)
	}
	if seed != "" {
		im = append(im, "-seed", seed)
	}
	return cmdImage(append(im, repo, prompt))
}

// fitSize scales w x h so the longer side is size, both multiples of 16.
func fitSize(w, h, size int) (int, int) {
	s := float64(size) / float64(max(w, h))
	r := func(v int) int { return max(16, int(float64(v)*s/16+0.5)*16) }
	return r(w), r(h)
}

// dilate widens a mask by r pixels (a square neighbourhood, in two passes).
func dilate(m []bool, w, h, r int) []bool {
	tmp, out := make([]bool, len(m)), make([]bool, len(m))
	for y := range h {
		for x := range w {
			for dx := -r; dx <= r; dx++ {
				if xx := x + dx; xx >= 0 && xx < w && m[y*w+xx] {
					tmp[y*w+x] = true
					break
				}
			}
		}
	}
	for y := range h {
		for x := range w {
			for dy := -r; dy <= r; dy++ {
				if yy := y + dy; yy >= 0 && yy < h && tmp[yy*w+x] {
					out[y*w+x] = true
					break
				}
			}
		}
	}
	return out
}

func writePNG(path string, img image.Image) error {
	if dir := filepath.Dir(path); dir != "." && !strings.HasPrefix(dir, "..") {
		if err := os.MkdirAll(dir, 0o755); err != nil {
			return err
		}
	}
	f, err := os.Create(path)
	if err != nil {
		return err
	}
	if err := png.Encode(f, img); err != nil {
		f.Close()
		return err
	}
	return f.Close()
}

// tryonLengths: how far down a top reaches, as a fraction of the person's
// bottoms from the waist (their topmost row) to their lowest row.
var tryonLengths = map[string]float64{"hip": 0, "thigh": 0.3, "knee": 0.55}

// garmentLength guesses a top's length from its product photo: the height
// of what differs from the background (the corners' colour) over the
// body's width, the median width of the rows from 60% to 90% of the way
// down, below where the sleeves of a flat-laid top end. T-shirts, shirts
// and jackets are about as tall as their body is wide; tunics and kurtas
// are clearly taller.
func garmentLength(img image.Image) string {
	b := img.Bounds()
	w, h := b.Dx(), b.Dy()
	if w < 4 || h < 4 {
		return "hip"
	}
	at := func(x, y int) [3]int {
		r, g, bl, _ := img.At(b.Min.X+x, b.Min.Y+y).RGBA()
		return [3]int{int(r >> 8), int(g >> 8), int(bl >> 8)}
	}
	var bg [3]int
	for _, c := range [][2]int{{0, 0}, {w - 1, 0}, {0, h - 1}, {w - 1, h - 1}} {
		p := at(c[0], c[1])
		for k := range bg {
			bg[k] += p[k] / 4
		}
	}
	rowW := make([]int, h) // pixels of the garment in each row
	y0, y1 := -1, -1
	for y := range h {
		for x := range w {
			p := at(x, y)
			if max(abs(p[0]-bg[0]), abs(p[1]-bg[1]), abs(p[2]-bg[2])) > 40 {
				rowW[y]++
			}
		}
		if rowW[y] > w/50 {
			if y0 < 0 {
				y0 = y
			}
			y1 = y
		}
	}
	if y0 < 0 {
		return "hip"
	}
	gh := y1 - y0 + 1
	var lower []int
	for y := y0 + gh*6/10; y <= y0+gh*9/10; y++ {
		lower = append(lower, rowW[y])
	}
	slices.Sort(lower)
	body := lower[len(lower)/2]
	if body == 0 {
		return "hip"
	}
	switch r := float64(gh) / float64(body); {
	case r >= 1.6:
		return "knee"
	case r >= 1.3:
		return "thigh"
	}
	return "hip"
}

func abs(v int) int {
	if v < 0 {
		return -v
	}
	return v
}

// coverBottoms greys the top of the person's bottoms (kept) down to frac of
// their height, each row across the span of the clothes in it (a long top
// is wider than the legs under it). Returns the pixels added.
func coverBottoms(clothes, kept []bool, w, h int, frac float64) int {
	if frac <= 0 {
		return 0
	}
	y0, y1 := -1, -1
	for i, k := range kept {
		if k {
			if y0 < 0 {
				y0 = i / w
			}
			y1 = i / w
		}
	}
	if y0 < 0 {
		return 0
	}
	end := y0 + int(frac*float64(y1-y0)+0.5)
	n := 0
	for y := y0; y <= end && y < h; y++ {
		x0, x1 := w, -1
		for x := range w {
			if kept[y*w+x] || clothes[y*w+x] {
				x0, x1 = min(x0, x), max(x1, x)
			}
		}
		for x := x0; x <= x1; x++ {
			if !clothes[y*w+x] {
				clothes[y*w+x] = true
				n++
			}
		}
	}
	return n
}

// tryOnCatVTON runs CatVTON on the person with clothes (true: repaint) at
// 3:4, size pixels tall (default 1024; the person is centre-cropped to 3:4,
// the garment fitted on white), and writes the PNG. cropMask, if not nil,
// is the mask on that crop instead.
func tryOnCatVTON(person image.Image, garmentPath string, clothes, cropMask []bool, weights, out, dev string, size, steps int, guidance float64, seed string) error {
	d, err := engine.PickDevice(dev)
	if err != nil {
		return err
	}
	garment, err := engine.LoadImage(garmentPath)
	if err != nil {
		return err
	}
	var sd uint64
	if seed != "" {
		if sd, err = strconv.ParseUint(seed, 10, 64); err != nil {
			return fmt.Errorf("-seed %q: %w", seed, err)
		}
	} else {
		sd = uint64(time.Now().UnixNano())
	}
	W, H := catvtonSize(size)
	t0 := time.Now()
	c, err := models.LoadCatVTON(models.CatVTONLoadOptions{Version: weights}, d)
	if err != nil {
		return err
	}
	fmt.Fprintf(os.Stderr, "loaded CatVTON (%s) in %.1f s\n", weights, time.Since(t0).Seconds())
	t1 := time.Now()
	res, err := c.Generate(models.CatVTONOptions{Person: person, Garment: garment, Mask: clothes, CropMask: cropMask, Width: W, Height: H,
		Steps: steps, Guidance: float32(guidance), Seed: sd,
		OnStep: func(i, n int) { fmt.Fprintf(os.Stderr, "\rstep %d/%d", i+1, n) }})
	fmt.Fprintln(os.Stderr)
	if err != nil {
		return err
	}
	pix := tensor.MustSlice[float32](res.Image)
	im := image.NewRGBA(image.Rect(0, 0, W, H))
	for i := range W * H {
		for ch := range 3 {
			im.Pix[4*i+ch] = uint8(math.Round(float64(pix[3*i+ch]) * 255))
		}
		im.Pix[4*i+3] = 255
	}
	if err := writePNG(out, im); err != nil {
		return err
	}
	fmt.Fprintf(os.Stderr, "generated in %.1f s; wrote %s\n", time.Since(t1).Seconds(), out)
	return nil
}

// leffaWeights are Leffa's try-on checkpoints in franciszzj/Leffa.
var leffaWeights = map[string]string{"viton_hd": "virtual_tryon.pth", "dress_code": "virtual_tryon_dc.pth"}

// tryOnLeffa runs Leffa on the person with clothes (true: repaint) at 3:4,
// size pixels tall (default 1024; the person and garment fitted on white,
// as Leffa's demo does), with the DensePose map when given, and writes the
// PNG. Leffa's demo masks with its own human parser and OpenPose; here the
// clothes parser's (or -mask's) mask stands in for it.
func tryOnLeffa(person image.Image, garmentPath, densePath string, clothes []bool, weights string, refOnce bool, out, dev string, size, steps int, guidance float64, seed string) error {
	if weights == "" {
		weights = "viton_hd"
	}
	file, ok := leffaWeights[weights]
	if !ok {
		return fmt.Errorf("-weights %q: viton_hd or dress_code", weights)
	}
	d, err := engine.PickDevice(dev)
	if err != nil {
		return err
	}
	garment, err := engine.LoadImage(garmentPath)
	if err != nil {
		return err
	}
	var dp image.Image
	if densePath != "" {
		if dp, err = engine.LoadImage(densePath); err != nil {
			return err
		}
	} else {
		fmt.Fprintln(os.Stderr, "no -densepose: Leffa runs with a blank DensePose map (lower quality)")
	}
	var sd uint64
	if seed != "" {
		if sd, err = strconv.ParseUint(seed, 10, 64); err != nil {
			return fmt.Errorf("-seed %q: %w", seed, err)
		}
	} else {
		sd = uint64(time.Now().UnixNano())
	}
	H := size / 8 * 8
	W := H * 3 / 4 / 8 * 8
	t0 := time.Now()
	l, err := models.LoadLeffa(models.LeffaLoadOptions{Weights: file}, d)
	if err != nil {
		return err
	}
	fmt.Fprintf(os.Stderr, "loaded Leffa (%s) in %.1f s\n", weights, time.Since(t0).Seconds())
	t1 := time.Now()
	res, err := l.Generate(models.LeffaOptions{Person: person, Garment: garment, Mask: clothes, DensePose: dp, Width: W, Height: H,
		Steps: steps, Guidance: float32(guidance), RefOnce: refOnce, Seed: sd,
		OnStep: func(i, n int) { fmt.Fprintf(os.Stderr, "\rstep %d/%d", i+1, n) }})
	fmt.Fprintln(os.Stderr)
	if err != nil {
		return err
	}
	pix := tensor.MustSlice[float32](res.Image)
	im := image.NewRGBA(image.Rect(0, 0, W, H))
	for i := range W * H {
		for ch := range 3 {
			im.Pix[4*i+ch] = uint8(math.Round(float64(pix[3*i+ch]) * 255))
		}
		im.Pix[4*i+3] = 255
	}
	if err := writePNG(out, im); err != nil {
		return err
	}
	fmt.Fprintf(os.Stderr, "generated in %.1f s; wrote %s\n", time.Since(t1).Seconds(), out)
	return nil
}
