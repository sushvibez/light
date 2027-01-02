package cli

// The help (cli/help.go) of the 3D, vision and image-tool commands: their
// sections, summaries, flag groups and one-line flag help. The flags' full
// help stays in each command's file (light help <command> flags).

func init() {
	// ---- 3D and motion

	addHelp("idol", &cmdHelp{
		section: "3D and motion",
		summary: "one image of an object to a 3D Gaussian splat (IDOL)",
		groups: []flagGroup{
			{"3D output", "num-gaussians views mode"},
			{"sampling", "shift"},
			{groupModel, "dinov3 flux-vae"},
		},
		short: map[string]string{
			"dinov3": "DINOv3 encoder repo or folder (default: config.json's, facebook/dinov3-vith16plus..., gated)",
		},
	})

	addHelp("triposplat", &cmdHelp{
		section: "3D and motion",
		summary: "one image of an object to a 3D Gaussian splat (TripoSplat)",
		groups: []flagGroup{
			{"3D output", "num-gaussians splat views"},
			{"sampling", "shift"},
		},
		short: map[string]string{
			"repo": "TripoSplat weights: a Hub repo or a folder with its layout (diffusion_models/, vae/, ...)",
		},
	})

	addHelp("trellis", &cmdHelp{
		section: "3D and motion",
		summary: "one cut-out image to a 3D Gaussian splat and mesh (TRELLIS)",
		groups: []flagGroup{
			{"3D output", "mesh views"},
			{"input", "matte preprocessed"},
			{"sampling", "ss-steps ss-cfg slat-steps slat-cfg"},
			{groupModel, "dinov2"},
		},
		short: map[string]string{
			"dinov2": "DINOv2 encoder repo or folder (default: facebook/dinov2-with-registers-large)",
			"matte":  "BiRefNet weights for images without transparency (empty: refuse such images)",
			"mesh":   "also decode a triangle mesh (FlexiCubes) into this .obj, .ply or .glb (vertex colours)",
			"o":      "output PLY (default: <image name>.ply); the encoder's input goes beside it as <name>_input.png",
		},
	})

	addHelp("flito", &cmdHelp{
		section: "3D and motion",
		summary: "one image of an object to 3D Gaussians (Apple FLiTo, research)",
		groups: []flagGroup{
			{"3D output", "mesh mesh-cells mesh-voxel views"},
			{"input", "matte decontaminate"},
			{"sampling", "solver"},
			{groupModel, "dinov2 trellis"},
		},
		short: map[string]string{
			"ckpt":          "checkpoint: flito_1step, flito_4step_mfinit, flito_4step_dmdinit, flito_teacher_fm or a .ckpt",
			"decontaminate": "with a removed background: replace colours by the estimated foreground (off by default)",
			"matte":         "background remover for opaque images (default briaai/RMBG-2.0); none refuses them",
			"mesh":          "also write the tokenizer's FlexiCubes mesh, coloured from the Gaussians: .glb, .obj or .ply",
			"mesh-cells":    "the mesh's cells: finetuned (the demo's voxel decoder, 1.1 GB) or original",
			"o":             "output PLY (default: <image name>.ply); the conditioning image goes beside it",
		},
	})

	meshShort := map[string]string{
		"faces": "decimate to at most this many faces (0: keep the full mesh), colours re-sampled",
		"matte": "BiRefNet weights for images without transparency (empty: refuse such images)",
		"o":     "output mesh .glb, .obj or .ply with vertex colours (default: <image name>.glb)",
	}
	addHelp("trellis2", &cmdHelp{
		section: "3D and motion",
		summary: "one image to a mesh with PBR colours (TRELLIS.2)",
		groups: []flagGroup{
			{"3D output", "type faces fill-holes"},
			{"input", "matte preprocessed"},
			{"sampling", "ss-steps ss-cfg shape-steps shape-cfg tex-steps tex-cfg"},
			{groupModel, "dinov3"},
		},
		short: mergeShort(meshShort, map[string]string{
			"dinov3": "DINOv3 encoder repo or folder (default: facebook/dinov3-vitl16-pretrain-lvd1689m, gated)",
		}),
	})

	addHelp("pixal3d", &cmdHelp{
		section: "3D and motion",
		summary: "one image to a pixel-aligned mesh with PBR colours (Pixal3D)",
		groups: []flagGroup{
			{"3D output", "type faces fill-holes mesh-scale"},
			{"camera", "fov distance"},
			{"input", "matte preprocessed"},
			{"sampling", "ss-steps ss-cfg shape-steps shape-cfg tex-steps tex-cfg max-tokens"},
			{groupModel, "dinov3 naf"},
		},
		short: mergeShort(meshShort, map[string]string{
			"dinov3":   "DINOv3 ViT-L/16 repo or folder (default: the ungated copy Pixal3D's inference.py uses)",
			"distance": "camera distance (default: derived from -fov, framing the object across the image)",
			"fov":      "horizontal field of view in radians (not estimated; try 0.2 when the result looks distorted)",
			"naf":      "NAF upsampler weights: naf_release.pth or a .safetensors (default: in the -repo folder)",
		}),
	})

	addHelp("direct3d", &cmdHelp{
		section: "3D and motion",
		summary: "refine a coarse mesh into a detailed one from an image (Direct3D)",
		groups: []flagGroup{
			{"3D output", "coarse faces res"},
			{"input", "matte"},
			{"sampling", "max-tokens views"},
			{groupModel, "dinov3"},
		},
		short: map[string]string{
			"coarse": "the coarse mesh aligned with the image, .obj or .ply (required)",
			"dinov3": "DINOv3 ViT-H+/16 repo or folder (default: model_index.json's, gated)",
			"matte":  "BiRefNet weights that cut the object out; empty: use the image's own alpha",
			"o":      "output mesh .glb, .obj or .ply (default: <image name>.glb)",
			"repo":   "weights: a Hub repo or folder (model_index.json, shape_transformers_<res>/)",
		},
	})

	addHelp("anigen", &cmdHelp{
		section: "3D and motion",
		summary: "one image to a rigged mesh: GLB with skeleton and skin (AniGen)",
		groups: []flagGroup{
			{"rig and mesh", "joints joints-density simplify smooth-iters no-fill-holes no-filter-skin no-smooth-skin"},
			{"input", "matte"},
			{"sampling", "ss-flow ss-steps ss-cfg slat-flow slat-steps slat-cfg"},
			{groupModel, "dinov2"},
		},
		short: map[string]string{
			"dinov2":  "DINOv2 encoder repo or folder (default: facebook/dinov2-with-registers-large)",
			"matte":   "BiRefNet weights for images without transparency (empty: refuse such images)",
			"o":       "output GLB with skeleton and skin weights (default: <image name>.glb)",
			"ss-flow": "sparse-structure flow variant: ss_flow_solo, ss_flow_duet or ss_flow_epic (no epic LoRA)",
		},
	})

	addHelp("nedo", &cmdHelp{
		section: "3D and motion",
		summary: "simulate cloth falling and draping (NeDO learned solver)",
		groups: []flagGroup{
			{"simulation", "sheet pin ground no-ground iterations"},
			{"output frames", "every format"},
		},
		short: map[string]string{
			"pin": "pinned vertices: none, top (the highest) or corners (two corners of one edge; sheet default)",
		},
	})

	addHelp("motion", &cmdHelp{
		section: "3D and motion",
		summary: "fill a gap in a motion clip, BVH or G1 CSV (MotionBricks)",
		groups: []flagGroup{
			{"in-betweening", "from to targets heading only tokens no-correction rig"},
		},
	})

	addHelp("meshfm", &cmdHelp{
		section: "3D and motion",
		summary: "per-point shape features of a mesh into an .npy (MeshFM)",
		groups: []flagGroup{
			{"sampling and output", "mode n num-query points pca"},
		},
		short: map[string]string{
			"mode":    "where to read features: vertex (the file's vertices), face (centroids) or surface (samples)",
			"pca":     "also write a .ply coloured by a 3-component PCA of the features",
			"weights": "MeshFM weights: the released meshfm.pth or a .safetensors with its names",
		},
	})

	addHelp("loopmap", &cmdHelp{
		section: "3D and motion",
		summary: "cameras and a point cloud from views of one scene (LoopMap)",
		groups: []flagGroup{
			{"reconstruction", "stride stretch cutoff"},
		},
		short: map[string]string{
			"model": "LoopMap weights: a repo or folder with model.safetensors, or a file (non-commercial, gated)",
		},
	})

	// ---- image

	addHelp("dimoo", &cmdHelp{
		section: "image",
		summary: "text to image, editing, inpainting and image questions (DiMOO)",
		desc:    "Lumina-DiMOO, one masked-diffusion model over text and image tokens: text to image,\nimage editing, in- and outpainting, and questions about an image (-ask).",
		groups: []flagGroup{
			{"editing", "edit-type paint mask-w mask-h cfg-image"},
			{"questions", "ask max-tokens temperature"},
			{"sampling", "block"},
		},
		short: map[string]string{
			"edit-type": "with -image: the release's task (edit, canny_pred, depth_control, subject_driven, ...)",
			"paint":     "with -image: inpaint (redraw a centred -mask-w x -mask-h rectangle) or outpaint (all but it)",
			"seed":      "noise seed (PyTorch's CPU generator, so the release on the CPU matches); 0 draws one",
		},
	})

	addHelp("tryon", &cmdHelp{
		section: "image",
		summary: "virtual try-on: a person redrawn wearing a garment",
		desc:    "Virtual try-on: the person redrawn wearing the garment (default FLUX.2 klein 4B + a try-on\nLoRA; other try-on models with -model: light help tryon models).",
		groups: []flagGroup{
			{"garment", "part length class desc subject"},
			{"mask and pose", "parser mask-style grow agnostic densepose pose"},
			{"model options", "clip vae ref-once repaint no-adacn overlap slice"},
		},
		short: map[string]string{
			"bf16":        "idm-vton / stableviton: their UNets (and encoders) in BF16, half the memory (default F32)",
			"class":       "omnitry: what is tried on (top clothes, dress, shoe, earrings, glasses, bag, hat, ...)",
			"densepose":   "leffa, stableviton, idm-vton: the person's DensePose map (catv2ton: a DensePose video)",
			"guidance":    "guidance scale (default: the -model's; light help tryon flags lists each)",
			"length":      "-part top: how far down the new top reaches: hip, thigh, knee or auto",
			"mask-style":  "-part top: catvton (CatVTON's own mask recipe) or simple (parser's top and arms, -grow)",
			"model":       "try-on model: klein (default), omnitry, catvton, leffa, ootd, ... (light help tryon models)",
			"part":        "with one garment: top or bottom replaces only that part (default: the whole outfit)",
			"pose":        "fitdit: the person's DWPose skeleton image (not a DensePose map)",
			"ref-once":    "leffa: run the reference UNet once at the middle step (about 30% faster)",
			"repaint":     "stableviton, catv2ton: keep the person's pixels outside the clothes mask",
			"repo":        "FLUX.2 klein pipeline (ootd, fitdit, idm-vton: their repo or folder)",
			"subject":     "klein9b-* / qwen-edit-tryon: who is dressed, in the default prompt (woman or man)",
			"transformer": "klein9b-* / qwen-edit-tryon: the transformer from this folder or .safetensors file",
			"vae":         "stableviton: an AutoencoderKL checkpoint (ldm naming) instead of the one in -ckpt",
			"weights":     "catvton, leffa, catv2ton: which attention weights (light help tryon models)",
		},
		topics: []helpTopic{
			{name: "models", summary: "the -model try-on models, their licences and needs",
				text:  "light tryon -model <name> picks the try-on model; each flag below says which models it serves.",
				flags: "model weights guidance densepose pose repo transformer bf16"},
		},
	})

	addHelp("matte", &cmdHelp{
		section: "image",
		summary: "cut the main object out into transparent PNGs (BiRefNet)",
		groups: []flagGroup{
			{"output", "bg crop square dir"},
			{groupModel, "matte"},
		},
		short: map[string]string{
			"bg":    "fill the background with white, black or #rrggbb (default: transparent)",
			"crop":  "crop to the object with this margin, a fraction of its larger side (e.g. 0.05)",
			"matte": "BiRefNet weights: repo, folder or .safetensors (RMBG-2.0: gated, non-commercial)",
		},
	})

	addHelp("upscale", &cmdHelp{
		section: "image",
		summary: "super-resolution of images and frame folders (ESRGAN, TecoGAN)",
		desc:    "Per-frame super-resolution (FSRCNN, ESPCN, Real-ESRGAN compact) into a PNG, temporal\n(TecoGAN, FRVSR) over a folder of frames, diffusion (Kandinsky); -bench: ms per 1080p frame.",
		groups: []flagGroup{
			{"upscaling", "scale overlap warmup creativity t"},
			{"video (kandinsky-6-vsr)", "vsr-scale vsr-overlap vsr-bf16"},
			{groupAdvanced, "replay"},
		},
		short: map[string]string{
			"bench":      "time N frames back to back on a synthetic frame (-bench-size) instead of upscaling",
			"bf16":       "kandinsky-imagesr: keep the transformer in BF16 as released; false loads F32 (~16 GB)",
			"conv16":     "temporal models on CUDA: f16 or bf16 convolutions on tensor cores (default F32)",
			"creativity": "kandinsky-imagesr: 0 to 8, how freely detail is redrawn (default 4)",
			"model":      "fsrcnn-x2..4, espcn-x2..4, realesr-*, srvgg, tecogan-*, frvsr-*, kandinsky-imagesr, kandinsky-6-vsr",
			"replay":     "with -bench on webgpu: also time recorded, replayed frames (one submit each)",
			"t":          "kandinsky-imagesr: raw one-step timestep in place of -creativity (a baked one)",
			"warmup":     "temporal models: first run frames N..1 to settle the recurrence (outputs dropped)",
		},
	})

	addHelp("stylize", &cmdHelp{
		section: "image",
		summary: "style transfer: AdaIN, or blendable conditional-norm styles",
		desc:    "Style transfer: AdaIN with any style image, or one conditional-instance-norm network\nwith N blendable styles; -bench for ms per 1080p frame.",
		groups: []flagGroup{
			{"style", "style styles mix alpha blend"},
			{groupModel, "vgg decoder"},
			{groupAdvanced, "replay"},
		},
		short: map[string]string{
			"bench":   "time N frames back to back on a synthetic frame (-bench-size) instead of stylizing",
			"replay":  "with -bench on webgpu: also time recorded, replayed frames (one submit each)",
			"size":    "resize images so the shorter side is this (bicubic; 0: as they are)",
			"weights": "cin: the TransformerNet state dict (.model or pytorch/examples .pth)",
		},
	})

	// ---- vision

	addHelp("classify", &cmdHelp{
		section: "vision",
		summary: "zero-shot (CLIP, SigLIP), ImageNet or Kinetics classification",
		groups: []flagGroup{
			{"labels and output", "labels template k heads"},
		},
	})

	addHelp("vision", &cmdHelp{
		section: "vision",
		summary: "captions, boxes, OCR, grounding (Florence-2, Mirage, Moondream)",
		desc:    "Captions, object boxes, OCR, phrase grounding and region tasks on an image (Florence-2);\nscene, objects, masks, text and forms as JSON (-model mirage); Moondream 2 with -model moondream.",
		groups: []flagGroup{
			{"task", "task region"},
			{"decoding", "beams max-tokens temp top-p no-repeat-ngram length"},
			{"mirage", "form fields sections max-objects max-text-lines conf text-conf mask-format mask-threshold raw"},
		},
		short: map[string]string{
			"form":  "mirage: fill a form: JSON (or @file) of fields with enum, integer or string schemas",
			"model": "Florence-2 repo or folder (default base), mirage, or moondream (or a folder of either)",
			"task":  "caption, detailed, od, ocr, ground, refseg, ... or a task token; Moondream: caption, query, ...",
			"text":  "the task's input: caption for ground, expression for refseg / ovd; Moondream: question or object",
		},
	})

	addHelp("ground", &cmdHelp{
		section: "vision",
		summary: "detect, point, count, OCR boxes and mattes as JSON (WeVisOne, ...)",
		groups: []flagGroup{
			{"task", "task query ref-boxes mode"},
			{"mattes", "mask-png no-masks decoder"},
			{"decoding", "max-tokens temp top-p repetition-penalty token-limit"},
		},
		short: map[string]string{
			"dtype":    "f32, bf16, w16 or q8_0 weights (default: bf16 on the GPU, w16 on the CPU and WebGPU)",
			"mask-png": "write the mattes as grayscale PNGs: their union here, <name>-<i>.png each one",
			"mode":     "LocateAnything decoding: hybrid (parallel with fallback), fast (parallel) or slow",
			"query":    "what to find: labels, a phrase, the text for ocr_grounding or the object to count",
			"task":     "detection, referring, point, count_box, segmentation, matting, ocr, ... (see flags topic)",
		},
	})

	addHelp("segment", &cmdHelp{
		section: "vision",
		summary: "promptable (SAM) or semantic (torchvision) segmentation masks",
		groups: []flagGroup{
			{"prompts", "point neg box single"},
		},
		short: map[string]string{
			"weights": "torchvision semantic segmentation state_dict for -model (deeplabv3_*, fcn_*, lraspp_*)",
		},
	})

	addHelp("detect", &cmdHelp{
		section: "vision",
		summary: "COCO object detection as JSON (torchvision R-CNN, SSD, ...)",
		groups: []flagGroup{
			{"detection", "score masks mask-threshold min-size max-size"},
		},
	})

	addHelp("flow", &cmdHelp{
		section: "vision",
		summary: "optical flow between two frames as a colour PNG (RAFT)",
		groups: []flagGroup{
			{"flow", "iters npy flo"},
		},
	})

	addHelp("depth", &cmdHelp{
		section: "vision",
		summary: "monocular relative depth into a PNG (Depth-Anything V2)",
	})
}

// mergeShort returns a new map with a's entries, then b's.
func mergeShort(a, b map[string]string) map[string]string {
	m := make(map[string]string, len(a)+len(b))
	for k, v := range a {
		m[k] = v
	}
	for k, v := range b {
		m[k] = v
	}
	return m
}
