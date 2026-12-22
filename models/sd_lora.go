package models

import (
	"encoding/json"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"sort"
	"strconv"
	"strings"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/hub"
	"github.com/sushvibez/light/nn"
	"github.com/sushvibez/light/safetensors"
	"github.com/sushvibez/light/tensor"
)

// Live LoRAs for the Stable Diffusion family (SD 1.x / 2.x / XL and their
// turbo / LCM variants): each adapter stays a side branch next to the UNet
// (and text encoder) layer it adapts, nn.LoRA on the linears and
// nn.ConvLoRA on the convolutions, scaled by one live weight per file
// (diffusers' set_adapters(names, adapter_weights)). Several LoRAs load at
// once; SetWeight between calls cross-fades them at no cost. MergeLoRAs
// folds the current mix into the weights when it is final.
//
// Files read: kohya ("lora_unet_down_blocks_0_..." or the original SGM
// names "lora_unet_input_blocks_4_1_...", "lora_te_" / "lora_te1_" /
// "lora_te2_", ".alpha"; conv adapters with a kxk down and 1x1 up, as
// LCM-LoRA ships), diffusers / PEFT ("unet." / "text_encoder." /
// "text_encoder_2." + lora_A / lora_B, lora.down / lora.up,
// lora_linear_layer, the old attention-processor names; alphas from
// lora_adapter_metadata). LoKr / LoHa / DoRA and LoRA biases are refused.

// SDLoRA is one LoRA file, parsed; attach it to a pipeline.
type SDLoRA struct {
	Name string
	Mix  *nn.LoRAMix
	// Skipped are keys of parts Light does not adapt (none in the files
	// above), for the record.
	Skipped []string
	mods    []*sdLoRAMod
	// attached: the layers carrying this adapter (to detach it).
	lins  []*nn.Linear
	convs []*nn.Conv2d
	te    bool // has text encoder modules (conditioning depends on Mix)
}

type sdLoRAMod struct {
	comp  string // "unet", "te1", "te2"
	name  string // dotted, or kohya's "_" form
	kohya bool
	a, b  *tensor.Tensor
	alpha float64
}

// Weight is the adapter's live weight.
func (l *SDLoRA) Weight() float64 { return l.Mix.W }

// SetWeight sets the live weight (takes effect on the next call; 0 turns
// the adapter off at no cost).
func (l *SDLoRA) SetWeight(w float64) { l.Mix.W = w }

// HasTextEncoder reports whether the file adapts a text encoder (its weight
// then changes the prompt embedding too).
func (l *SDLoRA) HasTextEncoder() bool { return l.te }

// LoadSDLoRA reads a LoRA safetensors file, or a Hub repo's
// pytorch_lora_weights.safetensors (e.g. latent-consistency/lcm-lora-sdxl;
// "repo:file" picks another file).
func LoadSDLoRA(pathOrRepo string) (*SDLoRA, error) {
	path, name := pathOrRepo, strings.TrimSuffix(filepath.Base(pathOrRepo), ".safetensors")
	if _, err := os.Stat(path); err != nil {
		name = pathOrRepo
		repo, file := pathOrRepo, "pytorch_lora_weights.safetensors"
		if i := strings.Index(repo, ":"); i > 0 {
			repo, file = repo[:i], repo[i+1:]
		}
		if strings.Count(repo, "/") != 1 {
			return nil, fmt.Errorf("lora %s: no such file", pathOrRepo)
		}
		if path, err = hub.Download(repo, "main", file); err != nil {
			return nil, fmt.Errorf("lora %s: %w", pathOrRepo, err)
		}
	}
	f, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	defer f.Close()
	ts, meta, err := safetensors.Load(f, device.CPU())
	if err != nil {
		return nil, fmt.Errorf("lora %s: %w", path, err)
	}
	l, err := ParseSDLoRA(ts, meta)
	if err != nil {
		return nil, fmt.Errorf("lora %s: %w", path, err)
	}
	l.Name, l.Mix.Name = name, name
	return l, nil
}

// sdLoRASuffixes are the factor / alpha key endings, A (down) or B (up).
var sdLoRASuffixes = []struct{ s, part string }{
	{".lora_A.weight", "A"}, {".lora_B.weight", "B"},
	{".lora_A.default.weight", "A"}, {".lora_B.default.weight", "B"},
	{".lora_down.weight", "A"}, {".lora_up.weight", "B"},
	{".lora.down.weight", "A"}, {".lora.up.weight", "B"},
	{".lora_linear_layer.down.weight", "A"}, {".lora_linear_layer.up.weight", "B"},
	{"_lora.down.weight", "A"}, {"_lora.up.weight", "B"}, // attention processors: to_q_lora.down
	{".alpha", "alpha"},
}

// ParseSDLoRA groups a LoRA state dict by module; meta is the file's
// header metadata (nil: none).
func ParseSDLoRA(ts map[string]*tensor.Tensor, meta map[string]string) (*SDLoRA, error) {
	alphas, err := sdPEFTAlphas(meta)
	if err != nil {
		return nil, err
	}
	l := &SDLoRA{Mix: &nn.LoRAMix{W: 1}}
	byKey := map[string]*sdLoRAMod{}
	for key, t := range ts {
		switch {
		case strings.Contains(key, ".lokr_") || strings.Contains(key, ".hada_"):
			return nil, fmt.Errorf("%s: LyCORIS LoKr / LoHa adapters are not supported (LoRA only)", key)
		case strings.Contains(key, "dora_scale") || strings.Contains(key, "lora_magnitude_vector"):
			return nil, fmt.Errorf("%s: DoRA adapters are not supported", key)
		case strings.Contains(key, ".lora_B.bias") || strings.Contains(key, ".lora_up.bias"):
			return nil, fmt.Errorf("%s: LoRA biases are not supported", key)
		}
		comp, mod, kohya := sdLoRAComponent(key)
		part := ""
		for _, s := range sdLoRASuffixes {
			if strings.HasSuffix(mod, s.s) {
				mod, part = strings.TrimSuffix(mod, s.s), s.part
				break
			}
		}
		if comp == "" || part == "" {
			l.Skipped = append(l.Skipped, key)
			continue
		}
		if strings.Contains(mod, ".processor.") { // attn1.processor.to_q / to_out → attn1.to_q / to_out.0
			mod = strings.Replace(mod, ".processor.", ".", 1)
			if strings.HasSuffix(mod, ".to_out") {
				mod += ".0"
			}
		}
		k := comp + "|" + mod
		m := byKey[k]
		if m == nil {
			m = &sdLoRAMod{comp: comp, name: mod, kohya: kohya}
			byKey[k] = m
		}
		switch part {
		case "A":
			m.a = t
		case "B":
			m.b = t
		case "alpha":
			v, err := scalarF64(t)
			if err != nil {
				return nil, fmt.Errorf("%s: %w", key, err)
			}
			m.alpha = v
		}
	}
	sort.Strings(l.Skipped)
	keys := make([]string, 0, len(byKey))
	for k := range byKey {
		keys = append(keys, k)
	}
	sort.Strings(keys)
	for _, k := range keys {
		m := byKey[k]
		if m.a == nil || m.b == nil {
			return nil, fmt.Errorf("module %s has A %v and B %v", m.name, m.a != nil, m.b != nil)
		}
		r := m.a.Dim(0)
		if m.b.Dim(1) != r {
			return nil, fmt.Errorf("module %s: A %v, B %v", m.name, m.a.Shape(), m.b.Shape())
		}
		if m.alpha == 0 {
			m.alpha = alphas.alpha(m.comp, m.name, float64(r))
		}
		if m.comp != "unet" {
			l.te = true
		}
		l.mods = append(l.mods, m)
	}
	if len(l.mods) == 0 {
		ex := ""
		if len(l.Skipped) > 0 {
			ex = " (keys like " + l.Skipped[0] + ")"
		}
		return nil, fmt.Errorf("no Stable Diffusion LoRA weights%s", ex)
	}
	return l, nil
}

// sdLoRAComponent splits a key's component (unet, te1, te2; "" for other
// parts) from the rest, and reports kohya's "_" spelling.
func sdLoRAComponent(key string) (comp, rest string, kohya bool) {
	k := strings.TrimPrefix(key, "base_model.model.")
	for _, p := range []struct{ pfx, comp string }{
		{"lora_unet_", "unet"}, {"lora_te1_", "te1"}, {"lora_te2_", "te2"}, {"lora_te_", "te1"},
	} {
		if strings.HasPrefix(k, p.pfx) {
			return p.comp, strings.TrimPrefix(k, p.pfx), true
		}
	}
	for _, p := range []struct{ pfx, comp string }{
		{"unet.", "unet"}, {"text_encoder_2.", "te2"}, {"text_encoder.", "te1"},
	} {
		if strings.HasPrefix(k, p.pfx) {
			return p.comp, strings.TrimPrefix(k, p.pfx), false
		}
	}
	if strings.HasPrefix(k, "lora_") || strings.HasPrefix(k, "text_") || strings.HasPrefix(k, "transformer") {
		return "", k, false
	}
	return "unet", k, false // a PEFT UNet-only file
}

// sdPEFTMeta is diffusers' lora_adapter_metadata per component: PEFT's
// LoraConfig (r, lora_alpha, rank_pattern, alpha_pattern).
type sdPEFTMeta map[string]*struct {
	R            float64            `json:"r"`
	Alpha        float64            `json:"lora_alpha"`
	AlphaPattern map[string]float64 `json:"alpha_pattern"`
	RankPattern  map[string]float64 `json:"rank_pattern"`
	RSLoRA       bool               `json:"use_rslora"`
	DoRA         bool               `json:"use_dora"`
}

func sdPEFTAlphas(meta map[string]string) (sdPEFTMeta, error) {
	raw := meta["lora_adapter_metadata"]
	if raw == "" {
		return nil, nil
	}
	var kv map[string]json.RawMessage
	if err := json.Unmarshal([]byte(raw), &kv); err != nil {
		return nil, fmt.Errorf("lora_adapter_metadata: %w", err)
	}
	// Flat "unet.lora_alpha" keys (diffusers' packed form) or nested.
	nested := map[string]map[string]json.RawMessage{}
	for k, v := range kv {
		comp, field := "unet", k
		if i := strings.Index(k, "."); i > 0 {
			comp, field = k[:i], k[i+1:]
		} else if len(v) > 0 && v[0] == '{' && (k == "unet" || strings.HasPrefix(k, "text_encoder")) {
			var sub map[string]json.RawMessage
			if json.Unmarshal(v, &sub) == nil {
				nested[k] = sub
				continue
			}
		}
		if nested[comp] == nil {
			nested[comp] = map[string]json.RawMessage{}
		}
		nested[comp][field] = v
	}
	out := sdPEFTMeta{}
	for comp, fields := range nested {
		b, err := json.Marshal(fields)
		if err != nil {
			return nil, err
		}
		c := map[string]string{"unet": "unet", "text_encoder": "te1", "text_encoder_2": "te2"}[comp]
		if c == "" {
			continue
		}
		m := out[c]
		if err := json.Unmarshal(b, &m); err != nil {
			return nil, fmt.Errorf("lora_adapter_metadata %s: %w", comp, err)
		}
		if m != nil && m.DoRA {
			return nil, fmt.Errorf("DoRA adapters are not supported")
		}
		out[c] = m
	}
	return out, nil
}

// alpha is the module's alpha (rank r when nothing says otherwise: scale 1).
func (m sdPEFTMeta) alpha(comp, mod string, r float64) float64 {
	c := m[comp]
	if c == nil || c.Alpha == 0 {
		return r
	}
	best, a := -1, c.Alpha
	for k, v := range c.AlphaPattern {
		if (mod == k || strings.HasSuffix(mod, "."+k)) && len(k) > best {
			best, a = len(k), v
		}
	}
	if c.RSLoRA {
		return a * math.Sqrt(r) // alpha / sqrt(r) as an alpha over r
	}
	return a
}

// sdLoRATarget is one adaptable layer.
type sdLoRATarget struct {
	lin  *nn.Linear
	conv *nn.Conv2d
}

// sdLoRATargets names a component's layers: diffusers' dotted names, with
// aliases (SGM names, names without a prefix) and kohya's "_" spellings
// of both mapped to them.
type sdLoRATargets struct {
	byName map[string]sdLoRATarget
	alias  map[string]string // other dotted names → canonical
	kohya  map[string]string // "_" names → canonical
}

func newSDLoRATargets() *sdLoRATargets {
	return &sdLoRATargets{byName: map[string]sdLoRATarget{}, alias: map[string]string{}, kohya: map[string]string{}}
}

func (t *sdLoRATargets) lin(name string, l *nn.Linear, aliases ...string) {
	if l != nil {
		t.add(name, sdLoRATarget{lin: l}, aliases...)
	}
}

func (t *sdLoRATargets) conv(name string, c *nn.Conv2d, aliases ...string) {
	if c != nil {
		t.add(name, sdLoRATarget{conv: c}, aliases...)
	}
}

func (t *sdLoRATargets) add(name string, tg sdLoRATarget, aliases ...string) {
	t.byName[name] = tg
	t.kohya[strings.ReplaceAll(name, ".", "_")] = name
	for _, a := range aliases {
		t.alias[a] = name
		t.kohya[strings.ReplaceAll(a, ".", "_")] = name
	}
}

func (t *sdLoRATargets) find(m *sdLoRAMod) (sdLoRATarget, bool) {
	name := m.name
	if m.kohya {
		if c, ok := t.kohya[name]; ok {
			name = c
		}
	} else if c, ok := t.alias[name]; ok {
		name = c
	}
	tg, ok := t.byName[name]
	return tg, ok
}

// loraTargets names the UNet's linears and convolutions as diffusers does,
// with the original SGM / LDM names (input_blocks, middle_block,
// output_blocks; in_layers.2, out_layers.3, emb_layers.1,
// skip_connection, op) kohya's SDXL LoRAs use.
func (m *SDUNet) loraTargets() *sdLoRATargets {
	t := newSDLoRATargets()
	t.conv("conv_in", m.ConvIn, "input_blocks.0.0")
	t.conv("conv_out", m.ConvOut, "out.2")
	t.lin("time_embedding.linear_1", m.TimeEmbed1, "time_embed.0")
	t.lin("time_embedding.linear_2", m.TimeEmbed2, "time_embed.2")
	t.lin("add_embedding.linear_1", m.AddEmbed1, "label_emb.0.0")
	t.lin("add_embedding.linear_2", m.AddEmbed2, "label_emb.0.2")
	resnet := func(p string, r *resnetBlock2D, sgm string) {
		t.conv(p+"conv1", r.Conv1, sgm+"in_layers.2")
		t.conv(p+"conv2", r.Conv2, sgm+"out_layers.3")
		t.conv(p+"conv_shortcut", r.ConvShortcut, sgm+"skip_connection")
		t.lin(p+"time_emb_proj", r.TimeEmbProj, sgm+"emb_layers.1")
	}
	attn := func(p string, a *transformer2DModel, sgm string) {
		t.lin(p+"proj_in", a.ProjIn, sgm+"proj_in")
		t.lin(p+"proj_out", a.ProjOut, sgm+"proj_out")
		for k, b := range a.Blocks {
			bp, bs := p+"transformer_blocks."+strconv.Itoa(k)+".", sgm+"transformer_blocks."+strconv.Itoa(k)+"."
			for _, at := range []struct {
				n string
				a *nn.CrossAttention
			}{{"attn1.", b.Attn1}, {"attn2.", b.Attn2}} {
				t.lin(bp+at.n+"to_q", at.a.QProj, bs+at.n+"to_q")
				t.lin(bp+at.n+"to_k", at.a.KProj, bs+at.n+"to_k")
				t.lin(bp+at.n+"to_v", at.a.VProj, bs+at.n+"to_v")
				t.lin(bp+at.n+"to_out.0", at.a.OProj, bs+at.n+"to_out.0")
			}
			t.lin(bp+"ff.net.0.proj", b.FF.GEGLU.Proj, bs+"ff.net.0.proj")
			t.lin(bp+"ff.net.2", b.FF.Out, bs+"ff.net.2")
		}
	}
	in := 1
	for i, db := range m.DownBlocks {
		p := "down_blocks." + strconv.Itoa(i) + "."
		rs, as := db.resnetsAttns()
		for j, r := range rs {
			sgm := "input_blocks." + strconv.Itoa(in) + "."
			resnet(p+"resnets."+strconv.Itoa(j)+".", r, sgm+"0.")
			if as != nil {
				attn(p+"attentions."+strconv.Itoa(j)+".", as[j], sgm+"1.")
			}
			in++
		}
		if ds := db.downsample(); ds != nil {
			t.conv(p+"downsamplers.0.conv", ds.Conv, "input_blocks."+strconv.Itoa(in)+".0.op")
			in++
		}
	}
	if m.Mid != nil {
		resnet("mid_block.resnets.0.", m.Mid.R0, "middle_block.0.")
		attn("mid_block.attentions.0.", m.Mid.Attn, "middle_block.1.")
		resnet("mid_block.resnets.1.", m.Mid.R1, "middle_block.2.")
	}
	out := 0
	for i, ub := range m.UpBlocks {
		p := "up_blocks." + strconv.Itoa(i) + "."
		rs, as := ub.resnetsAttns()
		us := ub.upsample()
		for j, r := range rs {
			sgm := "output_blocks." + strconv.Itoa(out) + "."
			resnet(p+"resnets."+strconv.Itoa(j)+".", r, sgm+"0.")
			idx := 1
			if as != nil {
				attn(p+"attentions."+strconv.Itoa(j)+".", as[j], sgm+"1.")
				idx = 2
			}
			if j == len(rs)-1 && us != nil {
				t.conv(p+"upsamplers.0.conv", us.Conv, sgm+strconv.Itoa(idx)+".conv")
			}
			out++
		}
	}
	return t
}

func (b sdDownBlock) resnetsAttns() ([]*resnetBlock2D, []*transformer2DModel) {
	if b.CA != nil {
		return b.CA.Resnets, b.CA.Attns
	}
	return b.Plain.Resnets, nil
}

func (b sdDownBlock) downsample() *downsample2D {
	if b.CA != nil {
		return b.CA.Downsample
	}
	return b.Plain.Downsample
}

func (b sdUpBlock) resnetsAttns() ([]*resnetBlock2D, []*transformer2DModel) {
	if b.CA != nil {
		return b.CA.Resnets, b.CA.Attns
	}
	return b.Plain.Resnets, nil
}

func (b sdUpBlock) upsample() *upsample2D {
	if b.CA != nil {
		return b.CA.Upsample
	}
	return b.Plain.Upsample
}

// loraTargets names the text encoder's linears as transformers does (with
// and without the "text_model." prefix).
func (m *CLIPText) loraTargets() *sdLoRATargets {
	t := newSDLoRATargets()
	for i, b := range m.Blocks {
		p := "text_model.encoder.layers." + strconv.Itoa(i) + "."
		for _, l := range []struct {
			n string
			l *nn.Linear
		}{{"self_attn.q_proj", b.Attn.QProj}, {"self_attn.k_proj", b.Attn.KProj}, {"self_attn.v_proj", b.Attn.VProj},
			{"self_attn.out_proj", b.Attn.OProj}, {"mlp.fc1", b.FC1}, {"mlp.fc2", b.FC2}} {
			t.lin(p+l.n, l.l, strings.TrimPrefix(p, "text_model.")+l.n)
		}
	}
	t.lin("text_projection", m.TextProj)
	return t
}

// sdLoRAParts are the components a pipeline exposes to LoRAs.
type sdLoRAParts struct {
	unet     *SDUNet
	te1, te2 *CLIPText
}

// attach installs every module of l on parts, at weight w.
func (l *SDLoRA) attach(p sdLoRAParts, w float64) error {
	if len(l.lins) > 0 || len(l.convs) > 0 {
		return fmt.Errorf("lora %s is already attached", l.Name)
	}
	targets := map[string]*sdLoRATargets{}
	dev := device.CPU()
	if p.unet != nil {
		targets["unet"] = p.unet.loraTargets()
		dev = p.unet.ConvIn.Weight.Device()
	}
	if p.te1 != nil {
		targets["te1"] = p.te1.loraTargets()
	}
	if p.te2 != nil {
		targets["te2"] = p.te2.loraTargets()
	}
	var missing []string
	type use struct {
		m  *sdLoRAMod
		tg sdLoRATarget
	}
	var uses []use
	for _, m := range l.mods {
		ts := targets[m.comp]
		if ts == nil {
			missing = append(missing, m.comp+":"+m.name)
			continue
		}
		tg, ok := ts.find(m)
		if !ok {
			missing = append(missing, m.comp+":"+m.name)
			continue
		}
		uses = append(uses, use{m, tg})
	}
	if len(missing) > 0 {
		ex := missing
		if len(ex) > 4 {
			ex = ex[:4]
		}
		return fmt.Errorf("lora %s: %d modules match no layer of this model (e.g. %s): a LoRA for another model?",
			l.Name, len(missing), strings.Join(ex, ", "))
	}
	l.Mix.W = w
	for _, u := range uses {
		r := u.m.a.Dim(0)
		scale := u.m.alpha / float64(r)
		a, b := u.m.a, u.m.b
		var err error
		if u.tg.lin != nil {
			if a, err = sdLoRA2D(a); err == nil {
				b, err = sdLoRA2D(b)
			}
			if err != nil {
				return fmt.Errorf("lora %s module %s: %w", l.Name, u.m.name, err)
			}
			ad, err := nn.NewLoRA(a, b, scale, dev)
			if err != nil {
				return fmt.Errorf("lora %s module %s: %w", l.Name, u.m.name, err)
			}
			ad.Mix = l.Mix
			u.tg.lin.AttachLoRA(ad)
			l.lins = append(l.lins, u.tg.lin)
			continue
		}
		if a.Rank() == 2 { // a linear adapter on a 1x1 convolution
			if a, err = a.Reshape(a.Dim(0), a.Dim(1), 1, 1); err != nil {
				return err
			}
		}
		ad, err := nn.NewConvLoRA(a, b, scale, dev)
		if err != nil {
			return fmt.Errorf("lora %s module %s: %w", l.Name, u.m.name, err)
		}
		ad.Mix = l.Mix
		if err := u.tg.conv.AttachLoRA(ad); err != nil {
			return fmt.Errorf("lora %s module %s: %w", l.Name, u.m.name, err)
		}
		l.convs = append(l.convs, u.tg.conv)
	}
	return nil
}

// sdLoRA2D is a 1x1 convolution factor (o, i, 1, 1) as a matrix.
func sdLoRA2D(t *tensor.Tensor) (*tensor.Tensor, error) {
	switch {
	case t.Rank() == 2:
		return t, nil
	case t.Rank() == 4 && t.Dim(2) == 1 && t.Dim(3) == 1:
		c, err := t.Contiguous()
		if err != nil {
			return nil, err
		}
		return c.Reshape(t.Dim(0), t.Dim(1))
	}
	return nil, fmt.Errorf("factor %v on a linear layer", t.Shape())
}

// detach removes l from every layer it was attached to.
func (l *SDLoRA) detach() {
	for _, x := range l.lins {
		x.DetachLoRA(l.Mix)
	}
	for _, c := range l.convs {
		c.DetachLoRA(l.Mix)
	}
	l.lins, l.convs = nil, nil
}

// sdMergeLoRAs folds every attached adapter of parts into the weights.
func sdMergeLoRAs(ls []*SDLoRA) error {
	seenL, seenC := map[*nn.Linear]bool{}, map[*nn.Conv2d]bool{}
	for _, l := range ls {
		for _, x := range l.lins {
			if !seenL[x] {
				seenL[x] = true
				if err := x.MergeLoRAs(); err != nil {
					return err
				}
			}
		}
		for _, c := range l.convs {
			if !seenC[c] {
				seenC[c] = true
				if err := c.MergeLoRAs(); err != nil {
					return err
				}
			}
		}
		l.lins, l.convs = nil, nil
	}
	return nil
}

// AttachLoRA installs l on the UNet and text encoder as live side branches
// at weight w (SetWeight changes it later).
func (s *StableDiffusion) AttachLoRA(l *SDLoRA, w float64) error {
	if l.HasComponent("te2") {
		return fmt.Errorf("lora %s adapts a second text encoder: an SDXL LoRA", l.Name)
	}
	if err := l.attach(sdLoRAParts{unet: s.UNet, te1: s.TextEncoder}, w); err != nil {
		l.detach()
		return err
	}
	s.loras = append(s.loras, l)
	return nil
}

// DetachLoRA removes l.
func (s *StableDiffusion) DetachLoRA(l *SDLoRA) {
	l.detach()
	s.loras = sdDrop(s.loras, l)
}

// LoRAs are the attached LoRAs.
func (s *StableDiffusion) LoRAs() []*SDLoRA { return s.loras }

// MergeLoRAs folds the attached LoRAs, at their current weights, into the
// weights (faster calls; the mix is then fixed until the model reloads).
func (s *StableDiffusion) MergeLoRAs() error {
	err := sdMergeLoRAs(s.loras)
	s.loras = nil
	return err
}

// AttachLoRA installs l on the UNet and both text encoders as live side
// branches at weight w.
func (s *StableDiffusionXL) AttachLoRA(l *SDLoRA, w float64) error {
	if err := l.attach(sdLoRAParts{unet: s.UNet, te1: s.TextEncoder1, te2: s.TextEncoder2}, w); err != nil {
		l.detach()
		return err
	}
	s.loras = append(s.loras, l)
	return nil
}

// DetachLoRA removes l.
func (s *StableDiffusionXL) DetachLoRA(l *SDLoRA) {
	l.detach()
	s.loras = sdDrop(s.loras, l)
}

// LoRAs are the attached LoRAs.
func (s *StableDiffusionXL) LoRAs() []*SDLoRA { return s.loras }

// MergeLoRAs folds the attached LoRAs into the weights.
func (s *StableDiffusionXL) MergeLoRAs() error {
	err := sdMergeLoRAs(s.loras)
	s.loras = nil
	return err
}

// HasComponent reports whether l adapts comp ("unet", "te1", "te2").
func (l *SDLoRA) HasComponent(comp string) bool {
	for _, m := range l.mods {
		if m.comp == comp {
			return true
		}
	}
	return false
}

func sdDrop(ls []*SDLoRA, l *SDLoRA) []*SDLoRA {
	out := ls[:0]
	for _, x := range ls {
		if x != l {
			out = append(out, x)
		}
	}
	return out
}
