package models

import (
	"fmt"
	"github.com/sushvibez/light/internal/testfix"
	"maps"
	"math/rand/v2"
	"slices"
	"strings"
	"testing"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/nn"
	"github.com/sushvibez/light/safetensors"
	"github.com/sushvibez/light/tensor"
)

const h3LoRADir = "../diffusion/testdata/minimax-h3-lora/"

// Every adapter layout on the tiny transformer, one forward against
// scripts/verify/ref_minimax_h3_lora.py: the larryvrh, Pika and diffusers
// layouts through diffusers' loader, pi-H3 against the AdaLN path replaced
// by hand. CPU and WebGPU; resident, streamed, with the AdaLN rows computed
// on the host, FP8 (against itself resident), and the base model back after
// ClearLoRAs.
func TestMiniMaxH3LoRAMatchesDiffusers(t *testing.T) {
	testfix.Need(t)
	in := h3Ref(t)
	ref, _, err := safetensors.LoadFiles([]string{h3LoRADir + "ref.safetensors"}, device.CPU())
	if err != nil {
		t.Fatal(err)
	}
	base, err := LoadMiniMaxH3PiBase(h3LoRADir + "pi-h3-base.safetensors")
	if err != nil {
		t.Fatal(err)
	}
	l := h3TinyLayout(t, in)
	for _, dev := range h3Devices() {
		t.Run(dev.String(), func(t *testing.T) {
			forward := func(m *MiniMaxH3Transformer) []float32 {
				t.Helper()
				if m.HostAdaLN() {
					if err := m.PrecomputeAdaLN([][]float32{l.Timesteps}); err != nil {
						t.Fatal(err)
					}
				}
				var x [3]*tensor.Tensor
				for i, n := range []string{"dit_video", "dit_audio", "dit_text"} {
					var err error
					if x[i], err = in[n].To(dev); err != nil {
						t.Fatal(err)
					}
				}
				v, a, err := m.Forward(x[0], x[1], x[2], l)
				if err != nil {
					t.Fatal(err)
				}
				return append(slices.Clone(h3F32(t, v)), h3F32(t, a)...)
			}
			want := func(name string) []float32 {
				return append(slices.Clone(h3F32(t, ref[name+".video"])), h3F32(t, ref[name+".audio"])...)
			}
			maxDiff := func(a, b []float32) (m float32) {
				for i := range b {
					m = max(m, a[i]-b[i], b[i]-a[i])
				}
				return
			}
			for _, o := range []MiniMaxH3TransformerLoadOptions{{}, {Stream: true, HostAdaLN: true}, {Stream: true, Resident: 1}} {
				m, err := LoadMiniMaxH3TransformerOpts(h3TinyDir+"/transformer", dev, o)
				if err != nil {
					t.Fatal(err)
				}
				b0 := forward(m)
				for _, name := range []string{"larry/minimax_h3_turbo_v4_step600_ema.safetensors", "diffusers/turbo_diffusers.safetensors",
					"pika/pika_h3_flex_turbo_4step_fl2va_lite_r32.safetensors", "pika/pika_h3_flex_turbo_2step_fl2va_lite_r32.safetensors",
					"pi/pi_h3_1_5_4step_adapter/diffusion_pytorch_model.safetensors", "pi/pi_h3_2step_adapter/diffusion_pytorch_model.safetensors"} {
					ad, err := LoadMiniMaxH3LoRA(h3LoRADir + name)
					if err != nil {
						t.Fatal(err)
					}
					if err := m.ApplyLoRA(ad, 1, base); err != nil {
						t.Fatal(err)
					}
					w := want(name)
					got := forward(m)
					md := maxDiff(got, w)
					t.Logf("stream %v (%d resident), host AdaLN %v, %s: max diff %.3g (the adapter moves %.3g)", o.Stream, o.Resident, o.HostAdaLN, name, md, maxDiff(w, b0))
					if md > 5e-6 {
						t.Errorf("%s differs by %.3g", name, md)
					}
					m.ClearLoRAs()
					if d := maxDiff(forward(m), b0); d > 0 {
						t.Errorf("%s: after ClearLoRAs the output differs from the base model's by %.3g", name, d)
					}
				}
			}
		})
	}
}

// h3WideLoRA is a random adapter on the modules of h3WideCfg that kind names
// ("": all), in diffusers' names.
func h3WideLoRA(t *testing.T, kind string) *MiniMaxH3LoRA {
	t.Helper()
	c := h3WideCfg
	rng := rand.New(rand.NewPCG(9, 10))
	ts := map[string]*tensor.Tensor{}
	add := func(name string, in, out int) {
		if kind != "" && !strings.HasSuffix(name, kind) {
			return
		}
		for _, p := range []struct {
			n    string
			r, c int
		}{{".lora_A.weight", 4, in}, {".lora_B.weight", out, 4}} {
			v := make([]float32, p.r*p.c)
			for i := range v {
				v[i] = float32(dtype.BF16FromF32(float32(0.2 * rng.NormFloat64())).ToF32())
			}
			x, err := tensor.New(v, []int{p.r, p.c}, device.CPU())
			if err != nil {
				t.Fatal(err)
			}
			ts[name+p.n] = x
		}
	}
	D, inner := c.Hidden, c.NumHeads*c.HeadDim
	for i := range c.NumLayers {
		p := fmt.Sprintf("transformer_blocks.%d.", i)
		for _, n := range []string{"attn.to_q", "attn.to_k", "attn.to_v"} {
			add(p+n, D, inner)
		}
		add(p+"attn.to_out.0", inner, D)
		add(p+"ff.net.0.proj", D, 2*c.FFNDim)
		add(p+"ff.net.2", c.FFNDim, D)
		add(p+"adaln_proj.linear", c.TimeDim, 18*D)
	}
	add("token_refiner.refiner_blocks.0.attn.to_out.0", inner, D)
	add("norm_out.linear", c.TimeDim, 2*D)
	add("context_embedder", c.TextDim, D)
	add("proj_out", D, c.PatchDim())
	ad, err := ParseMiniMaxH3LoRA(ts, nil)
	if err != nil {
		t.Fatal(err)
	}
	return ad
}

// No compute path may drop an adapter: for each kind of module alone, the
// change an adapter makes on the fused path (BF16, FP8, streamed, host
// AdaLN, row slices) and on the unfused one equals the change it makes to
// the same weights in F32, within 16-bit rounding. A path that ignored the
// module would miss it by 100 %.
func TestMiniMaxH3LoRAEveryPath(t *testing.T) {
	if !h3WithCPUKernels(t) {
		return
	}
	for _, fp8 := range []bool{false, true} {
		dir := h3WideDir(t, fp8)
		exact, err := LoadMiniMaxH3Transformer(dir, device.CPU())
		if err != nil {
			t.Fatal(err)
		}
		delta := func(m *MiniMaxH3Transformer, ad *MiniMaxH3LoRA) []float32 {
			t.Helper()
			b := h3RunWide(t, m)
			if err := m.ApplyLoRA(ad, 0.7, nil); err != nil {
				t.Fatal(err)
			}
			d := h3RunWide(t, m)
			m.ClearLoRAs()
			for i := range d {
				d[i] -= b[i]
			}
			return d
		}
		opts := map[string]MiniMaxH3TransformerLoadOptions{
			"resident":             {KeepFP8: fp8},
			"streamed":             {KeepFP8: fp8, Stream: true, Resident: 1, Slots: 2},
			"streamed, host AdaLN": {KeepFP8: fp8, Stream: true, HostAdaLN: true},
		}
		for _, kind := range []string{"", "attn.to_q", "attn.to_k", "attn.to_v", "attn.to_out.0", "ff.net.0.proj", "ff.net.2", "adaln_proj.linear", "norm_out.linear", "context_embedder", "proj_out"} {
			ad := h3WideLoRA(t, kind)
			want := delta(exact, ad)
			worst, tol := 0.0, 0.05
			if kind == "context_embedder" { // reaches the output through attention to the text rows only
				tol = 0.15
			}
			for _, name := range slices.Sorted(maps.Keys(opts)) {
				m := h3LoadWide(t, dir, opts[name])
				for _, unfused := range []string{"", "1"} {
					t.Setenv("LIGHT_H3_UNFUSED", unfused)
					if err := m.ApplyLoRA(ad, 1, nil); err != nil {
						t.Fatal(err)
					}
					x, err := tensor.Zeros(dtype.F32, []int{300, m.Cfg.Hidden}, device.CPU())
					if err != nil {
						t.Fatal(err)
					}
					if m.fusedOK(x) == (unfused == "1") {
						t.Errorf("fp8 %v, %s: fused path %v with an adapter", fp8, name, m.fusedOK(x))
					}
					m.ClearLoRAs()
					r := h3RelL2(delta(m, ad), want)
					worst = max(worst, r)
					if r > tol {
						t.Errorf("fp8 %v, %s, unfused %q, adapter on %q: its effect differs from the F32 model's by %.3g (relative L2; 1 = ignored)", fp8, name, unfused, kind, r)
					}
				}
			}
			t.Logf("fp8 %v, adapter on %q: effect within %.2g of the F32 model's on every path", fp8, kind, worst)
		}
		// Two adapters at once, and slices: the same as whole.
		m := h3LoadWide(t, dir, opts["resident"])
		for _, u := range []struct {
			kind string
			s    float32
		}{{"", 1}, {"ff.net.2", -0.5}} {
			if err := m.ApplyLoRA(h3WideLoRA(t, u.kind), u.s, nil); err != nil {
				t.Fatal(err)
			}
			if err := exact.ApplyLoRA(h3WideLoRA(t, u.kind), u.s, nil); err != nil {
				t.Fatal(err)
			}
		}
		m.FFRows = -1
		whole := h3RunWide(t, m)
		m.FFRows = 64
		if !slices.Equal(h3RunWide(t, m), whole) {
			t.Errorf("fp8 %v: sliced differs from whole with adapters", fp8)
		}
		r := h3RelL2(whole, h3RunWide(t, exact))
		t.Logf("fp8 %v: two stacked adapters, relative L2 to the F32 model %.3g", fp8, r)
		if r > 0.02 {
			t.Errorf("fp8 %v: stacked adapters differ by %.3g", fp8, r)
		}
		exact.ClearLoRAs()
	}
}

// BF16-storage loads without 16-bit compute (WebGPU's -bf16) hold the
// factors at 16 bits too; the adapter's effect stays the F32 model's.
func TestMiniMaxH3LoRAStorage16(t *testing.T) {
	ad := h3WideLoRA(t, "")
	dir := h3WideDir(t, false)
	for _, dev := range h3Devices() {
		var out [2][]float32
		for i := range out {
			var m *MiniMaxH3Transformer
			load := func() (err error) { m, err = LoadMiniMaxH3Transformer(dir, dev); return }
			err := load()
			if i == 1 {
				err = nn.WithWeightStorage16(dtype.BF16, load)
			}
			if err != nil {
				t.Fatal(err)
			}
			if err := m.ApplyLoRA(ad, 1, nil); err != nil {
				t.Fatal(err)
			}
			if has := m.Blocks[0].FF.Up.LoRA.A16 != nil; has != (i == 1) {
				t.Errorf("%v: 16-bit factors %v for storage16 %v", dev, has, i == 1)
			}
			v, a, x, l := h3WideInputs(t)
			for _, p := range []**tensor.Tensor{&v, &a, &x} {
				if *p, err = (*p).To(dev); err != nil {
					t.Fatal(err)
				}
			}
			ov, oa, err := m.Forward(v, a, x, l)
			if err != nil {
				t.Fatal(err)
			}
			out[i] = append(slices.Clone(h3F32(t, ov)), h3F32(t, oa)...)
		}
		r := h3RelL2(out[1], out[0])
		t.Logf("%v: BF16 storage vs F32 with an adapter, relative L2 %.3g", dev, r)
		if r > 0.02 {
			t.Errorf("%v: differs by %.3g", dev, r)
		}
	}
}

// What cannot be applied is refused by name, and leaves the model as it was.
func TestMiniMaxH3LoRARefusals(t *testing.T) {
	testfix.Need(t)
	z := func(shape ...int) *tensor.Tensor {
		x, err := tensor.Zeros(dtype.F32, shape, device.CPU())
		if err != nil {
			t.Fatal(err)
		}
		return x
	}
	ab := func(mod string, in, out int) map[string]*tensor.Tensor {
		return map[string]*tensor.Tensor{mod + ".lora_A.weight": z(2, in), mod + ".lora_B.weight": z(out, 2)}
	}
	fused := ab("blocks.0.attn.qkv_proj", 24, 96)
	ds := map[string]*tensor.Tensor{}
	for k, v := range fused {
		ds[strings.Replace(k, ".weight", ".default.weight", 1)] = v
	}
	extra := maps.Clone(fused)
	extra["blocks.0.attn.q_norm.weight"] = z(16)
	for _, c := range []struct {
		name, want string
		ts         map[string]*tensor.Tensor
	}{
		{"DWD", "DWD", map[string]*tensor.Tensor{"dwd_linear_head.weight": z(2, 2)}},
		{"DiffSynth", "interleaved", ds},
		{"unknown key", "q_norm", extra},
		{"another model", "not a MiniMax-H3", ab("double_blocks.0.img_attn.proj", 24, 24)},
		{"half a pi-H3 adapter", "norm_out", map[string]*tensor.Tensor{"transformer_blocks.0.adaln_proj.linear.weight": z(432, 3)}},
	} {
		if _, err := ParseMiniMaxH3LoRA(c.ts, nil); err == nil || !strings.Contains(err.Error(), c.want) {
			t.Errorf("%s: %v, want an error about %q", c.name, err, c.want)
		}
	}
	m, err := LoadMiniMaxH3Transformer(h3TinyDir+"/transformer", device.CPU())
	if err != nil {
		t.Fatal(err)
	}
	base, err := LoadMiniMaxH3PiBase(h3LoRADir + "pi-h3-base.safetensors")
	if err != nil {
		t.Fatal(err)
	}
	load := func(n string) *MiniMaxH3LoRA {
		ad, err := LoadMiniMaxH3LoRA(h3LoRADir + n)
		if err != nil {
			t.Fatal(err)
		}
		return ad
	}
	parse := func(ts map[string]*tensor.Tensor) *MiniMaxH3LoRA {
		ad, err := ParseMiniMaxH3LoRA(ts, nil)
		if err != nil {
			t.Fatal(err)
		}
		return ad
	}
	pi, larry := load("pi/pi_h3_2step_adapter/diffusion_pytorch_model.safetensors"), load("larry/minimax_h3_turbo_v4_step600_ema.safetensors")
	for _, c := range []struct {
		name, want string
		ad         *MiniMaxH3LoRA
		s          float32
		base       *MiniMaxH3PiBase
	}{
		{"pruned AdaLN", "pruned", parse(ab("blocks.0.adaln_proj.linear", 8, 432)), 1, nil},
		{"a block too many", "not in the model", parse(ab("blocks.7.mlp.fc2", 40, 24)), 1, nil},
		{"wrong width", "layer", parse(ab("blocks.1.mlp.fc2", 48, 24)), 1, nil},
		{"pi without base", "PiBase", pi, 1, nil},
		{"pi at 0.5", "strength 1", pi, 0.5, base},
	} {
		if err := m.ApplyLoRA(c.ad, c.s, c.base); err == nil || !strings.Contains(err.Error(), c.want) {
			t.Errorf("%s: %v, want an error about %q", c.name, err, c.want)
		}
	}
	if len(m.loras) != 0 || m.pi != nil || m.Blocks[0].FF.Up.LoRA != nil || m.Blocks[1].FF.Down.LoRA != nil {
		t.Error("a refused adapter left something behind")
	}
	for _, o := range [][2]*MiniMaxH3LoRA{{pi, larry}, {larry, pi}, {pi, pi}} {
		if err := m.ApplyLoRA(o[0], 1, base); err != nil {
			t.Fatal(err)
		}
		if err := m.ApplyLoRA(o[1], 1, base); err == nil {
			t.Error("two adapters that replace or change the AdaLN projections were stacked")
		}
		m.ClearLoRAs()
	}
}

// The published files' module names (read from their headers) at the real
// sizes all map onto the model, with none left over.
func TestMiniMaxH3LoRAPublishedNames(t *testing.T) {
	rows := map[string][2]int{"attn.qkv_proj": {5376, 21504}, "attn.out_proj": {7168, 5376}, "mlp.fc1": {5376, 28672},
		"mlp.fc2": {14336, 5376}, "adaln_proj.linear": {2688, 96768}, "attn.to_out.0": {7168, 5376},
		"ff.net.0.proj": {5376, 28672}, "ff.net.2": {14336, 5376}}
	b := h3Block{}
	for _, f := range []struct {
		name, p string
		mods    []string
		targets int
	}{
		{"larryvrh", "blocks.49.", []string{"attn.qkv_proj", "attn.out_proj", "mlp.fc1", "mlp.fc2", "adaln_proj.linear"}, 8},
		{"Pika", "diffusion_model.token_refiner.blocks.1.", []string{"attn.qkv_proj", "attn.out_proj", "mlp.fc1", "mlp.fc2"}, 7},
		{"pi-H3", "transformer_blocks.0.", []string{"attn.to_out.0", "ff.net.0.proj", "ff.net.2"}, 4},
		{"musubi-tuner", "lora_unet_blocks_3_", []string{"attn.qkv_proj", "attn.out_proj", "mlp.fc1", "mlp.fc2", "adaln_proj.linear"}, 8},
	} {
		ts := map[string]*tensor.Tensor{}
		for _, mod := range f.mods {
			n := f.p + mod
			if strings.HasPrefix(f.p, "lora_unet") {
				n = f.p + strings.ReplaceAll(mod, ".", "_")
			}
			for i, s := range []string{".lora_A.weight", ".lora_B.weight"} {
				shape := []int{1, rows[mod][0]}
				if i == 1 {
					shape = []int{rows[mod][1], 1}
				}
				x, err := tensor.Zeros(dtype.BF16, shape, device.CPU())
				if err != nil {
					t.Fatal(err)
				}
				ts[n+s] = x
			}
		}
		ad, err := ParseMiniMaxH3LoRA(ts, nil)
		if err != nil {
			t.Errorf("%s: %v", f.name, err)
			continue
		}
		if len(ad.Modules) != f.targets {
			t.Errorf("%s: %d layers, want %d", f.name, len(ad.Modules), f.targets)
		}
		for n := range ad.Modules {
			p := n[:strings.LastIndex(n, ".")+1]
			for _, k := range []string{"attn.", "ff.", "adaln_proj."} {
				if i := strings.Index(n, k); i >= 0 {
					p = n[:i]
				}
			}
			if _, ok := b.loraLinears(p)[n]; !ok && !strings.HasSuffix(n, h3AdaSuffix) {
				t.Errorf("%s: %s is not a layer of the model", f.name, n)
			}
		}
	}
}

// The fused path on a CUDA device with its real kernels (skipped without
// one): row slices equal the whole sequence but for the GEMMs' rounding, and
// an adapter on each kind of layer has the effect it has on the F32 weights.
func TestMiniMaxH3FusedCUDA(t *testing.T) {
	dev, err := device.CUDA(0)
	if err != nil {
		t.Skip("no CUDA")
	}
	for _, fp8 := range []bool{false, true} {
		dir := h3WideDir(t, fp8)
		exact, err := LoadMiniMaxH3Transformer(dir, device.CPU())
		if err != nil {
			t.Fatal(err)
		}
		m := h3LoadWideOn(t, dir, dev, MiniMaxH3TransformerLoadOptions{KeepFP8: fp8, Stream: true, Resident: 1, HostAdaLN: true})
		for _, kind := range []string{"", "attn.to_q", "attn.to_k", "attn.to_v", "attn.to_out.0", "ff.net.0.proj", "ff.net.2", "adaln_proj.linear"} {
			ad := h3WideLoRA(t, kind)
			var d [2][]float32
			for i, mm := range []*MiniMaxH3Transformer{m, exact} {
				mm.FFRows = -1
				b := h3RunWide(t, mm)
				if err := mm.ApplyLoRA(ad, 1, nil); err != nil {
					t.Fatal(err)
				}
				d[i] = h3RunWide(t, mm)
				if i == 0 {
					x, err := tensor.Zeros(dtype.F32, []int{300, mm.Cfg.Hidden}, dev)
					if err != nil {
						t.Fatal(err)
					}
					if !mm.fusedOK(x) {
						t.Errorf("fp8 %v, %q: the fused path does not run", fp8, kind)
					}
					mm.FFRows = 64
					r := h3RelL2(h3RunWide(t, mm), d[i])
					t.Logf("fp8 %v, %q: slices of 64 rows vs whole, relative L2 %.3g", fp8, kind, r)
					if r > 1e-3 {
						t.Errorf("fp8 %v, %q: slices differ from the whole by %.3g", fp8, kind, r)
					}
					buf, first := mm.scratch, h3RunWide(t, mm)
					if mm.scratch != buf || !slices.Equal(h3RunWide(t, mm), first) {
						t.Errorf("fp8 %v, %q: a second step makes new buffers or differs", fp8, kind)
					}
				}
				mm.ClearLoRAs()
				for j := range b {
					d[i][j] -= b[j]
				}
			}
			r := h3RelL2(d[0], d[1])
			t.Logf("fp8 %v, adapter on %q: effect within %.2g of the F32 model's", fp8, kind, r)
			if r > 0.05 {
				t.Errorf("fp8 %v, adapter on %q: effect differs by %.3g (1 = ignored)", fp8, kind, r)
			}
		}
	}
}
