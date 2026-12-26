package models

import (
	"encoding/json"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"testing"
	"time"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/safetensors"
	"github.com/sushvibez/light/tensor"
)

// TestMistral5RealMatchesRelease checks Mistral 5 Nano on its real weights
// (mistralai/NemoChonk-Nano-95B-A7B-Preview; LIGHT_MISTRAL5_DIR) against the
// release's vLLM fork run on CUDA (scripts/verify/ref_mistral5_real.py;
// LIGHT_MISTRAL5_REF names its output folder), on the CPU:
//   - each block teacher-forced: the reference's streams before it in,
//     its mixer, feed-forward and routed outputs and the change it makes to
//     the streams against the reference's (relative RMS);
//   - Light's own prefill: the streams after every block, the final hidden
//     states and the last token's logits (top-1);
//   - greedy decoding through Mistral5Cache: each token, and each step's
//     logits while the tokens agree.
func TestMistral5RealMatchesRelease(t *testing.T) {
	refDir, dir := os.Getenv("LIGHT_MISTRAL5_REF"), os.Getenv("LIGHT_MISTRAL5_DIR")
	if refDir == "" || dir == "" {
		t.Skip("LIGHT_MISTRAL5_REF / LIGHT_MISTRAL5_DIR not set (scripts/verify/ref_mistral5_real.py)")
	}
	raw, err := os.ReadFile(filepath.Join(refDir, "ref.json"))
	if err != nil {
		t.Fatal(err)
	}
	var meta struct {
		IDs    []int64 `json:"ids"`
		Greedy []int64 `json:"greedy"`
		Text   string  `json:"greedy_text"`
	}
	if err := json.Unmarshal(raw, &meta); err != nil {
		t.Fatal(err)
	}
	ref, _, err := safetensors.LoadFiles([]string{filepath.Join(refDir, "ref.safetensors")}, device.CPU())
	if err != nil {
		t.Fatal(err)
	}
	vals := func(name string) []float32 {
		x, ok := ref[name]
		if !ok {
			t.Fatalf("ref has no %s", name)
		}
		c, err := x.Contiguous()
		if err != nil {
			t.Fatal(err)
		}
		return tensor.MustSlice[float32](c)
	}
	t0 := time.Now()
	m, err := LoadMistral5(dir, device.CPU())
	if err != nil {
		t.Fatal(err)
	}
	t.Logf("loaded in %v", time.Since(t0).Round(time.Second))
	T, D := len(meta.IDs), m.Cfg.Hidden
	host := func(x *tensor.Tensor) []float32 {
		c, err := x.Contiguous()
		if err != nil {
			t.Fatal(err)
		}
		return append([]float32(nil), tensor.MustSlice[float32](c)...)
	}
	mk := func(v []float32) *tensor.Tensor {
		x, err := tensor.New(v, []int{1, T, D}, device.CPU())
		if err != nil {
			t.Fatal(err)
		}
		return x
	}
	// The reference's streams (T, 3·D) as three (1, T, D) tensors.
	split := func(v []float32) []*tensor.Tensor {
		out := make([]*tensor.Tensor, 3)
		for s := range 3 {
			p := make([]float32, T*D)
			for r := range T {
				copy(p[r*D:(r+1)*D], v[r*3*D+s*D:r*3*D+(s+1)*D])
			}
			out[s] = mk(p)
		}
		return out
	}
	join := func(st []*tensor.Tensor) []float32 {
		out := make([]float32, T*3*D)
		for s, x := range st {
			v := host(x)
			for r := range T {
				copy(out[r*3*D+s*D:r*3*D+(s+1)*D], v[r*D:(r+1)*D])
			}
		}
		return out
	}

	emb, err := m.EmbedIDs(meta.IDs)
	if err != nil {
		t.Fatal(err)
	}
	if e := relRMS(host(emb), vals("embed")); e > 1e-6 {
		t.Errorf("embedding: rel %.3g", e)
	}
	embStreams := func() []float32 {
		v := host(emb)
		out := make([]float32, T*3*D)
		for r := range T {
			for s := range 3 {
				copy(out[r*3*D+s*D:], v[r*D:(r+1)*D])
			}
		}
		return out
	}()

	// Teacher-forced blocks.
	probes := map[string][]float32{}
	m.Probe = func(i int, name string, x *tensor.Tensor) { probes[name] = host(x) }
	worst := 0.0
	for i := range m.Blocks {
		in := embStreams
		if i > 0 {
			in = vals(fmt.Sprintf("block%d.streams", i-1))
		}
		clear(probes)
		st, err := m.Block(i, split(in), nil, 0, &Mistral5State{})
		if err != nil {
			t.Fatal(err)
		}
		want := vals(fmt.Sprintf("block%d.streams", i))
		got := join(st)
		dg, dw := make([]float32, len(got)), make([]float32, len(got))
		for j := range got {
			dg[j], dw[j] = got[j]-in[j], want[j]-in[j]
		}
		line := fmt.Sprintf("block %2d %-5s %-5s update rel %.4f", i, map[bool]string{true: "GDP", false: "MQA"}[m.Blocks[i].Spec.Linear], m.Blocks[i].Spec.FFN, relRMS(dg, dw))
		worst = max(worst, relRMS(dg, dw))
		for _, n := range []string{"mixer", "ffn", "routed"} {
			if p, ok := probes[n]; ok {
				if _, has := ref[fmt.Sprintf("block%d.%s", i, n)]; has {
					line += fmt.Sprintf("  %s %.4f", n, relRMS(p, vals(fmt.Sprintf("block%d.%s", i, n))))
				}
			}
		}
		t.Log(line)
	}
	m.Probe = nil
	t.Logf("teacher-forced: worst block update rel %.4f", worst)
	if worst > 0.1 {
		t.Errorf("a teacher-forced block's update is off by %.3f relative", worst)
	}

	// Light's own prefill.
	tok, err := tensor.New(meta.IDs, []int{1, T}, device.CPU())
	if err != nil {
		t.Fatal(err)
	}
	m.Trace = func(i int, st []*tensor.Tensor) {
		if i%8 == 7 || i == len(m.Blocks)-1 {
			t.Logf("free run: streams after block %d rel %.4f", i, relRMS(join(st), vals(fmt.Sprintf("block%d.streams", i))))
		}
	}
	t0 = time.Now()
	c := m.NewCache()
	h, err := m.Hidden(tok, c)
	if err != nil {
		t.Fatal(err)
	}
	m.Trace = nil
	t.Logf("prefill of %d tokens in %v", T, time.Since(t0).Round(time.Millisecond))
	if _, ok := ref["hidden"]; ok {
		t.Logf("final hidden rel %.4f", relRMS(host(h), vals("hidden")))
	}
	last, err := h.Narrow(1, T-1, 1)
	if err != nil {
		t.Fatal(err)
	}
	refLogits := vals("logits")
	V := m.Cfg.Vocab
	step := func(x *tensor.Tensor) []float32 {
		y, err := m.Output.Forward(x)
		if err != nil {
			t.Fatal(err)
		}
		return host(y)
	}
	lg := step(last)
	var got []int64
	agree := true
	for s := range meta.Greedy {
		want := refLogits[s*V : (s+1)*V]
		next := argmax32(lg)
		if agree {
			t.Logf("step %2d: token %d (ref %d) logits rel %.4f, ref margin %.3f", s, next, meta.Greedy[s], relRMS(lg, want), margin32(want))
		}
		got = append(got, int64(next))
		if int64(next) != meta.Greedy[s] {
			if agree {
				t.Errorf("greedy token %d: Light %d, reference %d (reference margin %.3f)", s, next, meta.Greedy[s], margin32(want))
			}
			agree = false
		}
		if s == len(meta.Greedy)-1 {
			break
		}
		nt, err := tensor.New([]int64{meta.Greedy[s]}, []int{1, 1}, device.CPU())
		if err != nil {
			t.Fatal(err)
		}
		hs, err := m.Hidden(nt, c)
		if err != nil {
			t.Fatal(err)
		}
		lg = step(hs)
	}
	t.Logf("greedy (teacher-forced on the reference's tokens): Light %v\nreference %v %q", got, meta.Greedy, meta.Text)
}

// margin32 is the top logit's lead over the runner-up.
func margin32(v []float32) float64 {
	a, b := math.Inf(-1), math.Inf(-1)
	for _, x := range v {
		f := float64(x)
		if f > a {
			a, b = f, a
		} else if f > b {
			b = f
		}
	}
	return a - b
}
