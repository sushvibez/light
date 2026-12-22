package diffusion

import (
	"fmt"
	"math"
	"path/filepath"
	"slices"
	"sort"
	"testing"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/npy"
	"github.com/sushvibez/light/safetensors"
	"github.com/sushvibez/light/tensor"
)

// ltx23Diag is the teacher pass's diagnosis of a per-step velocity error
// (TestLTX23RealMatchesDiffusers, mode "one"): which side is off, and
// where.
//
// Always: Light's teacher velocities go to light_teacher.npz (v<2g> video
// (1, S, 128), v<2g+1> audio, as the reference's keys) and every step logs
// the video error per latent frame, its worst channels and tokens, and the
// step-to-step change of each side's velocity (in steps 1-4 sigma moves by
// 0.00625 and the inputs by under 1%, so a smooth model's velocity barely
// changes: the side whose velocity jumps is the noisy one).
//
// With ref_diag.safetensors (ref_ltx2_23_real.py with LTX_REF_DIAG=1,
// scripts/verify/ltx2_23_diag.py): every step against diffusers' own
// transformer with F32 activations (vf32_<g>: Light's arithmetic), so the
// BF16 reference's error and Light's are measured against the same
// yardstick (ltx23Teacher then holds the per-step bars against it); and
// at step LTX_DIAG_STEP the hidden states after the listed
// blocks against the BF16 (blk<i>_v / _a) and F32-activation (blkf32_<i>_v
// / _a) passes, which locates the block where Light parts from both.
type ltx23Diag struct {
	t       *testing.T
	r       *imageReal
	step    int   // 0-based diag step, -1 without ref_diag
	blocks  []int // blocks the reference dumped
	want    map[int]bool
	lightV  map[int][]float32 // block -> Light's video hidden states at step
	lightA  map[int][]float32
	F, H, W int // latent grid of the video tokens (0: unknown)
}

func newLTX23Diag(t *testing.T, r *imageReal) *ltx23Diag {
	d := &ltx23Diag{t: t, r: r, step: -1, want: map[int]bool{}, lightV: map[int][]float32{}, lightA: map[int][]float32{}}
	if r.meta.Width%32 == 0 && r.meta.Height%32 == 0 {
		if fr := r.RawInt("frames", 0); fr > 0 && (fr-1)%8 == 0 {
			d.F, d.H, d.W = (fr-1)/8+1, r.meta.Height/32, r.meta.Width/32
		}
	}
	n := ltx23LoadDiag(t, r)
	if n == 0 {
		t.Log("teacher diag: no ref_diag.safetensors (LTX_REF_DIAG=1 for ref_ltx2_23_real.py): no F32-activation yardstick, no block dumps")
		return d
	}
	meta, _ := r.raw["diag"].(map[string]any)
	if s, ok := meta["step"].(float64); ok {
		d.step = int(s) - 1
	}
	if bs, ok := meta["blocks"].([]any); ok {
		for _, b := range bs {
			if f, ok := b.(float64); ok {
				d.blocks = append(d.blocks, int(f))
				d.want[int(f)] = true
			}
		}
	}
	if e, ok := meta["error"].(string); ok {
		t.Logf("teacher diag: the reference's diag pass failed: %s", e)
	}
	t.Logf("teacher diag: ref_diag.safetensors, %d tensors, block dumps at step %d: %v", n, d.step+1, d.blocks)
	return d
}

// ltx23LoadDiag merges the reference's ref_diag.safetensors (LTX_REF_DIAG=1)
// into r.ref, once, and returns how many tensors it held (0 without it).
func ltx23LoadDiag(t *testing.T, r *imageReal) int {
	t.Helper()
	if r.diagTried {
		return r.diagN
	}
	r.diagTried = true
	f := filepath.Join(r.dir, "ref_diag.safetensors")
	if !fileExists(f) {
		return 0
	}
	extra, _, err := safetensors.LoadFiles([]string{f}, device.CPU())
	if err != nil {
		t.Errorf("ref_diag.safetensors: %v", err)
		return 0
	}
	for k, v := range extra {
		r.ref[k] = v
	}
	r.diagN = len(extra)
	return r.diagN
}

// ltx23TeacherF32 returns Light's teacher velocity errors against the
// reference's F32-activation calls (vf32_<g>, avf32_<g>), nil unless the
// reference has them for all n steps.
func ltx23TeacherF32(r *imageReal, n int, vel func(g int) (v, a []float32)) (video, audio []float64) {
	video, audio = make([]float64, n), make([]float64, n)
	for g := range n {
		f, fa := r.refF32(fmt.Sprintf("vf32_%d", g)), r.refF32(fmt.Sprintf("avf32_%d", g))
		lv, la := vel(g)
		if f == nil || fa == nil || len(f) != len(lv) || len(fa) != len(la) {
			return nil, nil
		}
		video[g], audio[g] = diagRel(lv, f), diagRel(la, fa)
	}
	return video, audio
}

// block is ltx2Teach.block: keeps Light's hidden states after the dumped
// blocks at the diag step.
func (d *ltx23Diag) block(g, bi int, x, ax *tensor.Tensor) {
	if g != d.step || !d.want[bi] {
		return
	}
	v, err := hostF32(x)
	if err == nil {
		d.lightA[bi], err = hostF32(ax)
	}
	if err != nil {
		d.t.Errorf("teacher diag block %d: %v", bi, err)
		return
	}
	d.lightV[bi] = v
}

func diagRel(g, w []float32) float64 {
	if len(g) != len(w) || len(w) == 0 {
		return math.NaN()
	}
	rel, _, _ := relRMS(g, w)
	return rel
}

// maps logs where step g's video velocity error sits: per latent frame
// (error RMS of the frame's tokens over the reference's overall RMS), the
// worst channels, the share of the squared error in the worst 1% tokens and
// the worst token's (frame, row, column).
func (d *ltx23Diag) maps(g int, got, want []float32, res map[string]any) {
	const C = 128
	S := len(want) / C
	if len(got) != len(want) || S*C != len(want) {
		return
	}
	var w2 float64
	tok := make([]float64, S)
	ch := make([]float64, C)
	chW := make([]float64, C)
	for s := range S {
		for c := range C {
			dv := float64(got[s*C+c]) - float64(want[s*C+c])
			tok[s] += dv * dv
			ch[c] += dv * dv
			ww := float64(want[s*C+c])
			chW[c] += ww * ww
			w2 += ww * ww
		}
	}
	norm := math.Sqrt(w2 / float64(S*C))
	var e2 float64
	for _, e := range tok {
		e2 += e
	}
	if norm == 0 || e2 == 0 {
		return
	}
	if d.F > 0 && d.F*d.H*d.W == S {
		per := d.H * d.W
		frames := make([]float64, d.F)
		for f := range d.F {
			var s2 float64
			for _, e := range tok[f*per : (f+1)*per] {
				s2 += e
			}
			frames[f] = math.Sqrt(s2/float64(per*C)) / norm
		}
		res["frame_rel"] = frames
		d.t.Logf("teacher diag: step %d video error by latent frame %s", g+1, fmtList(frames))
	}
	idx := make([]int, C)
	for i := range idx {
		idx[i] = i
	}
	sort.Slice(idx, func(a, b int) bool { return ch[idx[a]] > ch[idx[b]] })
	var worst []string
	for _, c := range idx[:5] {
		worst = append(worst, fmt.Sprintf("%d: %.3g of all (own rel %.3g)", c, ch[c]/e2, math.Sqrt(ch[c]/math.Max(chW[c], 1e-30))))
	}
	ti := make([]int, S)
	for i := range ti {
		ti[i] = i
	}
	sort.Slice(ti, func(a, b int) bool { return tok[ti[a]] > tok[ti[b]] })
	n1 := max(1, S/100)
	var top float64
	for _, s := range ti[:n1] {
		top += tok[s]
	}
	where := fmt.Sprintf("token %d", ti[0])
	if d.F > 0 && d.F*d.H*d.W == S {
		s := ti[0]
		where = fmt.Sprintf("token %d (frame %d, row %d, column %d)", s, s/(d.H*d.W), s/d.W%d.H, s%d.W)
	}
	res["top1pct_token_share"], res["worst_channels"] = top/e2, idx[:5]
	d.t.Logf("teacher diag: step %d video error: worst 1%% of tokens hold %.3g of it (uniform 0.01), worst %s at %.3g x the mean; worst channels %v",
		g+1, top/e2, where, tok[ti[0]]/(e2/float64(S)), worst)
}

func fmtList(v []float64) string {
	s := "["
	for i, x := range v {
		if i > 0 {
			s += " "
		}
		s += fmt.Sprintf("%.3g", x)
	}
	return s + "]"
}

// report runs after the teacher pass: per-step maps, smoothness, the F32
// yardstick, the block comparison, light_teacher.npz and a verdict line.
func (d *ltx23Diag) report(n int, vel func(g int) (v, a []float32)) {
	t, r := d.t, d.r
	save := map[string]*tensor.Tensor{}
	var prevL, prevR []float32
	var worstStep int
	var worstLR, worstRF, worstLF float64 = -1, math.NaN(), math.NaN()
	for g := range n {
		lv, la := vel(g)
		if lv == nil {
			continue
		}
		rv, ra := r.refF32(fmt.Sprintf("v%d", 2*g)), r.refF32(fmt.Sprintf("v%d", 2*g+1))
		res := map[string]any{}
		if tv, err := tensor.New(slices.Clone(lv), []int{1, len(lv) / 128, 128}, device.CPU()); err == nil {
			save[fmt.Sprintf("v%d", 2*g)] = tv
		}
		if ta, err := tensor.New(slices.Clone(la), []int{1, len(la) / 128, 128}, device.CPU()); err == nil {
			save[fmt.Sprintf("v%d", 2*g+1)] = ta
		}
		lr := diagRel(lv, rv)
		if rv != nil {
			d.maps(g, lv, rv, res)
		}
		if prevL != nil {
			sl, sr := diagRel(lv, prevL), diagRel(rv, prevR)
			res["change_light"], res["change_ref"] = sl, sr
			t.Logf("teacher diag: step %d video velocity change from step %d: Light %.3g, reference %.3g", g+1, g, sl, sr)
		}
		prevL, prevR = lv, rv
		if f := r.refF32(fmt.Sprintf("vf32_%d", g)); f != nil {
			fa := r.refF32(fmt.Sprintf("avf32_%d", g))
			lf, rf := diagRel(lv, f), diagRel(rv, f)
			alf, arf := diagRel(la, fa), diagRel(ra, fa)
			res["video_light_vs_f32"], res["video_ref_vs_f32"] = lf, rf
			res["audio_light_vs_f32"], res["audio_ref_vs_f32"] = alf, arf
			t.Logf("teacher diag: step %d against diffusers with F32 activations: video Light %.3g, BF16 reference %.3g (Light vs reference %.3g); audio Light %.3g, reference %.3g",
				g+1, lf, rf, lr, alf, arf)
			if lr > worstLR {
				worstStep, worstLR, worstRF, worstLF = g, lr, rf, lf
			}
		} else if lr > worstLR {
			worstStep, worstLR = g, lr
		}
		r.results[fmt.Sprintf("teacher/diag%d", g)] = res
	}
	if len(save) > 0 {
		p := filepath.Join(r.dir, "light_teacher"+r.suffix+".npz")
		if err := npy.WriteNpz(p, save); err != nil {
			t.Logf("teacher diag: %v", err)
		} else {
			t.Logf("teacher diag: Light's teacher velocities in %s (v<2g> video, v<2g+1> audio)", p)
		}
	}
	if rr := r.refF32("rerun_v"); rr != nil && d.step >= 0 {
		t.Logf("teacher diag: the reference's step %d run again at BF16: video %.3g, audio %.3g from its first run (run-to-run noise)",
			d.step+1, diagRel(rr, r.refF32(fmt.Sprintf("v%d", 2*d.step))), diagRel(r.refF32("rerun_a"), r.refF32(fmt.Sprintf("v%d", 2*d.step+1))))
	}
	for _, b := range d.blocks {
		lv, la := d.lightV[b], d.lightA[b]
		if lv == nil {
			t.Logf("teacher diag: block %d: Light's hidden states not captured", b)
			continue
		}
		bv, ba := r.refF32(fmt.Sprintf("blk%d_v", b)), r.refF32(fmt.Sprintf("blk%d_a", b))
		fv, fa := r.refF32(fmt.Sprintf("blkf32_%d_v", b)), r.refF32(fmt.Sprintf("blkf32_%d_a", b))
		res := map[string]float64{"video_light_vs_bf16": diagRel(lv, bv), "video_light_vs_f32": diagRel(lv, fv),
			"video_bf16_vs_f32": diagRel(bv, fv), "audio_light_vs_bf16": diagRel(la, ba), "audio_light_vs_f32": diagRel(la, fa),
			"audio_bf16_vs_f32": diagRel(ba, fa)}
		r.results[fmt.Sprintf("teacher/block%d", b)] = res
		t.Logf("teacher diag: step %d after block %d: video Light vs BF16 %.3g, Light vs F32-act %.3g, BF16 vs F32-act %.3g; audio %.3g, %.3g, %.3g",
			d.step+1, b, res["video_light_vs_bf16"], res["video_light_vs_f32"], res["video_bf16_vs_f32"],
			res["audio_light_vs_bf16"], res["audio_light_vs_f32"], res["audio_bf16_vs_f32"])
	}
	switch {
	case worstLR < 0:
	case math.IsNaN(worstRF):
		t.Logf("teacher diag: worst video step %d (Light vs reference %.3g); rerun the reference with LTX_REF_DIAG=1 to tell which side is off", worstStep+1, worstLR)
	case worstLF < 0.5*worstLR && worstRF > 0.5*worstLR:
		t.Logf("teacher diag verdict: at step %d Light is %.3g from diffusers with F32 activations, the BF16 reference %.3g: the reference's BF16 arithmetic carries the error, not Light",
			worstStep+1, worstLF, worstRF)
	case worstRF < 0.5*worstLR:
		t.Logf("teacher diag verdict: at step %d Light is %.3g from diffusers with F32 activations, the BF16 reference only %.3g: a Light bug; see the block comparison for where it starts",
			worstStep+1, worstLF, worstRF)
	default:
		t.Logf("teacher diag verdict: at step %d both sides are off the F32-activation pass (Light %.3g, reference %.3g, between them %.3g): ill-conditioned, not one side's bug",
			worstStep+1, worstLF, worstRF, worstLR)
	}
}
