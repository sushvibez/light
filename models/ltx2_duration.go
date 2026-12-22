package models

import (
	"encoding/json"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"strings"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/ops"
	"github.com/sushvibez/light/safetensors"
	"github.com/sushvibez/light/tensor"
)

// LTX2DurationHeadConfig is diffusers' LTX2DurationHead config.
type LTX2DurationHeadConfig struct {
	VideoDim   int `json:"video_cross_attention_dim"`
	AudioDim   int `json:"audio_cross_attention_dim"`
	PoolerDim  int `json:"pooler_hidden_dim"`
	NumQueries int `json:"num_queries"`
	Heads      int `json:"num_pooler_heads"`
	MLPHidden  int `json:"mlp_hidden_dim"`
}

// LTX2DurationHead is LTX-2.5's duration predictor (diffusers'
// LTX2DurationHead): the video and audio connector outputs projected to a
// shared width, each tagged with a learned modality vector, attention-pooled
// by NumQueries learned queries, then an MLP (tanh GELU) to a log-duration
// in seconds. It is a few MB, so it runs on the host in F32.
type LTX2DurationHead struct {
	Cfg LTX2DurationHeadConfig
	w   map[string][]float32
}

// LoadLTX2DurationHead loads a duration_head folder (config.json +
// safetensors, diffusers' names) or the original single file
// (ltx-2.5-duration-head-bf16.safetensors: duration_head.* with a fused
// attention_pooler.cross_attn in_proj, its config in the metadata).
func LoadLTX2DurationHead(path string) (*LTX2DurationHead, error) {
	cfg := LTX2DurationHeadConfig{VideoDim: 4096, AudioDim: 2048, PoolerDim: 256, NumQueries: 1, Heads: 4, MLPHidden: 256}
	var files []string
	if st, err := os.Stat(path); err != nil {
		return nil, err
	} else if st.IsDir() {
		raw, err := os.ReadFile(filepath.Join(path, "config.json"))
		if err != nil {
			return nil, err
		}
		if err := json.Unmarshal(raw, &cfg); err != nil {
			return nil, fmt.Errorf("ltx2 duration head config: %w", err)
		}
		if files, err = filepath.Glob(filepath.Join(path, "*.safetensors")); err != nil || len(files) == 0 {
			return nil, fmt.Errorf("ltx2 duration head: no safetensors in %s", path)
		}
	} else {
		files = []string{path}
	}
	ts, _, err := safetensors.LoadFiles(files, device.CPU())
	if err != nil {
		return nil, err
	}
	h := &LTX2DurationHead{w: map[string][]float32{}}
	for name, t := range ts {
		c, err := ops.Cast(t, dtype.F32)
		if err != nil {
			return nil, err
		}
		if c, err = c.Contiguous(); err != nil {
			return nil, err
		}
		name = strings.TrimPrefix(name, "duration_head.")
		h.w[name] = append([]float32(nil), tensor.MustSlice[float32](c)...)
	}
	// The original layout: one nn.MultiheadAttention (in_proj = q | k | v).
	if in, ok := h.w["attention_pooler.cross_attn.in_proj_weight"]; ok {
		P := len(h.w["attention_pooler.cross_attn.in_proj_bias"]) / 3
		b := h.w["attention_pooler.cross_attn.in_proj_bias"]
		for i, n := range []string{"to_q", "to_k", "to_v"} {
			h.w["attention_pooler."+n+".weight"] = in[i*P*P : (i+1)*P*P]
			h.w["attention_pooler."+n+".bias"] = b[i*P : (i+1)*P]
		}
		h.w["attention_pooler.to_out.weight"] = h.w["attention_pooler.cross_attn.out_proj.weight"]
		h.w["attention_pooler.to_out.bias"] = h.w["attention_pooler.cross_attn.out_proj.bias"]
	}
	// Shapes from the weights (the single file carries no head config but
	// its widths; num_heads stays the default).
	if q := h.w["attention_pooler.query_tokens"]; q != nil && len(h.w["video_modality_emb"]) > 0 {
		cfg.PoolerDim = len(h.w["video_modality_emb"])
		cfg.NumQueries = len(q) / cfg.PoolerDim
		cfg.VideoDim = len(h.w["video_input_proj.weight"]) / cfg.PoolerDim
		cfg.AudioDim = len(h.w["audio_input_proj.weight"]) / cfg.PoolerDim
		cfg.MLPHidden = len(h.w["mlp_hidden.bias"])
	}
	h.Cfg = cfg
	want := map[string]int{
		"video_input_proj.weight": cfg.PoolerDim * cfg.VideoDim, "video_input_proj.bias": cfg.PoolerDim,
		"video_modality_emb": cfg.PoolerDim, "audio_input_proj.weight": cfg.PoolerDim * cfg.AudioDim,
		"audio_input_proj.bias": cfg.PoolerDim, "audio_modality_emb": cfg.PoolerDim,
		"attention_pooler.query_tokens": cfg.NumQueries * cfg.PoolerDim,
		"mlp_hidden.weight":             cfg.MLPHidden * cfg.NumQueries * cfg.PoolerDim, "mlp_hidden.bias": cfg.MLPHidden,
		"mlp_out.weight": cfg.MLPHidden, "mlp_out.bias": 1,
	}
	for _, n := range []string{"to_q", "to_k", "to_v", "to_out"} {
		want["attention_pooler."+n+".weight"] = cfg.PoolerDim * cfg.PoolerDim
		want["attention_pooler."+n+".bias"] = cfg.PoolerDim
	}
	for n, sz := range want {
		if len(h.w[n]) != sz {
			return nil, fmt.Errorf("ltx2 duration head: %s has %d values, want %d", n, len(h.w[n]), sz)
		}
	}
	if cfg.Heads <= 0 || cfg.PoolerDim%cfg.Heads != 0 {
		return nil, fmt.Errorf("ltx2 duration head: %d heads for width %d", cfg.Heads, cfg.PoolerDim)
	}
	return h, nil
}

// linear is y = W x + b for each row of x (n, in), W (out, in).
func ltx2DurLinear(x []float32, in int, w, b []float32) []float32 {
	out := len(b)
	n := len(x) / in
	y := make([]float32, n*out)
	for r := range n {
		xr := x[r*in : (r+1)*in]
		for o := range out {
			wr := w[o*in : (o+1)*in]
			var s float32
			for i, v := range xr {
				s += wr[i] * v
			}
			y[r*out+o] = s + b[o]
		}
	}
	return y
}

func ltx2DurHost(t *tensor.Tensor, D int) ([]float32, error) {
	if t.Rank() != 3 || t.Dim(0) != 1 || t.Dim(2) != D {
		return nil, fmt.Errorf("ltx2 duration head: tokens %v, want (1, n, %d)", t.Shape(), D)
	}
	c, err := ops.Cast(t, dtype.F32)
	if err != nil {
		return nil, err
	}
	if c, err = c.To(device.CPU()); err != nil {
		return nil, err
	}
	if c, err = c.Contiguous(); err != nil {
		return nil, err
	}
	return tensor.MustSlice[float32](c), nil
}

// Seconds predicts the clip length in seconds from one prompt's connector
// outputs, video (1, n, VideoDim) and audio (1, m, AudioDim); either may be
// nil.
func (h *LTX2DurationHead) Seconds(video, audio *tensor.Tensor) (float64, error) {
	if video == nil && audio == nil {
		return 0, fmt.Errorf("ltx2 duration head: no tokens")
	}
	P, Q, NH := h.Cfg.PoolerDim, h.Cfg.NumQueries, h.Cfg.Heads
	var toks []float32
	for _, s := range []struct {
		t    *tensor.Tensor
		d    int
		name string
	}{{video, h.Cfg.VideoDim, "video"}, {audio, h.Cfg.AudioDim, "audio"}} {
		if s.t == nil {
			continue
		}
		x, err := ltx2DurHost(s.t, s.d)
		if err != nil {
			return 0, err
		}
		y := ltx2DurLinear(x, s.d, h.w[s.name+"_input_proj.weight"], h.w[s.name+"_input_proj.bias"])
		emb := h.w[s.name+"_modality_emb"]
		for i := range y {
			y[i] += emb[i%P]
		}
		toks = append(toks, y...)
	}
	n := len(toks) / P
	ap := "attention_pooler."
	q := ltx2DurLinear(h.w[ap+"query_tokens"], P, h.w[ap+"to_q.weight"], h.w[ap+"to_q.bias"])
	k := ltx2DurLinear(toks, P, h.w[ap+"to_k.weight"], h.w[ap+"to_k.bias"])
	v := ltx2DurLinear(toks, P, h.w[ap+"to_v.weight"], h.w[ap+"to_v.bias"])
	hd := P / NH
	scale := float32(1 / math.Sqrt(float64(hd)))
	ctx := make([]float32, Q*P)
	sc := make([]float32, n)
	for qi := range Q {
		for hh := range NH {
			qv := q[qi*P+hh*hd : qi*P+(hh+1)*hd]
			mx := float32(math.Inf(-1))
			for j := range n {
				kv := k[j*P+hh*hd : j*P+(hh+1)*hd]
				var s float32
				for d := range hd {
					s += qv[d] * kv[d]
				}
				sc[j] = s * scale
				mx = max(mx, sc[j])
			}
			var sum float32
			for j := range n {
				sc[j] = float32(math.Exp(float64(sc[j] - mx)))
				sum += sc[j]
			}
			out := ctx[qi*P+hh*hd : qi*P+(hh+1)*hd]
			for j := range n {
				p := sc[j] / sum
				vv := v[j*P+hh*hd : j*P+(hh+1)*hd]
				for d := range hd {
					out[d] += p * vv[d]
				}
			}
		}
	}
	pooled := ltx2DurLinear(ctx, P, h.w[ap+"to_out.weight"], h.w[ap+"to_out.bias"]) // (Q, P), flattened
	hid := ltx2DurLinear(pooled, Q*P, h.w["mlp_hidden.weight"], h.w["mlp_hidden.bias"])
	for i, x := range hid { // tanh GELU
		x64 := float64(x)
		hid[i] = float32(0.5 * x64 * (1 + math.Tanh(math.Sqrt(2/math.Pi)*(x64+0.044715*x64*x64*x64))))
	}
	logd := ltx2DurLinear(hid, h.Cfg.MLPHidden, h.w["mlp_out.weight"], h.w["mlp_out.bias"])
	return math.Exp(float64(logd[0])), nil
}

// LTX2DurationFrames is LTX2DurationHead.predict_num_frames' snapping: the
// predicted seconds at fps, clamped to [minS, maxS] (as frame counts, Python
// rounding), floored onto the VAE's grid k·ratio + 1, moved one step up when
// that undershoots the minimum (or to the nearer neighbour when the bounds
// hold no grid point).
func LTX2DurationFrames(seconds, fps float64, ratio int, minS, maxS float64) int {
	minF := max(1, int(math.RoundToEven(minS*fps)))
	maxF := int(math.RoundToEven(maxS * fps))
	cl := max(minF, min(int(math.RoundToEven(seconds*fps)), maxF))
	n := ((cl-1)/ratio)*ratio + 1
	if n < minF {
		up := n + ratio
		if up <= maxF {
			n = up
		} else if abs(up-cl) < abs(n-cl) {
			n = up
		}
	}
	return n
}

func abs(x int) int {
	if x < 0 {
		return -x
	}
	return x
}
