package models

import (
	"fmt"
	"io"
	"os"
	"regexp"
	"runtime"
	"sort"
	"strconv"
	"strings"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/gguf"
	"github.com/sushvibez/light/ops"
	"github.com/sushvibez/light/quant"
	"github.com/sushvibez/light/tensor"
)

// IsGGUF reports whether path names a GGUF file (by its extension): the
// image pipelines' text encoders then load through LoadLlamaGGUF with
// their linears kept in the file's block format (Q4_0 / Q4_K / Q8_0 …).
func IsGGUF(path string) bool { return strings.EqualFold(filepathExt(path), ".gguf") }

func filepathExt(p string) string {
	if i := strings.LastIndexAny(p, "./\\"); i >= 0 && p[i] == '.' {
		return p[i:]
	}
	return ""
}

// ggufBlockCount reads <arch>.block_count of a GGUF file.
func ggufBlockCount(path string) (int, error) {
	fh, err := os.Open(path)
	if err != nil {
		return 0, err
	}
	defer fh.Close()
	g, err := gguf.Open(fh)
	if err != nil {
		return 0, err
	}
	arch, _ := g.String("general.architecture")
	n, ok := g.Int64(arch + ".block_count")
	if !ok {
		return 0, fmt.Errorf("%s: %s.block_count missing", path, arch)
	}
	return int(n), nil
}

// GGUFTensorBytes calls f with every tensor of a GGUF file: its name in
// the Hugging Face layout the pipelines' memory plans read ("layers.N.",
// "embed_tokens.") and its size in bytes as stored.
func GGUFTensorBytes(path string, f func(name string, bytes int64)) error {
	fh, err := os.Open(path)
	if err != nil {
		return err
	}
	defer fh.Close()
	g, err := gguf.Open(fh)
	if err != nil {
		return err
	}
	blk := regexp.MustCompile(`^blk\.(\d+)\.`)
	for name, info := range g.Tensors {
		hf := name
		if m := blk.FindStringSubmatch(name); m != nil {
			hf = "layers." + m[1] + "." + name[len(m[0]):]
		} else if strings.HasPrefix(name, "token_embd.") {
			hf = "embed_tokens.weight"
		} else if strings.HasPrefix(name, "output.") {
			hf = "lm_head.weight"
		}
		K, rows := info.Dims[0], 1
		for _, d := range info.Dims[1:] {
			rows *= d
		}
		f(hf, int64(info.DType.ByteSize(K))*int64(rows))
	}
	return nil
}

// WriteEncoderGGUF writes a Hugging Face Llama-family decoder (llama,
// mistral, qwen2, qwen3; a VLM's language model) as a llama.cpp-layout
// GGUF for use as an image pipeline's text encoder: every 2-D weight whose
// rows are whole 32-value blocks quantized to q (Q8_0, Q5_0 or Q4_0, with
// ggml's reference rounding; F32: none), the rest F32; attn_q / attn_k permuted for
// the "llama" architecture as convert_hf_to_gguf does. No LM head and no
// tokenizer metadata: the file is an encoder, not a chat model. The whole
// file is built in memory before it is written.
func WriteEncoderGGUF(dir string, w io.Writer, q dtype.DType, progress func(done, total int)) error {
	cfg, err := fetchLlamaConfig(dir)
	if err != nil {
		return err
	}
	mt, err := HFModelType(dir)
	if err != nil {
		return err
	}
	arch := ""
	switch mt {
	case "llama", "mistral", "mistral3", "ministral3", "ministral":
		arch = "llama"
	case "qwen2", "qwen2_5":
		arch = "qwen2"
	case "qwen3", "qwen3_vl":
		arch = "qwen3"
	default:
		return fmt.Errorf("WriteEncoderGGUF: model_type %q (llama, mistral, qwen2, qwen3, qwen3_vl)", mt)
	}
	if cfg.NumExperts > 0 {
		return fmt.Errorf("WriteEncoderGGUF: mixture-of-experts decoders are not supported")
	}
	if cfg.RopeScaling != nil {
		return fmt.Errorf("WriteEncoderGGUF: rope scaling %q is not written", cfg.RopeScaling.Type)
	}
	hf, err := loadCheckpointTensors(dir)
	if err != nil {
		return err
	}
	prefix := ""
	for _, p := range []string{"model.", "language_model.model.", "model.language_model.", "language_model.", ""} {
		if _, ok := hf[p+"embed_tokens.weight"]; ok {
			prefix = p
			break
		}
	}
	gw := gguf.NewWriter()
	key := func(k string) string { return arch + "." + k }
	gw.AddString("general.architecture", arch)
	gw.AddString("general.name", "light text encoder")
	gw.AddU32(key("embedding_length"), uint32(cfg.HiddenSize))
	gw.AddU32(key("feed_forward_length"), uint32(cfg.IntermediateSize))
	gw.AddU32(key("block_count"), uint32(cfg.NumLayers))
	gw.AddU32(key("attention.head_count"), uint32(cfg.NumHeads))
	gw.AddU32(key("attention.head_count_kv"), uint32(cfg.NumKVHeads))
	gw.AddU32(key("attention.key_length"), uint32(cfg.HeadDim))
	gw.AddU32(key("attention.value_length"), uint32(cfg.HeadDim))
	gw.AddU32(key("rope.dimension_count"), uint32(cfg.HeadDim))
	gw.AddF32(key("rope.freq_base"), float32(cfg.RopeBase))
	gw.AddF32(key("attention.layer_norm_rms_epsilon"), float32(cfg.RmsEps))
	gw.AddU32(key("context_length"), uint32(max(cfg.MaxPosition, 1)))
	gw.AddU32("general.file_type", map[dtype.DType]uint32{dtype.F32: 0, dtype.Q8_0: 7, dtype.Q5_0: 8, dtype.Q4_0: 2}[q])

	type item struct {
		src, dst string
		heads    int // > 0: permute rows for ggml's RoPE
	}
	items := []item{{prefix + "embed_tokens.weight", "token_embd.weight", 0}, {prefix + "norm.weight", "output_norm.weight", 0}}
	names := map[string]string{"self_attn.q_proj": "attn_q", "self_attn.k_proj": "attn_k", "self_attn.v_proj": "attn_v",
		"self_attn.o_proj": "attn_output", "mlp.gate_proj": "ffn_gate", "mlp.up_proj": "ffn_up", "mlp.down_proj": "ffn_down",
		"input_layernorm": "attn_norm", "post_attention_layernorm": "ffn_norm", "self_attn.q_norm": "attn_q_norm",
		"self_attn.k_norm": "attn_k_norm"}
	keys := make([]string, 0, len(names))
	for k := range names {
		keys = append(keys, k)
	}
	sort.Strings(keys)
	for i := range cfg.NumLayers {
		for _, k := range keys {
			for _, part := range []string{"weight", "bias"} {
				src := prefix + "layers." + strconv.Itoa(i) + "." + k + "." + part
				if _, ok := hf[src]; !ok {
					continue
				}
				it := item{src, fmt.Sprintf("blk.%d.%s.%s", i, names[k], part), 0}
				if arch == "llama" && part == "weight" && (k == "self_attn.q_proj" || k == "self_attn.k_proj") {
					it.heads = cfg.NumHeads
					if k == "self_attn.k_proj" {
						it.heads = cfg.NumKVHeads
					}
				}
				items = append(items, it)
			}
		}
	}
	for n, it := range items {
		t, ok := hf[it.src]
		if !ok {
			return fmt.Errorf("WriteEncoderGGUF: %s missing", it.src)
		}
		if t, err = ops.Cast(t, dtype.F32); err != nil {
			return err
		}
		if t, err = t.To(device.CPU()); err != nil {
			return err
		}
		if t, err = t.Contiguous(); err != nil {
			return err
		}
		dims := t.Shape().Dims()
		if it.heads > 0 { // HF rotate-half rows → ggml's interleaved pairs
			N, K := dims[0], dims[1]
			v := tensor.MustSlice[float32](t)
			out := make([]float32, len(v))
			hd := N / it.heads
			half := hd / 2
			for h := range it.heads {
				for s := range 2 {
					for j := range half {
						copy(out[(h*hd+2*j+s)*K:(h*hd+2*j+s+1)*K], v[(h*hd+s*half+j)*K:(h*hd+s*half+j+1)*K])
					}
				}
			}
			if t, err = tensor.New(out, dims, device.CPU()); err != nil {
				return err
			}
		}
		gdims := make([]int, len(dims)) // ggml order: innermost first
		for k := range dims {
			gdims[k] = dims[len(dims)-1-k]
		}
		var data []byte
		dt := dtype.F32
		if q != dtype.F32 && len(dims) == 2 && dims[1]%32 == 0 {
			qt, err := quant.Quantize(t, q)
			if err != nil {
				return fmt.Errorf("%s: %w", it.src, err)
			}
			data, dt = qt.Storage().CPUBytes(), q
		} else {
			data = append([]byte(nil), t.Storage().CPUBytes()...)
			runtime.KeepAlive(t) // its bytes may be a file mapping
		}
		code, err := gguf.GGMLType(dt)
		if err != nil {
			return err
		}
		if err := gw.AddTensor(it.dst, gdims, code, data); err != nil {
			return err
		}
		if progress != nil {
			progress(n+1, len(items))
		}
	}
	b, err := gw.Bytes()
	if err != nil {
		return err
	}
	_, err = w.Write(b)
	return err
}
