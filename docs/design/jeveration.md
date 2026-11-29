# Jeveration: single-pass text-to-image

Port of [Carol-lyh/Jeveration](https://github.com/Carol-lyh/Jeveration)
(Apache-2.0) text-to-image: Qwen3.5-4B with rank-256 LoRAs makes one joint
decision over 128 tokens, an image head turns them into 128 TA-TiTok codes,
and TA-TiTok's text-aware decoder (reading OpenCLIP ViT-L/14-336 text
states) renders a 512² RGB image. No diffusion steps. Image-to-image and
dense prediction are not ported.

## Implementation

- `models/jeveration.go`: random state (`JeverationRandomState`), the
  decision (`JeverationDecide`: sinusoid time / condition MLPs, `z_in` +
  `z_pos`, backbone, `JeverationHead`), the OpenCLIP text tower
  (`JeverationCLIP`, QuickGELU, all 77 states), the non-legacy TA-TiTok
  decoder (`JeverationDecoder`). Decoder depth / heads / grid / patch come
  from TA-TiTok's `config.json` (TiTok's size table, crop_size overridden to
  512 as upstream); CLIP width / layers / context and the head depth from
  the weights (CLIP heads = width / 64, image-head heads = 16 as upstream's
  config).
- `models/jeveration_backbone.go`: one uncached pass with upstream's mask
  (prefix causal, the 128 decision tokens bidirectional in the full-attention
  layers; DeltaNet layers keep their causal recurrence), via
  `Qwen35.runBlockMasked`. LoRAs stay side paths (`nn.LoRA`, F32), not merged.
- `models/jeveration_load.go`: lazy `torch.save` loading; `jeveration.pt` is
  parsed once (adapters, heads, `lat_mean` / `lat_std`); `JeverationEntries` /
  `JeverationConverted` write and map the converted layout.
- `diffusion/jeveration_convert.go`: the converted snapshot. With 16-bit
  storage (the default) the first run writes, under
  `~/.cache/light/jeveration/<generator>-<tatitok>-<clip rev, 12 hex>/`
  (`LIGHT_JEVERATION_CACHE` overrides the root; overridden folders get
  `local-<hash of paths>`), aligned safetensors of exactly what is computed
  with: `generator` (heads F32, LoRA factors as nn.LoRA's Aᵀ / Bᵀ F32, latent
  statistics; 3.9 GB), `decoder` (F16 matrices, 0.6 GB), `clip_text` (text
  tower only, 0.25 GB), `codebook` (F32, 2 MB), plus `manifest.json` (sources'
  repo, revision, path, size, mtime; dtype per tensor). Written in a temp
  folder and renamed into place; used while every source keeps its size and
  mtime and every output its size, rewritten otherwise; conversion failure
  falls back to the released files. `light jeveration -convert` converts only,
  `-no-convert` always parses the released files. The released originals stay
  required (they are what the snapshot is validated against).
- 16-bit storage keeps the Qwen3.5-4B backbone in its shipped BF16: the mapped
  checkpoint tensors become the weights (no cast, no heap copy). Mapped CPU
  weights are faulted in on several threads at load (`storage.Prefetch`).
  `safetensors.Write` / `WriteStream` now lay files out as the Python writer
  does (8-byte header padding, tensors by element size) so every tensor maps
  in place.
- `diffusion/jeveration.go`: `GenerateJeveration` (backbone, then decoder +
  CLIP, loaded sequentially); `diffusion/jeveration_assets.go` resolves the
  pinned snapshots through the shared HF cache (`HF_HUB_OFFLINE=1` honoured).
  Parity hooks: `JeverationOptions.State` / `T` inject a random state, `Codes`
  skip the generator; the result carries prompt / CLIP ids, logits, codes
  and text guidance. Go seeds do not reproduce torch's random stream.
- `tokenizer/openclip.go`: OpenCLIP's zero-padded 77-token BPE (no ftfy).
- `light jeveration [-device cpu|webgpu] [-seed N] [-f32] [-convert] [-no-convert] -o out.png PROMPT`;
  16-bit weight storage by default (BF16 backbone, F32 heads and LoRA, F16
  decoder / CLIP), F32 activations; Ctrl-C cancels between phases.

## Validation

- Tiny fixtures (`scripts/verify/ref_jeveration.py UPSTREAM`, torch
  2.15.0+cpu): upstream `ImageHead`, the vendored upstream `TATiTokDecoder`
  and `backbone_forward` on the tiny Qwen3.5. F32 within 1e-5 × max|ref| on
  CPU and WebGPU; F16 weight storage within 0.003.
- Released weights against upstream's `JeverationPipeline` at F32
  (`scripts/colab/jeveration_check.py` + `TestJeverationRealMatchesUpstream`,
  `LIGHT_JEVERATION_REF`): with
  upstream's random state + t injected, prompt ids equal and code logits within
  2.8e-4 (|logits| ≤ 50.6), top-1 code agreement 128/128 (F16 weight storage:
  1.8e-2, 128/128, all of it from F16 heads: LoRA F16 alone adds 2.0e-2, BF16
  1.2e-1; the default BF16 backbone + F32 heads/LoRA: 2.3e-4, 128/128); with upstream's sampled codes injected, CLIP ids equal,
  text guidance within 1.9e-5, pixels within 2.7e-5 (mean 3e-7; 8-bit images
  differ by at most one level). F16 storage: guidance 1.8e-3, pixels 3.7e-3.
  Upstream on CPU (no flash-linear-attention: transformers'
  `torch_chunk_gated_delta_rule`) is deterministic: a repeated forward gives
  identical logits, and `text_to_image` draws the same codes from the seed.

```
go test -tags nocuda ./models -run TestJeveration -count=1
LIGHT_JEVERATION_WEBGPU=1 go test -tags nocuda ./models -run '^TestJeverationWebGPU$' -count=1
```

## Performance

512², cottage prompt, seconds; load is backbone + heads, then decoder + CLIP.

| Run | Weights | Load | Decision | CLIP + decode | Peak RSS |
|---|---|---:|---:|---:|---:|
| Colab EPYC 7B12, 8 vCPU: upstream torch (4 threads) | F32 | 75.2 | 8.8 | 4.8 | 33 GB¹ |
| same VM: Light CPU | F32 | 21.2 + 7.5 | 33.8 | 11.3 | 37 GB¹ |
| same VM: Light CPU | F16 | 51.0 + 2.0 | 33.9 | 11.2 | 26 GB¹ |
| Laptop (Core Ultra 7 356H, 32 GB): Light CPU, median of 3 | F16 | 66.8 | 20.2 | 6.0 | 17 GiB |
| Laptop: Light WebGPU (Intel Graphics), median of 3 | F16 | 49.8 | 12.0 | 8.0 | 17 GiB |
| Laptop CPU, warm cache, 4 runs back to back (2026-11-29): F16 cast from released files² | F16 | 10.2 + 1.7 | 8.7 | 5.1 | 21 GB (20.6 private) |
| same: converted snapshot, mapped (BF16 backbone)² | 16-bit³ | 1.5 + 0.2 | 8.7 | 5.6 | 11.3 GB (0.6 private) |
| Laptop WebGPU, same two configurations² | F16 / 16-bit³ | 16–24 + 2 / 27–35 + 2 | 10–11 | 6–7 | 20 / 22 GB |
| Laptop WebGPU, 16-bit, uploads fixed⁴ (2026-11-29) | 16-bit³ | 9.6–12.2 + 1.5 (before: 20–21 + 1.4 that session) | 12–14 | 7–8 | — |

¹ The whole check process (upstream also runs `text_to_image` once more;
Light runs twice). Light's decision pass is ~4x slower than torch's on that
VM's CPU, its decode ~2x: the next thing to profile. Laptop runs vary a lot
in load time (CPU total 58–103 s); CPU PNGs are byte-identical across runs.
No GPU VM was free for a CUDA comparison (2026-11-29).
² After 2041df7 / 01654e8; medians (totals 25.5 vs 15.9 s). The first run
writes the snapshot (11.6 s from warm sources, 4.8 GB); right after a run
that evicted its pages, the mapped load takes 6–7 s. Peak is the working set
(mapped file pages included); private bytes in brackets.
³ BF16 backbone, F32 heads + LoRA, F16 decoder / CLIP.
⁴ The slow uploads from mapped pages were page faults taken inside wgpu's
single-threaded memcpy into staging memory (2.15 GB from a mapped file:
1.0 GB/s, from the heap 5.7 GB/s); uploads now fault the next 8 MB on
several threads while the current 8 MB is written (3.7 GB/s), the token
embedding stays on the host (1.27 GB not uploaded) and at most 1 GiB of
writes is left staged. Queue-write time 17–30 s → 3.5 s for the load;
logits vs upstream unchanged (3.1e-4, 128/128).

Upstream reports 78 ms on an H200. `scripts/bench_jeveration.py matrix.json
--light light.exe` runs a JSON list of `{"name", "args": [light arguments]}`
(e.g. `["jeveration", "-device", "webgpu", "-o", "a.png", "A stone cottage."]`)
three times each, wall time including loading, failures kept.
