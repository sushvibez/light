"""Tiny-weight reference for GLM-4-Voice's streamed speech decode
(models/glm4_voice_stream_test.go).

Usage: python -I ref_glm4_voice_stream.py <light models/testdata> <tiny decoder dir> <GLM-4-Voice checkout>

<tiny decoder dir> is testdata/glm4-voice-tiny/decoder (flow.pt, hift.pt
and config.json from ref_glm4_voice.py). The GLM-4-Voice checkout needs its
third_party/Matcha-TTS submodule.

Runs flow_inference.py's own AudioDecoder (its __init__ with the tiny flow
and HiFT; F32, CPU) through web_demo.py's streaming loop: speech tokens are
gathered from a reply's token stream and decoded by token2wav in growing
chunks, each with all earlier tokens and the mels already returned as the
flow's prompt, the Hamming mel fades and the HiFT source cache. The random
draws (the flow's starting noise, the sine generator's phases and noise)
are replaced by a counter-based generator Go can replay (splitmix64; normal
values as the sum of 12 uniforms minus 6, exact in float64), so the fixture
holds only the outputs:

- stream cases "a" (blocks 6, 8, 10; the reply ends between blocks) and
  "b" (blocks 6, 8; the reply ends right after a full block, which then
  finalizes): each chunk's tokens, finalize flag, draw seeds, the mel
  token2wav returns (the next prompt) and its speech;
- "schedule": web_demo.py's chunk sizes and finalize flags with its own
  blocks (25, 50, 100, 150, 200) over a long reply (13 text and 26 speech
  tokens in turn), no decode;
- with CUDA: torch.cumsum on CUDA along the last dimension of float32
  (rows x n) inputs from the same generator (shapes that pick 64, 256 and
  512 threads per row), for GLM4VoicePhaseSumCUDA; the biggest saved
  every 50th value.

Writes <light models/testdata>/glm4-voice-stream-tiny/{stream.json,ref.safetensors}.
"""
import json
import os
import sys
import types

import numpy as np
import torch
from safetensors.torch import save_file

torch.backends.mkldnn.enabled = False
HERE = os.path.dirname(os.path.abspath(__file__))

AUDIO0, USER = 200, 302  # the tiny LM's <|audio_0|> and <|user|>


def sm64(x):
    x = x + np.uint64(0x9E3779B97F4A7C15)
    x = (x ^ (x >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
    x = (x ^ (x >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    return x ^ (x >> np.uint64(31))


def det_u24(seed, n):
    with np.errstate(over="ignore"):
        i = np.arange(n, dtype=np.uint64) + np.uint64(seed << 32)
        return (sm64(i) >> np.uint64(40)).astype(np.float64) * 2.0 ** -24


def det_normal(seed, n):
    return (det_u24(seed, 12 * n).reshape(n, 12).sum(axis=1) - 6).astype(np.float32)


def det_phase(seed, n):
    return ((det_u24(seed, n) * 2 - 1) * np.pi).astype(np.float32)


class Draws:
    """torch.randn_like and the sine generator's Uniform from det_*; each
    call takes the next seed and is logged."""

    def __init__(self, gen_mod):
        self.gen_mod, self.seed, self.log = gen_mod, 0, []

    def __enter__(self):
        rec = self
        self.orig_uniform, self.orig_randn_like = self.gen_mod.Uniform, torch.randn_like

        class U(self.orig_uniform):
            def sample(self, sample_shape=torch.Size()):
                shape = torch.Size(sample_shape) + self.batch_shape
                rec.seed += 1
                rec.log.append(("phase", rec.seed, list(shape)))
                return torch.from_numpy(det_phase(rec.seed, int(np.prod(shape)))).reshape(shape)

        def randn_like(t, *a, **k):
            rec.seed += 1
            rec.log.append(("normal", rec.seed, list(t.shape)))
            return torch.from_numpy(det_normal(rec.seed, t.numel())).reshape(t.shape).to(t.device, t.dtype)

        self.gen_mod.Uniform, torch.randn_like = U, randn_like
        return self

    def __exit__(self, *a):
        self.gen_mod.Uniform, torch.randn_like = self.orig_uniform, self.orig_randn_like


def build(dec_dir, gv):
    import ref_glm4_voice as R

    import transformers  # noqa: F401
    import diffusers.models.attention  # noqa: F401
    import diffusers.models.attention_processor  # noqa: F401
    import diffusers.models.lora  # noqa: F401
    R.shim_modules()
    try:  # flow_inference.py imports torchaudio, unused here
        import torchaudio  # noqa: F401
    except ImportError:
        sys.modules["torchaudio"] = types.ModuleType("torchaudio")
    try:
        import hyperpyyaml  # noqa: F401
    except ImportError:
        hp = types.ModuleType("hyperpyyaml")
        hp.load_hyperpyyaml = None
        sys.modules["hyperpyyaml"] = hp
    sys.path.insert(0, gv)
    sys.path.insert(0, os.path.join(gv, "third_party", "Matcha-TTS"))
    from cosyvoice.flow.flow import MaskedDiffWithXvec
    from cosyvoice.flow.flow_matching import ConditionalCFM
    from cosyvoice.flow.decoder import ConditionalDecoder
    from cosyvoice.flow.length_regulator import InterpolateRegulator
    from cosyvoice.transformer.encoder import BlockConformerEncoder
    from cosyvoice.hifigan.generator import HiFTGenerator
    from cosyvoice.hifigan.f0_predictor import ConvRNNF0Predictor
    import cosyvoice.hifigan.generator as gen_mod

    dc = json.load(open(os.path.join(dec_dir, "config.json"), encoding="utf-8"))
    e = dc["encoder"]
    encoder = BlockConformerEncoder(input_size=dc["input_size"], output_size=e["output_size"],
                                    attention_heads=e["attention_heads"], linear_units=e["linear_units"],
                                    num_blocks=e["num_blocks"], dropout_rate=0.1, positional_dropout_rate=0.1,
                                    attention_dropout_rate=0.1, normalize_before=True, input_layer="linear",
                                    pos_enc_layer_type="rel_pos_espnet", selfattention_layer_type="block_rel_selfattn",
                                    block_size=e["block_size"], use_cnn_module=False, macaron_style=False)
    lr = InterpolateRegulator(channels=dc["output_size"], sampling_ratios=dc["length_regulator"]["sampling_ratios"])
    es = dc["estimator"]
    estimator = ConditionalDecoder(in_channels=es["in_channels"], out_channels=es["out_channels"],
                                   channels=es["channels"], dropout=0, attention_head_dim=es["attention_head_dim"],
                                   n_blocks=es["n_blocks"], num_mid_blocks=es["num_mid_blocks"],
                                   num_heads=es["num_heads"], act_fn=es["act_fn"])
    c = dc["cfm"]
    cfm_params = types.SimpleNamespace(sigma_min=c["sigma_min"], solver="euler", t_scheduler=c["t_scheduler"],
                                       training_cfg_rate=0.2, inference_cfg_rate=c["inference_cfg_rate"],
                                       reg_loss_type="l1")
    cfm = ConditionalCFM(in_channels=48, cfm_params=cfm_params, n_spks=1, spk_emb_dim=dc["output_size"],
                         estimator=estimator)
    flow = MaskedDiffWithXvec(input_size=dc["input_size"], output_size=dc["output_size"],
                              spk_embed_dim=dc["spk_embed_dim"], output_type="mel", vocab_size=dc["vocab_size"],
                              input_frame_rate=dc["input_frame_rate"], only_mask_loss=True, encoder=encoder,
                              length_regulator=lr, decoder=cfm).float().eval()
    h = dc["hift"]
    f0p = ConvRNNF0Predictor(num_class=1, in_channels=h["in_channels"], cond_channels=h["f0_cond_channels"])
    hift = HiFTGenerator(in_channels=h["in_channels"], base_channels=h["base_channels"], nb_harmonics=h["nb_harmonics"],
                         sampling_rate=h["sampling_rate"], nsf_alpha=h["nsf_alpha"], nsf_sigma=h["nsf_sigma"],
                         nsf_voiced_threshold=h["nsf_voiced_threshold"], upsample_rates=h["upsample_rates"],
                         upsample_kernel_sizes=h["upsample_kernel_sizes"], istft_params=h["istft_params"],
                         resblock_kernel_sizes=h["resblock_kernel_sizes"],
                         resblock_dilation_sizes=h["resblock_dilation_sizes"],
                         source_resblock_kernel_sizes=h["source_resblock_kernel_sizes"],
                         source_resblock_dilation_sizes=h["source_resblock_dilation_sizes"],
                         lrelu_slope=h["lrelu_slope"], audio_limit=h["audio_limit"], f0_predictor=f0p).float().eval()

    # flow_inference.py's own AudioDecoder.__init__, its yaml config being
    # these two modules; it loads flow.pt and hift.pt itself.
    src = open(os.path.join(gv, "flow_inference.py"), encoding="utf-8").read()
    fi = types.ModuleType("flow_inference")
    fi.__file__ = os.path.join(gv, "flow_inference.py")
    exec(compile(src, fi.__file__, "exec"), fi.__dict__)
    fi.load_hyperpyyaml = lambda f: {"flow": flow, "hift": hift}
    # token2wav's default x-vector is zeros(1, 192), the real model's size;
    # zeros of the tiny size give the same (normalised to zeros).
    t2w = fi.AudioDecoder.token2wav
    dflt = list(t2w.__defaults__)
    assert tuple(dflt[2].shape) == (1, 192), dflt[2].shape
    dflt[2] = torch.zeros(1, dc["spk_embed_dim"])
    t2w.__defaults__ = tuple(dflt)
    ad = fi.AudioDecoder(config_path=os.path.join(dec_dir, "config.json"),
                         flow_ckpt_path=os.path.join(dec_dir, "flow.pt"),
                         hift_ckpt_path=os.path.join(dec_dir, "hift.pt"), device="cpu")
    ad.flow.eval()
    ad.hift.eval()
    return ad, gen_mod, dc


def web_demo_stream(stream, block_size_list, token2wav):
    """web_demo.py's inference_fn loop over a reply's token ids (the
    <|user|> that ends it included): the chunks it decodes."""
    audio_tokens, chunks = [], []
    is_finalize = False
    block_size_idx = 0
    block_size = block_size_list[block_size_idx]
    for token_id in stream:
        if token_id == USER:
            is_finalize = True
        if len(audio_tokens) >= block_size or (is_finalize and audio_tokens):
            if block_size_idx < len(block_size_list) - 1:
                block_size_idx += 1
                block_size = block_size_list[block_size_idx]
            token2wav(audio_tokens, is_finalize)
            chunks.append({"tokens": len(audio_tokens), "finalize": is_finalize})
            audio_tokens = []
        if not is_finalize:
            if token_id >= AUDIO0:
                audio_tokens.append(token_id - AUDIO0)
    return chunks


def reply(n_audio, rng, text=3, speech=5, vocab=64):
    """A reply's ids: text text ... speech ... in turn, n_audio speech
    tokens in all, then <|user|>."""
    ids, k = [], 0
    while k < n_audio:
        ids += [int(v) for v in rng.integers(0, 150, text)]
        m = min(speech, n_audio - k)
        ids += [AUDIO0 + int(v) for v in rng.integers(0, vocab, m)]
        k += m
    return ids


def stream_case(ad, gen_mod, name, ids, blocks, rec, meta):
    dev = "cpu"
    tts_mels = []
    st = {"prompt_feat": torch.zeros(1, 0, ad.flow.output_size), "prompt_tok": torch.zeros(1, 0, dtype=torch.int64),
          "prev_mel": None, "k": 0}
    case = {"ids": ids, "blocks": blocks, "chunks": []}
    # inference_mode, not no_grad: on the CPU fade_in_out's .cpu() makes no
    # copy, and its in-place fade would hit flow.inference's output, an
    # inference-mode tensor (on CUDA, as the release runs, it is a copy).
    with Draws(gen_mod) as d, torch.inference_mode():
        def token2wav(audio_tokens, is_finalize):
            tts_token = torch.tensor(audio_tokens, device=dev).unsqueeze(0)
            if st["prev_mel"] is not None:
                st["prompt_feat"] = torch.cat(tts_mels, dim=-1).transpose(1, 2)
            n0 = len(d.log)
            tts_speech, tts_mel = ad.token2wav(tts_token, uuid=name, prompt_token=st["prompt_tok"].to(dev),
                                               prompt_feat=st["prompt_feat"].to(dev), finalize=is_finalize)
            st["prev_mel"] = tts_mel
            tts_mels.append(tts_mel)
            st["prompt_tok"] = torch.cat((st["prompt_tok"], tts_token), dim=-1)
            k = st["k"]
            p = f"{name}{k}."
            rec[p + "mel"] = tts_mel[0].float().contiguous()
            rec[p + "wav"] = tts_speech[0].float().contiguous()
            case["chunks"].append({"tokens": audio_tokens, "finalize": is_finalize, "draws": d.log[n0:],
                                   "mel_frames": int(tts_mel.shape[2]), "samples": int(tts_speech.shape[1])})
            st["k"] = k + 1

        got = web_demo_stream(ids, blocks, token2wav)
    assert [c["tokens"] for c in got] == [len(c["tokens"]) for c in case["chunks"]]
    print(name, [(len(c["tokens"]), c["finalize"], c["mel_frames"], c["samples"]) for c in case["chunks"]],
          [x[0] for x in case["chunks"][0]["draws"]])
    meta[name] = case


def main():
    out_root, dec_dir, gv = sys.argv[1:4]
    sys.path.insert(0, HERE)
    out = os.path.join(out_root, "glm4-voice-stream-tiny")
    os.makedirs(out, exist_ok=True)
    ad, gen_mod, dc = build(dec_dir, gv)
    meta = {"mel_overlap_len": ad.mel_overlap_len, "mel_cache_len": ad.mel_cache_len,
            "source_cache_len": ad.source_cache_len, "torch": torch.__version__}
    print("AudioDecoder:", meta)
    rec = {}
    rng = np.random.default_rng(7)
    stream_case(ad, gen_mod, "a", reply(31, rng) + [USER], [6, 8, 10], rec, meta)
    ids = reply(14, rng)
    assert ids[-1] >= AUDIO0
    stream_case(ad, gen_mod, "b", ids + [USER], [6, 8], rec, meta)

    long = reply(700, rng, text=13, speech=26) + [USER]
    meta["schedule"] = {"ids": long, "blocks": [25, 50, 100, 150, 200],
                        "chunks": web_demo_stream(long, [25, 50, 100, 150, 200], lambda a, f: None)}
    print("schedule:", meta["schedule"]["chunks"])

    if torch.cuda.is_available():
        sums = []
        for i, (rows, n, stride) in enumerate([(9, 200, 1), (2, 1100, 1), (9, 2100, 1), (9, 20000, 50)]):
            x = torch.from_numpy((det_u24(100 + i, rows * n) * 0.125).astype(np.float32)).reshape(rows, n)
            cu = torch.cumsum(x.cuda(), dim=-1).cpu()
            cpu = torch.cumsum(x, dim=-1)
            rec[f"cumsum{i}.cuda"] = cu[:, ::stride].contiguous()
            sums.append({"seed": 100 + i, "rows": rows, "n": n, "stride": stride,
                         "cuda_vs_cpu_max": float((cu - cpu).abs().max())})
        meta["cumsum"] = {"cases": sums, "gpu": torch.cuda.get_device_name(0)}
        print("cumsum:", sums)

    save_file(rec, os.path.join(out, "ref.safetensors"))
    with open(os.path.join(out, "stream.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f)
    print("wrote", out, os.path.getsize(os.path.join(out, "ref.safetensors")), "bytes")


if __name__ == "__main__":
    main()
