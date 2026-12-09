"""Tiny-weight reference for GLM-4-Voice (zai-org/GLM-4-Voice).

Usage: python -I ref_glm4_voice.py <light testdata dir> <GLM-4-Voice checkout> <Matcha-TTS checkout> <chatglm dir>

<chatglm dir> holds modeling_chatglm.py and configuration_chatglm.py from
the zai-org/glm-4-voice-9b repo (the LM's own code); the Matcha-TTS
checkout is GLM-4-Voice's third_party submodule (commit dd9105b).

Builds the three parts from GLM-4-Voice's own classes with small random
configs (F32, CPU) and saves weights, inputs and outputs to
<testdata>/glm4-voice-tiny/:

- tokenizer/: WhisperVQEncoder (causal convolutions, block-causal
  attention, average pooling, vector quantizer; Go: models/kimi_audio_vq.go) as model.safetensors with
  the real checkpoint's "model.encoder." prefix; reference tokens from
  extract_speech_token's steps (WhisperFeatureExtractor, padding to the
  stride) on a synthetic 1.3 s signal.
- lm/: ChatGLMForConditionalGeneration (the chatglm layout of
  glm-4-voice-9b); logits of a prompt holding the speech tokens, then
  greedy steps.
- decoder/: the flow-matching decoder (MaskedDiffWithXvec: block conformer
  encoder, interpolating length regulator, conditional CFM with its U-Net
  estimator, 10 Euler steps with CFG) and the HiFT vocoder, saved as
  flow.pt / hift.pt like the real repo. Two cases: the whole token
  sequence, and a second chunk with the first as prompt (the streaming
  call). The flow's noise and the sine generator's random phases and
  noise are recorded so Go can replay them.
"""
import json
import math
import os
import sys
import types

import numpy as np
import torch
from safetensors.torch import save_file

torch.backends.mkldnn.enabled = False


def shim_modules():
    # scipy.signal.get_window("hann", n, fftbins=True): the periodic Hann window.
    scipy = types.ModuleType("scipy")
    signal = types.ModuleType("scipy.signal")

    def get_window(name, n, fftbins=True):
        assert name == "hann" and fftbins
        return 0.5 - 0.5 * np.cos(2 * np.pi * np.arange(n) / n)

    signal.get_window = get_window
    scipy.signal = signal
    sys.modules["scipy"] = scipy
    sys.modules["scipy.signal"] = signal
    # omegaconf.DictConfig appears only in a default argument.
    oc = types.ModuleType("omegaconf")
    oc.DictConfig = dict
    sys.modules["omegaconf"] = oc
    # Matcha's decoder imports the conformer package (unused here) and its
    # pylogger needs lightning.
    conf = types.ModuleType("conformer")

    class ConformerBlock(torch.nn.Module):
        pass

    conf.ConformerBlock = ConformerBlock
    sys.modules["conformer"] = conf
    mu = types.ModuleType("matcha.utils")
    mu.__path__ = []
    pl = types.ModuleType("matcha.utils.pylogger")
    import logging
    pl.get_pylogger = lambda name=__name__: logging.getLogger(name)
    mu.pylogger = pl
    sys.modules["matcha.utils"] = mu
    sys.modules["matcha.utils.pylogger"] = pl


def perturb(m, scale=0.2):
    with torch.no_grad():
        for name, p in m.named_parameters():
            if name.endswith("bias"):
                p.add_(0.05 * torch.randn_like(p))
            elif ("norm" in name or "layernorm" in name) and name.endswith("weight"):
                p.copy_(1 + scale * torch.randn_like(p))


# ---------------------------------------------------------------------------
# Speech tokenizer


def tokenizer_part(out, rec):
    from transformers import WhisperFeatureExtractor
    from speech_tokenizer.configuration_whisper import WhisperVQConfig
    from speech_tokenizer.modeling_whisper import WhisperVQEncoder

    torch.manual_seed(1)
    cfg = WhisperVQConfig(
        d_model=64, encoder_attention_heads=4, encoder_ffn_dim=128, encoder_layers=3,
        decoder_layers=1, decoder_attention_heads=4, decoder_ffn_dim=128, vocab_size=100,
        num_mel_bins=128, max_source_positions=200, max_target_positions=32,
        pooling_kernel_size=4, pooling_type="avg", pooling_position=2,
        quantize_vocab_size=64, quantize_position=2, quantize_causal_block_size=16,
        quantize_encoder_only=True, quantize_causal_encoder=False,
        encoder_causal_attention=False, encoder_causal_convolution=True,
        quantize_ema_decay=0.99, activation_function="gelu", scale_embedding=False)
    cfg._attn_implementation = "eager"
    m = WhisperVQEncoder(cfg).float().eval()
    perturb(m)
    with torch.no_grad():
        for name, p in m.named_parameters():
            if name.endswith("weight") and p.dim() >= 2 and "embed_positions" not in name and "codebook" not in name:
                p.mul_(2.0)
        m.embed_positions.weight.copy_(0.5 * torch.randn_like(m.embed_positions.weight))
        m.embed_positions2.weight.copy_(0.5 * torch.randn_like(m.embed_positions2.weight))

    fe = WhisperFeatureExtractor(feature_size=128)
    n = 20800
    t = torch.arange(n) / 16000.0
    g = torch.Generator().manual_seed(3)
    audio = (0.3 * torch.sin(2 * math.pi * 220 * t) * torch.sin(2 * math.pi * 1.7 * t)
             + 0.2 * torch.sin(2 * math.pi * 523 * t + 0.4) + 0.05 * torch.randn(n, generator=g)).float()

    hidden = {}
    m.layers[cfg.quantize_position - 1].register_forward_hook(lambda mod, i, o: hidden.__setitem__("h", o[0].detach()))
    # The pre-quantization hidden states: the codebook is drawn around them so
    # the nearest codes are well separated.
    stride = m.conv1.stride[0] * m.conv2.stride[0] * cfg.pooling_kernel_size * fe.hop_length
    feats = fe([audio.numpy()], sampling_rate=16000, return_attention_mask=True, return_tensors="pt",
               padding="longest", pad_to_multiple_of=stride)
    def pooled():
        # The hook sees the last layer's output; pooling follows it.
        h = hidden["h"].permute(0, 2, 1)
        k = cfg.pooling_kernel_size
        if h.shape[-1] % k:
            h = torch.nn.functional.pad(h, (0, k - h.shape[-1] % k))
        return torch.nn.functional.avg_pool1d(h, k).permute(0, 2, 1)[0]

    with torch.no_grad():
        m(**feats)
        h = pooled()
        idx = torch.randint(0, h.shape[0], (cfg.quantize_vocab_size,), generator=g)
        m.codebook.weight.copy_(h[idx] + 0.6 * h.std() * torch.randn(cfg.quantize_vocab_size, h.shape[1], generator=g))
        outputs = m(**feats)
    tokens = outputs.quantized_token_ids
    attention_mask = feats.attention_mask[:, ::m.conv1.stride[0] * m.conv2.stride[0]]
    attention_mask = attention_mask[:, ::m.config.pooling_kernel_size]
    assert attention_mask.shape == tokens.shape
    valid = tokens[0][attention_mask[0].bool()]
    h = pooled()
    d = (m.codebook.weight ** 2).sum(1)[None] + (h ** 2).sum(1, keepdim=True) - 2 * h @ m.codebook.weight.t()
    top2 = d.topk(2, dim=1, largest=False).values
    print("tokenizer: tokens", valid.tolist(), "min code gap", float((top2[:, 1] - top2[:, 0]).min()),
          "distance", float(top2[:, 0].mean()))

    os.makedirs(os.path.join(out, "tokenizer"), exist_ok=True)
    state = {"model.encoder." + k: v.contiguous() for k, v in m.state_dict().items()}
    save_file(state, os.path.join(out, "tokenizer", "model.safetensors"))
    cd = cfg.to_dict()
    cd.pop("_attn_implementation", None)
    with open(os.path.join(out, "tokenizer", "config.json"), "w", encoding="utf-8") as f:
        json.dump(cd, f, indent=1, default=str)
    rec["tok_audio"] = audio
    rec["tok_features"] = feats.input_features[0].contiguous()
    rec["tok_feature_mask"] = feats.attention_mask[0].float()
    rec["tok_tokens"] = valid.to(torch.int64)
    return valid.tolist()


# ---------------------------------------------------------------------------
# GLM-4 language model (chatglm layout)


def lm_part(out, chatglm_dir, speech, rec):
    import importlib
    pkg = types.ModuleType("chatglm_ref")
    pkg.__path__ = [chatglm_dir]
    sys.modules["chatglm_ref"] = pkg
    ChatGLMConfig = importlib.import_module("chatglm_ref.configuration_chatglm").ChatGLMConfig
    ChatGLMForConditionalGeneration = importlib.import_module("chatglm_ref.modeling_chatglm").ChatGLMForConditionalGeneration

    torch.manual_seed(2)
    cfg = ChatGLMConfig(num_layers=2, padded_vocab_size=320, vocab_size=320, hidden_size=64, ffn_hidden_size=96,
                        kv_channels=16, num_attention_heads=4, multi_query_attention=True, multi_query_group_num=2,
                        add_qkv_bias=True, add_bias_linear=False, rmsnorm=True, post_layer_norm=True,
                        apply_residual_connection_post_layernorm=False, original_rope=True, rope_ratio=1,
                        seq_length=256, layernorm_epsilon=3.90625e-08, torch_dtype="float32")
    cfg._attn_implementation = "eager"
    cfg.max_length = 256
    cfg.use_cache = False
    cfg.output_hidden_states = False
    cfg.output_attentions = False
    m = ChatGLMForConditionalGeneration(cfg).float().eval()
    # The model is built with skip_init: every parameter is set here.
    with torch.no_grad():
        for name, p in m.named_parameters():
            if p.dim() == 2:
                p.copy_((0.6 if "word_embeddings" in name else 0.2) * torch.randn_like(p))
            elif name.endswith("bias"):
                p.copy_(0.1 * torch.randn_like(p))
            else:
                p.copy_(1 + 0.2 * torch.randn_like(p))
    # Text ids below 200; speech token k is 200 + k; 300.. are the specials
    # (300 begin_of_audio, 301 end_of_audio, 302 user, 303 assistant).
    ids = [310, 311, 304, 5, 17, 42, 8, 302, 300] + [200 + s for s in speech] + [301, 303, 9]
    x = torch.tensor([ids])
    with torch.no_grad():
        logits = m(input_ids=x, use_cache=False, return_dict=True).logits[0]
        greedy = []
        seq = list(ids)
        steps = []
        for _ in range(8):
            row = m(input_ids=torch.tensor([seq]), use_cache=False, return_dict=True).logits[0, -1]
            nxt = int(row.argmax())
            steps.append(row)
            greedy.append(nxt)
            seq.append(nxt)
    print("lm: greedy", greedy)
    os.makedirs(os.path.join(out, "lm"), exist_ok=True)
    state = {k: v.contiguous() for k, v in m.state_dict().items() if "inv_freq" not in k}
    save_file(state, os.path.join(out, "lm", "model.safetensors"))
    cd = cfg.to_dict()
    for k in ("_attn_implementation", "max_length", "use_cache", "output_hidden_states", "output_attentions"):
        cd.pop(k, None)
    cd["model_type"] = "chatglm"
    with open(os.path.join(out, "lm", "config.json"), "w", encoding="utf-8") as f:
        json.dump(cd, f, indent=1, default=str)
    rec["lm_ids"] = torch.tensor(ids, dtype=torch.int64)
    rec["lm_logits"] = logits.contiguous()
    rec["lm_steps"] = torch.stack(steps).contiguous()
    rec["lm_greedy"] = torch.tensor(greedy, dtype=torch.int64)


# ---------------------------------------------------------------------------
# Speech decoder


class Recorder:
    """Records the HiFT sine generator's random draws (Uniform phases, then
    randn_like for the sine noise and the unused noise branch)."""

    def __init__(self, gen_mod):
        self.gen_mod = gen_mod
        self.phases, self.noises = [], []

    def __enter__(self):
        rec = self
        orig_uniform = self.gen_mod.Uniform

        class U(orig_uniform):
            def sample(self, sample_shape=torch.Size()):
                v = super().sample(sample_shape)
                rec.phases.append(v.clone())
                return v

        self.orig_uniform = orig_uniform
        self.gen_mod.Uniform = U
        self.orig_randn_like = torch.randn_like

        def randn_like(t, *a, **k):
            v = rec.orig_randn_like(t, *a, **k)
            rec.noises.append(v.clone())
            return v

        torch.randn_like = randn_like
        return self

    def __exit__(self, *a):
        self.gen_mod.Uniform = self.orig_uniform
        torch.randn_like = self.orig_randn_like


def decoder_part(out, speech, rec):
    from cosyvoice.flow.flow import MaskedDiffWithXvec
    from cosyvoice.flow.flow_matching import ConditionalCFM
    from cosyvoice.flow.decoder import ConditionalDecoder
    from cosyvoice.flow.length_regulator import InterpolateRegulator
    from cosyvoice.transformer.encoder import BlockConformerEncoder
    from cosyvoice.hifigan.generator import HiFTGenerator
    from cosyvoice.hifigan.f0_predictor import ConvRNNF0Predictor
    import cosyvoice.hifigan.generator as gen_mod

    dc = {
        "input_size": 32, "output_size": 16, "spk_embed_dim": 24, "vocab_size": 64, "input_frame_rate": 12.5,
        "encoder": {"output_size": 32, "attention_heads": 2, "linear_units": 64, "num_blocks": 2, "block_size": 4},
        "length_regulator": {"sampling_ratios": [1, 1]},
        "cfm": {"sigma_min": 1e-06, "t_scheduler": "cosine", "inference_cfg_rate": 0.7, "n_timesteps": 10},
        "estimator": {"in_channels": 64, "out_channels": 16, "channels": [32, 32], "attention_head_dim": 8,
                      "n_blocks": 1, "num_mid_blocks": 2, "num_heads": 2, "act_fn": "gelu"},
        "hift": {"in_channels": 16, "base_channels": 32, "nb_harmonics": 8, "sampling_rate": 22050,
                 "nsf_alpha": 0.1, "nsf_sigma": 0.003, "nsf_voiced_threshold": 10,
                 "upsample_rates": [8, 8], "upsample_kernel_sizes": [16, 16],
                 "istft_params": {"n_fft": 16, "hop_len": 4},
                 "resblock_kernel_sizes": [3, 7, 11], "resblock_dilation_sizes": [[1, 3, 5], [1, 3, 5], [1, 3, 5]],
                 "source_resblock_kernel_sizes": [7, 11], "source_resblock_dilation_sizes": [[1, 3, 5], [1, 3, 5]],
                 "lrelu_slope": 0.1, "audio_limit": 0.99, "f0_cond_channels": 32},
    }
    torch.manual_seed(4)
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
    perturb(flow)
    with torch.no_grad():
        for name, p in flow.named_parameters():
            if "pos_bias" in name:
                p.copy_(0.3 * torch.randn_like(p))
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
    with torch.no_grad():
        for name, p in hift.named_parameters():
            if name.endswith("alpha"):
                p.copy_(1 + 0.3 * torch.rand_like(p))
            elif name.endswith("bias"):
                p.add_(0.05 * torch.randn_like(p))
        # F0 around 150-300 Hz, so most frames are voiced (threshold 10 Hz).
        hift.f0_predictor.classifier.bias.fill_(200.0)
        hift.f0_predictor.classifier.weight.mul_(30.0)

    os.makedirs(os.path.join(out, "decoder"), exist_ok=True)
    torch.save({k: v.contiguous() for k, v in flow.state_dict().items()}, os.path.join(out, "decoder", "flow.pt"))
    torch.save({k: v.contiguous() for k, v in hift.state_dict().items()}, os.path.join(out, "decoder", "hift.pt"))
    with open(os.path.join(out, "decoder", "config.json"), "w", encoding="utf-8") as f:
        json.dump(dc, f, indent=1)

    tokens = torch.tensor([speech], dtype=torch.int32)
    empty_tok = torch.zeros(1, 0, dtype=torch.int32)
    empty_feat = torch.zeros(1, 0, dc["output_size"])
    emb = torch.zeros(1, dc["spk_embed_dim"])

    rec_last = {}

    def run(tok, ptok, pfeat):
        noise = {}
        orig = torch.randn_like

        def rl(t, *a, **k):
            v = orig(t, *a, **k)
            noise["z"] = v.clone()
            return v

        torch.randn_like = rl
        try:
            mel = flow.inference(token=tok, token_len=torch.tensor([tok.shape[1]], dtype=torch.int32),
                                 prompt_token=ptok, prompt_token_len=torch.tensor([ptok.shape[1]], dtype=torch.int32),
                                 prompt_feat=pfeat, prompt_feat_len=torch.tensor([pfeat.shape[1]], dtype=torch.int32),
                                 embedding=emb)
        finally:
            torch.randn_like = orig
        f0 = {}
        hook = hift.f0_predictor.register_forward_hook(lambda mod, i, o: f0.__setitem__("f0", o.detach().clone()))
        with Recorder(gen_mod) as r, torch.no_grad():
            speech_out, src = hift.inference(mel=mel, cache_source=torch.zeros(1, 1, 0))
        hook.remove()
        phase = r.phases[0].clone()
        phase[:, 0, :] = 0  # SineGen zeroes the fundamental's phase after drawing
        rec_last.update(f0=f0["f0"][0].contiguous(), source=src[0, 0].contiguous())
        return mel, noise["z"], phase, r.noises[0], speech_out

    mel, z, ph, nz, wav = run(tokens, empty_tok, empty_feat)
    print("decoder: mel", tuple(mel.shape), "wav", tuple(wav.shape), float(wav.abs().mean()))
    rec["dec_tokens"] = tokens[0].to(torch.int64)
    rec["dec_noise"] = z[0].contiguous()
    rec["dec_mel"] = mel[0].contiguous()
    rec["dec_phase"] = ph.reshape(-1).contiguous()
    rec["dec_sine_noise"] = nz[0].contiguous()
    rec["dec_wav"] = wav[0].contiguous()
    rec["dec_f0"] = rec_last["f0"]
    rec["dec_source"] = rec_last["source"]

    # Streaming: the second chunk with the first as prompt.
    k = 6
    t1, t2 = tokens[:, :k], tokens[:, k:]
    mel1, _, _, _, _ = run(t1, empty_tok, empty_feat)
    mel2, z2, ph2, nz2, wav2 = run(t2, t1, mel1.transpose(1, 2).contiguous())
    print("decoder chunk 2: mel", tuple(mel2.shape), "prompt", tuple(mel1.shape))
    rec["dec2_prompt_mel"] = mel1[0].contiguous()
    rec["dec2_noise"] = z2[0].contiguous()
    rec["dec2_mel"] = mel2[0].contiguous()
    rec["dec2_phase"] = ph2.reshape(-1).contiguous()
    rec["dec2_sine_noise"] = nz2[0].contiguous()
    rec["dec2_wav"] = wav2[0].contiguous()
    return k


def main():
    out = os.path.join(sys.argv[1], "glm4-voice-tiny")
    gv, matcha, chatglm = sys.argv[2], sys.argv[3], sys.argv[4]
    # transformers and diffusers probe for scipy: import them before the shim.
    import transformers  # noqa: F401
    import diffusers.models.attention  # noqa: F401
    import diffusers.models.attention_processor  # noqa: F401
    import diffusers.models.lora  # noqa: F401
    from transformers import WhisperFeatureExtractor  # noqa: F401
    shim_modules()
    sys.path.insert(0, gv)
    sys.path.insert(0, matcha)
    os.makedirs(out, exist_ok=True)
    rec = {}
    speech = tokenizer_part(out, rec)
    lm_part(out, chatglm, speech, rec)
    k = decoder_part(out, speech, rec)
    save_file({n: v.contiguous() for n, v in rec.items()}, os.path.join(out, "ref.safetensors"))
    with open(os.path.join(out, "cases.json"), "w", encoding="utf-8") as f:
        json.dump({"audio_offset": 200, "begin_audio": 300, "end_audio": 301, "user": 302, "assistant": 303,
                   "chunk": k}, f, indent=1)


if __name__ == "__main__":
    main()
