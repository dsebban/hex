#!/usr/bin/env python3
"""Export Cohere Transcribe 2.0 Nano to the Hex keyboard Core ML bundle.

Produces the layout consumed by ``ios/HEXShared/CohereNanoModelStore.swift``:

    CohereNanoEncoder.mlpackage   mel + subsampling masks -> cross K/V (+ alignment states)
    CohereNanoDecoder.mlpackage   one decode step with external KV caches
    embed_tokens_<V>x1024_i8.bin  external int8 token embedding table
    embed_scales_<V>_f16.bin      one fp16 scale per token row
    dec_rope_cos/sin_256x128_f16.bin
    mel_filters_128x257_f32.bin
    tokenizer.json, metadata.json, LICENSES.md

The conversion is vocab-aware: the stock model (16,384 tokens) and the Hebrew
init model (17,884 tokens) use the same architecture and differ only in the
embedding/logits width and the sidecar names.

Usage:
    python scripts/export-cohere-nano-coreml.py \
        --model <hebrew-candidate-repo> \
        --output dist/cohere-nano-hevocab-init
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
import time
import zipfile
from pathlib import Path

import coremltools as ct
import numpy as np
import torch
from huggingface_hub import hf_hub_download, model_info
from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor

T_MEL = 3504
T_ENC = 438
MEL_BINS = 128
MAX_DECODE_TOKENS = 256
N_FFT = 512
HOP_LENGTH = 160
WIN_LENGTH = 400
PRE_EMPHASIS = 0.97

PROMPT_PREFIX = [13764, 7, 4]
PNC_TOKEN_ID = 5
NOPNC_TOKEN_ID = 6
VERBATIM_TOKEN_ID = 221
CLEAN_TOKEN_ID = 222
EOS_TOKEN_ID = 3
AUTO_LANG_TOKEN_ID = 21
LANGUAGE_TOKEN_IDS = {
    "ar": 28, "de": 76, "el": 77, "en": 62, "es": 169, "fr": 69, "it": 97,
    "ja": 98, "ko": 110, "nl": 60, "pl": 148, "pt": 149, "vi": 194, "zh": 50,
}


def rotate_half(x, half):
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


def apply_rope(q, k, cos, sin, half):
    return q * cos + rotate_half(q, half) * sin, k * cos + rotate_half(k, half) * sin


def repeat_kv(x, n_rep, heads, kv_heads, seq, dim):
    return x[:, :, None, :, :].expand(1, kv_heads, n_rep, seq, dim).reshape(1, heads, seq, dim)


class EncoderWrapper(torch.nn.Module):
    """Fixed 35 s window encoder with explicit masks, returning the decoder's cross K/V."""

    def __init__(self, model):
        super().__init__()
        self.model = model
        self.enc = model.model.encoder
        cfg = self.enc.config
        self.heads = cfg.num_attention_heads
        self.head_dim = cfg.head_dim
        self.scale = self.head_dim ** -0.5
        self.h8 = model.config.alignment_head_config.word_timestamp_layer
        self.h18 = model.config.alignment_head_config.word_boundary_layer
        self.dec_heads = model.model.decoder.config.num_attention_heads
        self.dec_head_dim = model.model.decoder.config.head_dim

    def forward(self, mel, sub1, sub2, sub3, enc_mask):
        s = self.enc.subsampler
        h = mel.unsqueeze(1)
        layers = s.layers
        # The reference masks after every Conv2d, including the 1x1 pointwise ones.
        h = layers[0](h) * sub1
        h = layers[1](h)
        h = layers[2](h) * sub2
        h = layers[3](h) * sub2
        h = layers[4](h)
        h = layers[5](h) * sub3
        h = layers[6](h) * sub3
        h = layers[7](h)
        T = T_ENC
        h = h.transpose(1, 2).reshape(1, T, -1)
        x = s.linear(h)

        pos = torch.arange(T, device=x.device, dtype=torch.float32)[None]
        inv = self.enc.rotary_emb.inv_freq.float()
        freqs = pos[..., None] * inv[None, None, :]
        emb = torch.cat((freqs, freqs), dim=-1)
        cos = emb.cos()[:, None, :, :]
        sin = emb.sin()[:, None, :, :]

        mask = (1.0 - enc_mask)[:, None, None, :] * -10000.0
        conv_mask = enc_mask[:, None, :]

        h8 = h18 = None
        for i, block in enumerate(self.enc.layers):
            residual = x
            x = residual + 0.5 * block.feed_forward1(block.norm_feed_forward1(x))

            residual = x
            a = block.self_attn
            y = block.norm_self_att(x)
            q = a.q_norm(a.q_proj(y).view(1, T, self.heads, self.head_dim)).transpose(1, 2)
            k = a.k_norm(a.k_proj(y).view(1, T, self.heads, self.head_dim)).transpose(1, 2)
            v = a.v_proj(y).view(1, T, self.heads, self.head_dim).transpose(1, 2)
            q, k = apply_rope(q, k, cos, sin, self.head_dim // 2)
            scores = torch.matmul(q, k.transpose(2, 3)) * self.scale + mask
            probs = torch.softmax(scores.float(), dim=-1).to(q.dtype)
            out = torch.matmul(probs, v).transpose(1, 2).reshape(1, T, -1)
            x = residual + a.o_proj(out)

            residual = x
            c = block.conv
            y = c.pointwise_conv1(block.norm_conv(x).transpose(1, 2))
            y = torch.nn.functional.glu(y, dim=1) * conv_mask
            y = c.pointwise_conv2(c.activation(c.norm(c.depthwise_conv(y)))).transpose(1, 2)
            x = residual + y

            residual = x
            x = residual + 0.5 * block.feed_forward2(block.norm_feed_forward2(x))
            if i == self.h8:
                h8 = x
            if i == self.h18:
                h18 = x

        enc_out = self.enc.out_norm(x)
        proj = self.model.model.multi_modal_projector(enc_out)
        ks, vs = [], []
        for layer in self.model.model.decoder.layers:
            attn = layer.encoder_attn
            ks.append(attn.k_norm(attn.k_proj(proj).view(1, T, self.dec_heads, self.dec_head_dim)).transpose(1, 2)[0])
            vs.append(attn.v_proj(proj).view(1, T, self.dec_heads, self.dec_head_dim).transpose(1, 2)[0])
        return torch.stack(ks), torch.stack(vs), h8, h18


class DecoderWrapper(torch.nn.Module):
    """One greedy decode step: token embedding + caches + biases -> logits and new self K/V."""

    def __init__(self, model):
        super().__init__()
        self.dec = model.model.decoder
        self.proj = model.proj_out
        cfg = self.dec.config
        self.heads = cfg.num_attention_heads
        self.kv_heads = cfg.num_key_value_heads
        self.head_dim = cfg.head_dim
        self.scale = self.head_dim ** -0.5

    def forward(self, token_embed, rope_cos, rope_sin, self_k, self_v, self_bias,
                cross_k, cross_v, cross_bias):
        x = token_embed
        new_ks, new_vs = [], []
        for i, layer in enumerate(self.dec.layers):
            residual = x
            a = layer.self_attn
            y = layer.input_layernorm(x)
            q = a.q_norm(a.q_proj(y).view(1, 1, self.heads, self.head_dim)).transpose(1, 2)
            k = a.k_norm(a.k_proj(y).view(1, 1, self.kv_heads, self.head_dim)).transpose(1, 2)
            v = a.v_proj(y).view(1, 1, self.kv_heads, self.head_dim).transpose(1, 2)
            q, k = apply_rope(q, k, rope_cos, rope_sin, self.head_dim // 2)
            new_ks.append(k[0])
            new_vs.append(v[0])
            keys = torch.cat([self_k[i], k[0]], dim=1)
            vals = torch.cat([self_v[i], v[0]], dim=1)
            keys = repeat_kv(keys[None], self.heads // self.kv_heads, self.heads, self.kv_heads,
                             MAX_DECODE_TOKENS + 1, self.head_dim)
            vals = repeat_kv(vals[None], self.heads // self.kv_heads, self.heads, self.kv_heads,
                             MAX_DECODE_TOKENS + 1, self.head_dim)
            scores = torch.matmul(q, keys.transpose(2, 3)) * self.scale + self_bias
            probs = torch.softmax(scores.float(), dim=-1).to(q.dtype)
            out = torch.matmul(probs, vals).transpose(1, 2).reshape(1, 1, -1)
            x = residual + a.o_proj(out)

            residual = x
            ca = layer.encoder_attn
            qc = ca.q_norm(ca.q_proj(layer.post_attention_layernorm(x)).view(1, 1, self.heads, self.head_dim)).transpose(1, 2)
            scores = torch.matmul(qc, cross_k[i][None].transpose(2, 3)) * self.scale + cross_bias
            probs = torch.softmax(scores.float(), dim=-1).to(qc.dtype)
            out = torch.matmul(probs, cross_v[i][None]).transpose(1, 2).reshape(1, 1, -1)
            x = residual + ca.o_proj(out)

            residual = x
            x = residual + layer.mlp(layer.final_layernorm(x))

        x = self.dec.norm(x)
        return self.proj(x).reshape(1, -1), torch.stack(new_ks), torch.stack(new_vs)


def quantize_int8_pc(model):
    from coremltools.optimize.coreml import OpLinearQuantizerConfig, OptimizationConfig, linear_quantize_weights
    config = OptimizationConfig(
        global_config=OpLinearQuantizerConfig(mode="linear_symmetric", dtype="int8", granularity="per_channel")
    )
    return linear_quantize_weights(model, config=config)


def convert_encoder(model, destination: Path):
    wrapper = EncoderWrapper(model).eval()
    examples = (
        torch.zeros(1, T_MEL, MEL_BINS),
        torch.ones(1, 1, T_MEL // 2, 1),
        torch.ones(1, 1, T_MEL // 4, 1),
        torch.ones(1, 1, T_MEL // 8, 1),
        torch.ones(1, T_ENC),
    )
    with torch.no_grad():
        traced = torch.jit.trace(wrapper, examples, strict=False)
    mlmodel = ct.convert(
        traced,
        inputs=[
            ct.TensorType(name="mel", shape=(1, T_MEL, MEL_BINS), dtype=np.float16),
            ct.TensorType(name="sub_mask1", shape=(1, 1, T_MEL // 2, 1), dtype=np.float16),
            ct.TensorType(name="sub_mask2", shape=(1, 1, T_MEL // 4, 1), dtype=np.float16),
            ct.TensorType(name="sub_mask3", shape=(1, 1, T_MEL // 8, 1), dtype=np.float16),
            ct.TensorType(name="enc_mask", shape=(1, T_ENC), dtype=np.float16),
        ],
        outputs=[
            ct.TensorType(name="cross_k"), ct.TensorType(name="cross_v"),
            ct.TensorType(name="h_layer8"), ct.TensorType(name="h_layer18"),
        ],
        convert_to="mlprogram",
        minimum_deployment_target=ct.target.iOS18,
        compute_precision=ct.precision.FLOAT16,
    )
    model_path = destination / "CohereNanoEncoder.mlpackage"
    if model_path.exists():
        shutil.rmtree(model_path)
    quantize_int8_pc(mlmodel).save(model_path)
    return model_path


def convert_decoder(model, destination: Path):
    wrapper = DecoderWrapper(model).eval()
    examples = (
        torch.zeros(1, 1, model.config.decoder_config.hidden_size),
        torch.zeros(1, 1, 1, model.config.decoder_config.head_dim),
        torch.zeros(1, 1, 1, model.config.decoder_config.head_dim),
        torch.zeros(model.config.decoder_config.num_hidden_layers, model.config.decoder_config.num_key_value_heads,
                    MAX_DECODE_TOKENS, model.config.decoder_config.head_dim),
        torch.zeros(model.config.decoder_config.num_hidden_layers, model.config.decoder_config.num_key_value_heads,
                    MAX_DECODE_TOKENS, model.config.decoder_config.head_dim),
        torch.zeros(1, 1, 1, MAX_DECODE_TOKENS + 1),
        torch.zeros(model.config.decoder_config.num_hidden_layers, model.config.decoder_config.num_attention_heads,
                    T_ENC, model.config.decoder_config.head_dim),
        torch.zeros(model.config.decoder_config.num_hidden_layers, model.config.decoder_config.num_attention_heads,
                    T_ENC, model.config.decoder_config.head_dim),
        torch.zeros(1, 1, 1, T_ENC),
    )
    with torch.no_grad():
        traced = torch.jit.trace(wrapper, examples, strict=False)
    mlmodel = ct.convert(
        traced,
        inputs=[
            ct.TensorType(name="token_embed", shape=(1, 1, model.config.decoder_config.hidden_size), dtype=np.float16),
            ct.TensorType(name="rope_cos", shape=(1, 1, 1, model.config.decoder_config.head_dim), dtype=np.float16),
            ct.TensorType(name="rope_sin", shape=(1, 1, 1, model.config.decoder_config.head_dim), dtype=np.float16),
            ct.TensorType(name="self_k_cache", shape=(model.config.decoder_config.num_hidden_layers,
                                                      model.config.decoder_config.num_key_value_heads,
                                                      MAX_DECODE_TOKENS, model.config.decoder_config.head_dim), dtype=np.float16),
            ct.TensorType(name="self_v_cache", shape=(model.config.decoder_config.num_hidden_layers,
                                                      model.config.decoder_config.num_key_value_heads,
                                                      MAX_DECODE_TOKENS, model.config.decoder_config.head_dim), dtype=np.float16),
            ct.TensorType(name="self_attn_bias", shape=(1, 1, 1, MAX_DECODE_TOKENS + 1), dtype=np.float16),
            ct.TensorType(name="cross_k", shape=(model.config.decoder_config.num_hidden_layers,
                                                 model.config.decoder_config.num_attention_heads,
                                                 T_ENC, model.config.decoder_config.head_dim), dtype=np.float16),
            ct.TensorType(name="cross_v", shape=(model.config.decoder_config.num_hidden_layers,
                                                 model.config.decoder_config.num_attention_heads,
                                                 T_ENC, model.config.decoder_config.head_dim), dtype=np.float16),
            ct.TensorType(name="cross_attn_bias", shape=(1, 1, 1, T_ENC), dtype=np.float16),
        ],
        outputs=[ct.TensorType(name="logits"), ct.TensorType(name="new_self_k"), ct.TensorType(name="new_self_v")],
        convert_to="mlprogram",
        minimum_deployment_target=ct.target.iOS18,
        compute_precision=ct.precision.FLOAT16,
    )
    model_path = destination / "CohereNanoDecoder.mlpackage"
    if model_path.exists():
        shutil.rmtree(model_path)
    quantize_int8_pc(mlmodel).save(model_path)
    return model_path


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_sidecars(model_id: str, model, destination: Path, revision: str):
    cfg = model.config
    vocab = cfg.decoder_config.vocab_size
    embed_dim = cfg.decoder_config.hidden_size

    weight = model.get_input_embeddings().weight.detach().cpu().float().numpy()
    scales = (np.abs(weight).max(axis=1) / 127.0).astype(np.float32)
    quantized = np.clip(np.rint(weight / scales[:, None]), -127, 127).astype(np.int8)
    (destination / f"embed_tokens_{vocab}x{embed_dim}_i8.bin").write_bytes(quantized.tobytes())
    (destination / f"embed_scales_{vocab}_f16.bin").write_bytes(scales.astype(np.float16).tobytes())

    head_dim = cfg.decoder_config.head_dim
    inv = model.model.decoder.rotary_emb.inv_freq.float()
    positions = torch.arange(MAX_DECODE_TOKENS, dtype=torch.float32)[:, None]
    freqs = positions * inv[None, :]
    emb = torch.cat((freqs, freqs), dim=-1)
    (destination / "dec_rope_cos_256x128_f16.bin").write_bytes(emb.cos().to(torch.float16).numpy().tobytes())
    (destination / "dec_rope_sin_256x128_f16.bin").write_bytes(emb.sin().to(torch.float16).numpy().tobytes())

    processor = AutoProcessor.from_pretrained(model_id, revision=revision)
    mel = processor.feature_extractor.mel_filters.detach().cpu().numpy().astype(np.float32)
    (destination / "mel_filters_128x257_f32.bin").write_bytes(mel.tobytes())

    tokenizer_path = Path(hf_hub_download(model_id, "tokenizer.json", revision=revision))
    shutil.copyfile(tokenizer_path, destination / "tokenizer.json")
    if head_dim != 128:
        raise SystemExit(f"unexpected decoder head_dim {head_dim}")


def write_metadata(model_id: str, model, destination: Path, source_revision: str):
    cfg = model.config
    vocab = cfg.decoder_config.vocab_size
    files = {}
    for path in sorted(destination.rglob("*")):
        if path.is_file() and path.name not in {"metadata.json", "candidate.json"} and path.suffix not in {".zip", ".sha256"}:
            rel = path.relative_to(destination).as_posix()
            files[rel] = {"bytes": path.stat().st_size, "sha256": sha256_file(path)}
    metadata = {
        "autoLangTokenId": AUTO_LANG_TOKEN_ID,
        "cleanTokenId": CLEAN_TOKEN_ID,
        "decoderLayers": cfg.decoder_config.num_hidden_layers,
        "embedDim": cfg.decoder_config.hidden_size,
        "eosTokenId": EOS_TOKEN_ID,
        "externalEmbedding": True,
        "files": files,
        "headDim": cfg.decoder_config.head_dim,
        "hopLength": HOP_LENGTH,
        "kvHeads": cfg.decoder_config.num_key_value_heads,
        "languageTokenIds": LANGUAGE_TOKEN_IDS,
        "license": "Apache-2.0",
        "maxDecodeTokens": MAX_DECODE_TOKENS,
        "melBins": MEL_BINS,
        "minimumIOS": "18.0",
        "modelId": model_id,
        "nFft": N_FFT,
        "nopncTokenId": NOPNC_TOKEN_ID,
        "pncTokenId": PNC_TOKEN_ID,
        "preEmphasis": PRE_EMPHASIS,
        "promptPrefix": PROMPT_PREFIX,
        "quantization": "int8_pc",
        "sampleRate": 16000,
        "schemaVersion": 1,
        "sourceRevision": source_revision,
        "tEnc": T_ENC,
        "tMel": T_MEL,
        "verbatimTokenId": VERBATIM_TOKEN_ID,
        "vocabSize": vocab,
        "winLength": WIN_LENGTH,
        "windowSeconds": 35,
    }
    # `metadata.json` must not hash itself.
    metadata["files"].pop("metadata.json", None)
    (destination / "metadata.json").write_text(json.dumps(metadata, indent=2, sort_keys=True) + "\n")


def write_licenses(model_id: str, source_revision: str, destination: Path):
    text = f"""# Licenses

## Cohere Transcribe 2.0 Nano (Core ML conversion)

- Upstream model: `{model_id}`
- Source revision: `{source_revision}`
- Source URL: https://huggingface.co/{model_id}
- License: Apache License, Version 2.0 (https://www.apache.org/licenses/LICENSE-2.0)
- Conversion: Core ML `mlprogram` (iOS 18+, linear symmetric per-channel `int8` weights, external `int8` token embedding table, SafeRMSNorm, fused cross-attention K/V projection, 35 s encoder window).

Licensed under the Apache License, Version 2.0 (the "License"); you may not use
these model weights except in compliance with the License. You may obtain a copy
of the License at http://www.apache.org/licenses/LICENSE-2.0.

Unless required by applicable law or agreed to in writing, software distributed
under the License is distributed on an "AS IS" BASIS, WITHOUT WARRANTIES OR
CONDITIONS OF ANY KIND, either express or implied. See the License for the
specific language governing permissions and limitations under the License.
"""
    (destination / "LICENSES.md").write_text(text)


def zip_bundle(destination: Path, vocab: int):
    # The archive holds exactly the installer-facing bundle; candidate metadata stays outside it.
    archive = destination / f"CohereTranscribe2Nano-{vocab}-int8.zip"
    with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for path in sorted(destination.rglob("*")):
            if not path.is_file() or path.name == "candidate.json" or path.suffix in {".zip", ".sha256"}:
                continue
            zf.write(path, path.relative_to(destination).as_posix())
    digest = sha256_file(archive)
    (destination / f"{archive.name}.sha256").write_text(f"{digest}  {archive.name}\n")
    return archive, digest


def write_candidate(destination: Path, model_id: str, revision: str, vocab: int,
                    archive: Path | None, digest: str | None):
    bundle_bytes = sum(
        path.stat().st_size for path in destination.rglob("*")
        if path.is_file() and path.name not in {"candidate.json"} and path.suffix not in {".zip", ".sha256"}
    )
    candidate = {
        "modelId": model_id,
        "sourceRevision": revision,
        "vocabSize": vocab,
        "quantization": "int8_pc",
        "bundleBytes": bundle_bytes,
        "generatedAt": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    if archive is not None and digest is not None:
        candidate["zip"] = {
            "name": archive.name,
            "bytes": archive.stat().st_size,
            "sha256": digest,
        }
    (destination / "candidate.json").write_text(json.dumps(candidate, indent=2, sort_keys=True) + "\n")
    return candidate


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="CohereLabs/cohere-transcribe-2.0-nano")
    parser.add_argument("--revision", default=None, help="commit SHA or ref; resolved to a full SHA before any load")
    parser.add_argument("--expected-vocab", type=int, default=None, help="fail unless the model vocabulary matches")
    parser.add_argument("--output", default=None)
    parser.add_argument("--reuse", action="store_true", help="reuse existing .mlpackage directories")
    parser.add_argument("--no-zip", action="store_true")
    parser.add_argument("--dry-run", action="store_true", help="resolve and load pinned inputs without converting")
    args = parser.parse_args()

    started = time.time()
    info = model_info(args.model, revision=args.revision)
    revision = info.sha
    if not revision or len(revision) != 40 or any(c not in "0123456789abcdef" for c in revision):
        raise SystemExit(f"could not resolve a full commit SHA for {args.model}: {revision!r}")
    model = AutoModelForSpeechSeq2Seq.from_pretrained(args.model, dtype=torch.float32, revision=revision).eval()
    vocab = model.config.decoder_config.vocab_size
    if args.expected_vocab is not None and vocab != args.expected_vocab:
        raise SystemExit(f"vocabulary {vocab} does not match --expected-vocab {args.expected_vocab}")
    output = Path(args.output or f"coreml/main-{revision}")
    requested = f" requested {args.revision}" if args.revision and args.revision != revision else ""
    print(f"EXPORT source {args.model} revision {revision}{requested} vocab {vocab}", flush=True)
    if args.dry_run:
        AutoProcessor.from_pretrained(args.model, revision=revision)
        tokenizer_path = Path(hf_hub_download(args.model, "tokenizer.json", revision=revision))
        print(f"EXPORT dry_run tokenizer {sha256_file(tokenizer_path)} {tokenizer_path}", flush=True)
        return
    output.mkdir(parents=True, exist_ok=True)
    if not (args.reuse and (output / "CohereNanoEncoder.mlpackage").exists()):
        convert_encoder(model, output)
        print(f"EXPORT encoder {sha256_file(output / 'CohereNanoEncoder.mlpackage/Data/com.apple.CoreML/weights/weight.bin')}", flush=True)
    if not (args.reuse and (output / "CohereNanoDecoder.mlpackage").exists()):
        convert_decoder(model, output)
        print(f"EXPORT decoder {sha256_file(output / 'CohereNanoDecoder.mlpackage/Data/com.apple.CoreML/weights/weight.bin')}", flush=True)

    write_sidecars(args.model, model, output, revision)
    write_licenses(args.model, revision, output)
    write_metadata(args.model, model, output, revision)

    sizes = {p.name: p.stat().st_size for p in output.iterdir() if p.is_file()}
    bundle_bytes = sum(
        p.stat().st_size for p in output.rglob("*")
        if p.is_file() and p.name != "candidate.json" and p.suffix not in {".zip", ".sha256"}
    )
    print("EXPORT files " + json.dumps(sizes, sort_keys=True), flush=True)
    print(f"EXPORT bundle_bytes {bundle_bytes}", flush=True)
    archive = digest = None
    if not args.no_zip:
        archive, digest = zip_bundle(output, vocab)
        print(f"EXPORT zip {archive} bytes {archive.stat().st_size} sha256 {digest}", flush=True)
    candidate = write_candidate(output, args.model, revision, vocab, archive, digest)
    print("EXPORT candidate " + json.dumps(candidate, sort_keys=True), flush=True)
    print(f"EXPORT elapsed {time.time() - started:.1f}s", flush=True)


if __name__ == "__main__":
    main()

