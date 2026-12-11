# Cohere Nano Core ML bundle

The iOS keyboard runs Cohere Transcribe 2.0 Nano as two prebuilt Core ML
`mlprogram` packages plus external tables. `ios/HEXShared/CohereNanoModelStore.swift`
owns the file layout; `CohereNanoRuntime.swift` owns the decode loop.

## Files

| File | Bytes (16,384 vocab) | Purpose |
| --- | --- | --- |
| `CohereNanoEncoder.mlpackage` | 352 MB package | 35 s log-mel encoder, returns cross-attention K/V |
| `CohereNanoDecoder.mlpackage` | 72 MB package | one greedy decode step with external KV caches |
| `embed_tokens_<V>x1024_i8.bin` | `V * 1024` | external token embedding, int8 rows |
| `embed_scales_<V>_f16.bin` | `V * 2` | one fp16 scale per embedding row |
| `dec_rope_cos_256x128_f16.bin` | 65,536 | decoder RoPE cosines for positions 0...255 |
| `dec_rope_sin_256x128_f16.bin` | 65,536 | decoder RoPE sines |
| `mel_filters_128x257_f32.bin` | 131,584 | NeMo/HF mel filterbank, row-major 128 x 257 |
| `tokenizer.json` | model-specific | Hugging Face BPE tokenizer |
| `metadata.json` | ~3 KB | bundle contract and file hashes |
| `LICENSES.md` | ~1 KB | Apache-2.0 notice |

`metadata.json` records `vocabSize` and `embedDim`. The app expects the Hebrew
vocabulary, 17,884 tokens (`CohereNanoModelStore.vocabSize`). Sidecar names embed
those values, so a 17,884-token bundle uses
`embed_tokens_17884x1024_i8.bin` and `embed_scales_17884_f16.bin`.

## Encoder

All tensors are float16.

| Direction | Name | Shape |
| --- | --- | --- |
| input | `mel` | `[1, 3504, 128]` |
| input | `sub_mask1` | `[1, 1, 1752, 1]` |
| input | `sub_mask2` | `[1, 1, 876, 1]` |
| input | `sub_mask3` | `[1, 1, 438, 1]` |
| input | `enc_mask` | `[1, 438]` |
| output | `cross_k` | `[4, 8, 438, 128]` |
| output | `cross_v` | `[4, 8, 438, 128]` |
| output | `h_layer8` | `[1, 438, 768]` |
| output | `h_layer18` | `[1, 438, 768]` |

The masks are binary valid-frame gates after each 2x subsampling convolution
and for the encoder frames. `h_layer8`/`h_layer18` feed the alignment heads and
are unused by the keyboard. Cross K/V are produced for all four decoder layers,
with the encoder-to-decoder projection fused into the encoder.

## Decoder

All tensors are float16.

| Direction | Name | Shape |
| --- | --- | --- |
| input | `token_embed` | `[1, 1, 1024]` |
| input | `rope_cos` | `[1, 1, 1, 128]` |
| input | `rope_sin` | `[1, 1, 1, 128]` |
| input | `self_k_cache` | `[4, 4, 256, 128]` |
| input | `self_v_cache` | `[4, 4, 256, 128]` |
| input | `self_attn_bias` | `[1, 1, 1, 257]` |
| input | `cross_k` | `[4, 8, 438, 128]` |
| input | `cross_v` | `[4, 8, 438, 128]` |
| input | `cross_attn_bias` | `[1, 1, 1, 438]` |
| output | `logits` | `[1, V]` (16,384 or 17,884) |
| output | `new_self_k` | `[4, 4, 1, 128]` |
| output | `new_self_v` | `[4, 4, 1, 128]` |

The runtime reads row `step` from the external int8 embedding, dequantizes it
with the row's fp16 scale, and passes the full 256-slot KV caches. The model
attends over the cache plus the current token; the caller scatters
`new_self_k`/`new_self_v` into slot `step` afterwards.

## Quantization

- Encoder and decoder weights: linear symmetric per-channel `int8`, one fp16
  scale per output channel, emitted as `constexpr_blockwise_shift_scale` by
  coremltools for the iOS 18 deployment target.
- The decoder includes the output projection, so the `logits` width is the
  vocabulary size.
- External embedding: `scale[token] = max(abs(row)) / 127` as fp16, then
  `q = clamp(round(row / scale), -127, 127)` as int8. This reproduces the v1
  embedding and scale files byte for byte.

## Frontend

16 kHz mono, 512-point FFT, 400-sample Hann window, 160-sample hop, 257 power
bins, 128 mel bins, log guard `2^-24`, per-mel-bin mean/variance normalization
over valid frames, and a 35 s (560,000-sample) chunk. Long recordings split at
the lowest-RMS 100 ms window between 28 s and 34.5 s. The encoder receives
3,504 mel frames with zero padding.

## Export

```sh
python scripts/export-cohere-nano-coreml.py \
  --model <hebrew-candidate-repo> \
  --revision <full-commit-sha> \
  --expected-vocab 17884
```

The script resolves `--revision` (or the current HEAD, once) with `model_info`,
requires a full 40-character commit SHA, and passes that SHA to the model, the
processor, and the tokenizer download. It never lets a load follow a moving
branch. With no `--output`, it writes `coreml/main-<full-sha>/`.

The script downloads the model, traces the fixed-shape encoder and decoder,
converts to an iOS 18 mlprogram, quantizes per channel, writes the sidecars and
metadata, and produces a zip plus `.sha256`. The stock model produces the
16,384 layout; any vocab only changes the decoder logits width and the two
embedding file names. `--expected-vocab 17884` makes a trained export fail if
the checkpoint vocabulary drifted.

## Private candidates

The initialization model is not a release. A candidate folder contains the
installer-facing bundle plus:

- `CohereTranscribe2Nano-<V>-int8.zip` and its `.sha256`
- `candidate.json` with `modelId`, `sourceRevision`, `vocabSize`,
  `bundleBytes`, and the zip's `bytes` and `sha256`

`candidate.json` and the zip stay out of the archive, so the zip contains
exactly the files the installer accepts. The trained candidate supplies its own
revision, zip size, and SHA; copy `bytes` and `sha256` from `candidate.json`
into `CohereNanoModelStore.bundledRelease` only when promoting it to a release.

## Parity

On three synthesized clips (English 2.7 s, Hebrew 2.9 s, English 9.9 s), the
16,384 export and the shipped v1 bundle produced identical transcripts and
identical top-1 tokens at every decode step (20/20, 29/29, 46/46). The decoder
weight file is byte-identical to v1 (`97126c19...`); the encoder differs only in
packaging, with matching I/O and cross-K/V differences below 0.9 on fp16
activations. The 17,884 export matched the HF model's greedy transcripts
exactly after dropping the EOS marker.

The Swift runtime was also exercised on this Mac against the 17,884 candidate:
it transcribed both clips through the automatic-language path (`token 21`) and
a decoder step seeded with token 17,880 (a Hebrew piece, `כוח`) returned finite
17,884-wide logits. An iOS app/keyboard build was not possible on this runner
because only the Command Line Tools are installed, with no iOS SDK; iPhone
jetsam and latency remain unverified.
