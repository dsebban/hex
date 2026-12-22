# Speech model benchmarks

How we compare Hex's Hebrew + English Nano with the stock Cohere Transcribe 2.0 2B model, and the latest results. **The 2B writes better English, and the Nano is the only one of the two that transcribes Hebrew.**

| Model | What it is |
|---|---|
| **Hex Nano (He+En)** | Cohere Transcribe 2.0 Nano with 1,500 added Hebrew tokens, fine-tuned on Hebrew and English. Retired: Hebrew Parakeet replaced it. |
| **Stock 2B** | `CohereLabs/cohere-transcribe-2.0`, unmodified. Its tokenizer has no Hebrew pieces. |

All results below come from the same build path the desktop app uses: an 8-bit (`Q8_0`) GGUF decoded by transcribe.cpp's `transcribe-cli` on Metal with automatic language detection (`--timestamps none`), on an Apple Silicon Mac. Intervals are 95% bootstrap intervals over speakers, or over clips where speakers are unknown.

## Dictation: the 2B needs fewer edits

We ran the public set of the [Voice Arena Dictation Bench](https://voicearena.com/dictation-bench) ([methodology](https://voicearena.com/__l5e/assets-v1/f4333905-ee6f-404b-b3e4-3178fccd0df6/VoiceArena_Dictation_Benchmark_Methodology.pdf)). It asks how much a user would have to fix before a dictated draft is ready to send.

| 151 public clips, US English | Hex Nano (He+En) | Stock 2B |
|---|---|---|
| **ZER**: drafts that need no edit (higher is better) | 49.7% [41.6, 57.5] | **61.6%** [53.8, 69.3] |
| **AMEND**: characters to fix (lower is better) | 2.29% [1.24, 4.16] | **1.23%** [0.94, 1.56] |
| Drafts that need no edit only with this model | 3 | 21 |
| Word error vs what was said | 7.83% [5.35, 11.30] | 8.18% [6.10, 10.41] |
| Word error vs what was meant | 13.27% [10.85, 16.41] | **9.13%** [7.80, 10.63] |
| Repetition loops, empty drafts, decode errors | 0 | 0 |

Both models hear the words about equally well (error vs what was said). The 2B is closer to the clean text the speaker meant: it more often drops false starts and resolves self-corrections. Both are scored as raw transcripts. Hex's transforms and the AI cleanup in the leaderboard's top tools are not applied.

**How to read these numbers against the leaderboard.** The leaderboard scores all 757 clips (607 of them private) with a five-judge majority. We score the 151 public clips with one judge, Claude Opus 5.5, so our ZER corresponds to the leaderboard's per-judge Claude Opus 5.5 column. The public set runs about 1.7 points easier than the full set. On that rough scale, the stock 2B sits near ChatGPT and Claude Dictation (about 64% overall), and the Nano sits between Superwhisper (60%) and Apple Dictation (35%).

### Method

1. **Data.** `VoiceArena/Dictation_Dataset` at revision `ab671bb28d33defac2955fda2a588e75599a368b` (CC BY-NC 4.0): 151 clips, 0.73 h, 71 speakers. Each clip has a verbatim *spoken* reference and an *intended* reference with corrections resolved and written-form formatting. Audio is resampled from 44.1 kHz to 16 kHz mono.
2. **Decoding.** One pass per model with the CLI flags above. No prompt, vocabulary or language hint.
3. **Judging.** We use [amend-va](https://github.com/VoiceArenaAI/AMEND) 0.2.1's exact v1 judge prompt and its character metric (NFKC, lowercase, sentence punctuation at word edges stripped, character Levenshtein through `jiwer`). The judge returns the draft with only the minimum edits a user would need. ZER is the share of drafts with zero edits, and AMEND is the pooled character edits divided by the corrected length.
   - Drafts are judged blind, keyed by a hash of (spoken, intended, draft), so the judge cannot tell which model wrote one.
   - Identical drafts are judged once.
   - A draft that already normalises to the intended text needs no edit and is not sent to the judge. This can raise ZER slightly compared with judging every draft.
   - 206 drafts were judged and none failed.
4. **Proxies.** Word error against both references uses a simple normaliser, as a check that needs no judge.

Reproduce with [`tools/asr-bench/dictation_bench.py`](../tools/asr-bench/dictation_bench.py): `prep`, `run` per model, `proxy`, then `shard`, judge, `score`. The `amend` CLI from amend-va runs the same judge through OpenRouter. Hypotheses, references and judge output stay in the local work directory.

## Hebrew and English: only the Nano reads Hebrew

| Set (word error, lower is better) | Clips | Hex Nano (He+En) | Stock 2B | 2B minus Nano [95% CI] |
|---|---|---|---|---|
| FLEURS Hebrew test | 300 | **28.02%** | 106.37% | +78.35 [+74.24, +82.89] |
| ivrit.ai crowd Hebrew | 500 | **13.66%** | 131.11% | +117.45 [+104.78, +132.39] |
| FLEURS English test | 300 | 6.03% | **3.57%** | −2.46 [−3.07, −1.90] |
| Fresh FLEURS English | 300 | 9.69% | **3.81%** | −5.88 [−13.83, −1.64] |

- **The 2B cannot transcribe Hebrew.** It returned empty output on 246 of 300 FLEURS Hebrew clips and 423 of 500 crowd clips, and looped on 15 and 50 more.
- **The Nano has no loops on FLEURS** and 2 flagged crowd clips.
- **English goes the other way:** the 2B is 2.5 to 5.9 points better. One Nano loop accounts for most of its fresh-FLEURS gap.

**English inside Hebrew speech.** On two panels of natural Hebrew recordings with embedded English words (512 and 382 rows), we measure how many of the English words come out in Latin script. The Nano keeps 39.9% and 41.7% of them, and the 2B keeps 19.3% and 21.2%. The 2B writes no Hebrew at all, so it cannot preserve the Hebrew around the English.

### Method

1. **Sets.**
   - FLEURS Hebrew and English: `google/fleurs` test split, 300 clips each.
   - Crowd Hebrew: 500 ivrit.ai crowd-transcribed recordings held out from training.
   - Fresh FLEURS English: 300 `en_us` test clips that no training run has used, selected at `google/fleurs` revision `d5f215a493cfee7cb1c6cf53fca907904cd02f61` with seed 20261211.
   - The code-switch panels are private natural speech. We publish counts only.
2. **Scoring.** Word error rate after Unicode normalisation, with Hebrew niqqud and punctuation removed and English lowercased. Intervals are paired clip bootstraps (10,000 resamples) of the 2B-minus-Nano difference.
3. **Failure flags.** Each clip is also checked for a repetition loop (a repeated n-gram run), a decode cap, repetition stops, empty output, and output in the wrong script.
4. **Reporting.** Only counts and rates leave the evaluation machine, never audio or transcripts.
