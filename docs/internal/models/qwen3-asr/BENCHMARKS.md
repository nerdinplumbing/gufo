# Qwen3-ASR benchmarks

2026-09-21, Linux gfx1151, BF16, Nix production binary `ce73ab914d06`
(SHA-256 prefix). Resident model; one warmup and three timed requests.
RTF = request time / input duration, lower is better.

Warm-file-cache CLI model setup: **0.37 s**. Cold HTTP readiness after dependency
removal: **TODO**. The decoder excludes the audio tower's weights, saving
**606 MiB** of device storage; the complete 49-token transcript still passes.

## Single request

15.05125-second English recording, 49 greedy output tokens matching the official
reference. Timings include audio decoding, features, encoder and text generation;
model loading is excluded.

| Metric | Result |
| --- | ---: |
| Median request | 985.67 ms |
| RTF | 0.0655 |
| Audio seconds per wall second | 15.27 |
| Audio encoder | 33.25 ms |
| Text prefill and generation | 944.25 ms |

Stage medians are measured separately; do not sum them into another headline.
Native convolutions remove MIOpen and improve the encoder by 8.2% in the matched
control. Complete-request latency remains about 0.99 s because text generation
dominates; no substantial whole-model gain is claimed.
See [quality](QUALITY.md) and the
[measurement record](artifacts/native-convolution.json).

## Concurrent HTTP and live transcription

2026-12-08, Linux gfx1151, ROCm 10.1, BF16 `release` builds of main `3f661654`
and PR #1812 after review, one toolchain. `gufo serve asr` at its defaults
(`--context 1024`, 256 tokens per piece) with the 10 s
`clear-english-voice.wav`, C identical requests per burst. One warmup, three
bursts per C, two alternating legs per binary; medians, both legs agreed within
1%. GTT is the device's `mem_info_gtt_used` over the warm server.

| C | main | PR | Speedup | Extra GTT peak / idle |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 589 ms | 590 ms | 1.00x | +0 / +0 MiB |
| 2 | 1,172 ms | 696 ms | 1.68x | +58 / +2 MiB |
| 4 | 2,331 ms | 896 ms | 2.60x | +174 / +2 MiB |
| 8 | 4,651 ms | 1,558 ms | 2.98x | +400 / +2 MiB |

Every transcript equals main's. Up to eight pieces decode together in batched
GEMV steps; each admitted piece is prefilled alone, because a shared prefill
changes the GEMM shapes and with them the rounding (see
[experiments](EXPERIMENTS.md)). Extra slots grow their FP32 KV cache with the
piece, up to 224 MiB each at `--context 1024`, and free it when the worker is
idle: eight concurrent 200 s uploads peak at +1,574 MiB and return to +0 MiB,
107.9 s on main and 40.7 s on the PR (2.65x).

One long recording batches its own pieces (`gufo transcribe`, defaults, one
warmup and three runs, two legs): 100 s in 2 pieces takes 6.78-6.97 s on main
and 4.11-4.32 s on the PR; 200 s in 4 pieces takes 13.5-14.1 s and 5.47-5.54 s.
The text equals main's.

`gufo transcribe --live` on the 10 s clip in 100 ms pieces (three runs): the
slowest piece adds 235-237 ms, `Finish` takes 153-154 ms, and the text equals
the offline transcript. Pieces of a long stream end where `SplitAudio` cuts a
file. The final pass verifies the last hypothesis as drafts with a transformer prefill
GEMM (and batched decode GEMV for `lm_head`), so a near tie can still resolve
differently than offline decoding (seen with a forced German translation of the
English test clip). NPU execution remains serialized.

## Profile and reproduction

The final warm request in the separate profile has 13,253 dispatches,
1,275.19 ms of GPU work and a 1,308.67 ms kernel span: **97.4% GPU-busy**.
It contains three native convolution launches; no im2col tensor or MIOpen
launch loop remains. Text and library projections dominate. Profiling overhead
is excluded from the timing table; the measured unprofiled request is 985.67 ms.

```sh
nix build
nix develop -c python3 src/models/qwen3_asr/tools/benchmark.py \
  --model "$MODEL" --audio speech.wav --warmup 1 --repeat 3
```

The benchmark uses the CLI's decoded sample count and supports float WAV.
Record fixture/model/binary identities. Profile separately with
`tools/prof/prof.py --stages qwen-asr`; raw traces stay outside Git.
Long-form corpus accuracy remains **TODO**.

## NPU

Measured on November 13, 2026 with `gufo transcribe --npu`
(`HIP_VISIBLE_DEVICES=-1`) against the GPU on the same build. The transcript
of `tests/functional/fixtures/audio/clear-english-voice.wav` (10 s) and of a
40 s clip made of four copies match the GPU exactly.

| Case | GPU | NPU | NPU / GPU |
| --- | ---: | ---: | ---: |
| 10 s clip, total | 586 ms | 1,270 ms | 46% |
| 40 s clip, total | 2,447 ms | 4,748 ms | 52% |

On the 10 s clip the audio encoder takes 77 ms (matrix products on
`BfpGemm`), the 145-token prefill 165 ms and decoding 36.4 ms per token on the
fused one-dispatch Qwen3 decoder (`src/families/qwen/npu/kernels/qwen3dec`), near the
NPU's DRAM ceiling for 1.83 GB of Q8_0 weights per token. See
[the NPU notes](../../npu.md).

## GPU text-decoder quantization

2026-12-10, Linux gfx1151, ROCm 10.1, `release` build (`cmake --preset release`).
All modes load the same BF16 safetensors checkpoint; quantized modes quantize
the 28 text-decoder layers and `lm_head` on-device into 16-byte-aligned
split-scale `Q8_0` or `Q4_1` (group size 32), copy `embed_tokens`, free the
BF16 `weight_regions`, and store the already BF16-rounded K/V cache entries
losslessly as `hip_bfloat16`. Prefill runs directly from quantized weights
through a fused RDNA 3.5 `v_wmma_f32_16x16x16_bf16` kernel (with paired
`gate+up+SwiGLU` for MLP), avoiding BF16 scratch dequantization and keeping
prefill, `--live` prefix verification, and decode on identical quantized weights.

### Single request and memory (`clear-english-voice.wav`, 10 s)

Warm CLI (`--warmup 1 --repeat 3`) and `gufo serve asr` single-request medians
(148 prompt tokens, 26–27 generated tokens) and warm idle `mem_info_gtt_used`
delta.

| `--quant` | CLI / HTTP `C=1` | Speedup | `--live` slowest / finish | Resident GTT | GTT saved | Fixture text |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| `bf16` (default) | 592.1 / 599.7 ms | 1.00x | 228.8 / 164.2 ms | +5,245 MiB | 0 MiB | exact (`Extract.`) |
| `q8_0` | 402.4 / 406.9 ms | 1.47x | 175.0 / 119.4 ms | +3,595 MiB | -1,650 MiB | exact (`Extract.`) |
| `q4_q8` | 277.8 / 284.1 ms | 2.13x | 182.4 / 102.0 ms | +3,007 MiB | -2,238 MiB | `Extracted.` |
| `q4_1` | 259.8 / 263.1 ms | 2.28x | 168.6 / 106.1 ms | +2,877 MiB | -2,368 MiB | `Extracted.` |

Fused WMMA prefill cuts `q4_1` text prefill matmul + SwiGLU GPU time on the
10 s clip from 74.5 ms (dequant + `hipBLASLt` + SwiGLU) down to 29.1 ms
(**2.56x** faster prefill, `rocprofv3`), lossless BF16 KV cache + 8-wave
vectorized V-sum cuts decode attention from 21.8 us to **11.9 us/call**
(18.5 ms -> 9.7 ms, **1.91x** faster) and halves KV memory, and `--live`
`Finish` drops from 164.2 ms to **102.0–106.1 ms**. On longer speech (18.8 s
telephony clip, 262 prompt tokens, 86–87 generated tokens), `q4_1` runs
**2.59x** faster than `bf16` (1,804.6 ms -> **697.9 ms**, `q8_0` 1,173.8 ms),
and a 3.5 s clip drops from 252.6 ms to **105.5 ms** (2.39x). Across the 8-clip
telephony set, `q8_0` matches `bf16` with 0 extra word errors (47/274) and
`q4_1` adds 2 word diffs across 274 reference words (49/274).

### Concurrent HTTP bursts (`clear-english-voice.wav`, 10 s)

`gufo serve asr` at defaults (`--context 1024`), one warmup and three timed
bursts per C (medians). Every concurrent slot `C=1..8` returned text identical
to `C=1` in all four modes, and `gufo transcribe --live` matched offline text in
all modes. Lossless BF16 KV caches cut extra concurrent KV GTT in half across
`C=2 / 4 / 8` (`+58 / +174 / +400 MiB` in `bf16` -> **`+30 / +90 / +204 MiB`**
in quantized modes, returning to `+0 MiB` when idle).

| C | `bf16` | `q8_0` | `q4_q8` | `q4_1` | Extra GTT (`bf16` -> quant) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 599.7 ms | 406.9 ms | 284.1 ms | 263.1 ms | +0 -> +0 MiB |
| 2 | 712.1 ms | 526.6 ms | 376.4 ms | 345.8 ms | +58 -> +30 MiB |
| 4 | 896.8 ms | 699.3 ms | 571.1 ms | 572.9 ms | +174 -> +90 MiB |
| 8 | 1,491.2 ms | 1,086.5 ms | 1,100.9 ms | 1,129.5 ms | +400 -> +204 MiB |

With fused WMMA prefill, lossless BF16 KV attention, and unpack-once 8-wave
batched decode GEMV/SwiGLU, quantized modes beat `bf16` across the entire
`C=1..8` concurrency sweep (**1.32x–1.37x** faster at `C=8`, **2.06x** at
`C=2`) while saving 1.61–2.31 GiB resident GTT and 49% of extra slot KV GTT.
