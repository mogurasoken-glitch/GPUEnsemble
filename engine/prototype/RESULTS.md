# Per-card expert streaming: prototype measurements (E5, 2026-11-18)

PC: E5, RTX 2080 Ti 11 GB (CUDA0) + RTX 2080 SUPER 8 GB (CUDA1), each on its own PCIe Gen2 x8 link behind its own CPU
(2x Xeon E5-2680 v1), 64 GB RAM, Windows 10, driver 560.94. Model: gpt-oss-120b MXFP4 (MoE), plus Qwen3.8-27B Q4_K_M (dense)
for comparison. llama.cpp b12375, own build with the patches in `patches/` (see [README.md](README.md)), measured with
llama-bench / llama-completion, `-fa 1 -t 32 -b 4096 -lm none --no-host 1 -nopo 0`, CUDA_DEVICE_ORDER=PCI_BUS_ID, cards held
at full clocks. Raw logs stay on the E5 (not in the repo).

## Summary

- Reading a long prompt with gpt-oss-120b's experts in RAM is ~80% PCIe upload in stock llama.cpp: serial, from pageable
  memory, over the first card's link only (116.7 tok/s at pp4096, ub 2048).
- The prototype makes **each card stream the experts of its own layers over its own link, from a pinned ring filled by
  memcpy threads, uploading the next layers while the other card computes**. Result: **298.8 tok/s at pp4096 (2.6x stock
  ub 2048; +68% over stock at the same ub 4096 and placement, 177.6)**, with **byte-identical** greedy output.
- About 400 lines of env-gated patches; everything is off without the env vars.
- Short prompts (< ~600 tokens) still pay one full expert upload per ubatch; `GGML_OP_OFFLOAD_MIN_BATCH=600` computes them on
  the CPU instead (pp256 21.6 -> 35.6).
- Generation is not touched by the mechanism, but the ring (1.6 GB per card) and the ub 4096 compute buffer push 4 more
  expert layers to RAM: tg128 11.2 -> 8.5 tok/s. Freeing the ring during generation would get most of it back.
- Next gains: the host copy (2.3-2.5 GB/s per card now vs 3.1 link; NUMA-aware threads / registered memory), freeing the
  ring during generation, Gen3 links. For dense models (Qwen) an own executor is not worth it; `--no-host 0` gives +25% free.

## 1. Host-to-card transfer speed (`h2d-test.cu`)

| | per card | both cards at once |
|---|---|---|
| host -> card, pinned (cudaMallocHost or cudaHostRegister) | **3.10-3.12 GB/s** | **6.25 GB/s** (3.12 + 3.13) |
| host -> card, pageable (malloc) | 2.03-2.11 GB/s | - |
| card -> host, pinned | 3.27 GB/s | - |
| chunk size 16 MiB .. 1 GiB | 2.8-3.1 (16 MiB on the Ti 2.76), flat from 64 MiB | 6.21-6.26 |

- Windows allows one cudaMallocHost of up to **15 GiB** (16 fails); cudaHostRegister of 1 GiB blocks up to **30 GiB in
  total** (about half of the 64 GB). gpt-oss-120b's 44-47 GiB of experts in RAM therefore need a pinned staging ring.
- Upload on a copy stream while the card computes: the copy keeps 3.11 GB/s and the kernel takes the same time, i.e.
  **upload and compute overlap fully**. The two links are independent (two CPUs): using both doubles the rate.

## 2. Where stock op offload time goes (b12375, instrumented with LLAMA_COPY_STATS)

For a GPU split whose weights are in host memory, the scheduler waits for the previous split, copies the weights (from
pageable memory), then computes; for MoE it uploads only the experts the chunk uses. Nothing overlaps, one stream, and all
offloaded ops run on the first GPU in -dev order, so only one link is used.

| Model, placement | pp4096 | per 2048-token chunk | upload per chunk | upload rate | upload share |
|---|---|---|---|---|---|
| gpt-oss-120b, ub 2048, experts of 0-4, 8-31 in RAM | 116.7 | 17.5 s | 28.9 GB (61% of the 47.5 GB of experts offered) | 2.02 GB/s | **14.3 s = 82%** |
| Qwen3.8-27B, -ngl 57, ub 2048, weights pageable (--no-host 1) | 490 | 4.18 s | 3.21 GB (all CPU layers) | ~2.0 (pageable) | ~1.6 s = 38% |
| same, CPU-layer weights pinned (--no-host 0) | **611** | 3.35 s | 3.21 GB | ~3.1 (pinned) | ~1.0 s = 31% |

## 3. Prototype, step by step (gpt-oss-120b, pp4096, tok/s, -r 1)

Placements (`-ngl 999 -sm layer -dev CUDA1/CUDA0 -ts 8/29`, SUPER = layers 0-7, Ti = 8-35; experts listed are in RAM):
p431 = experts of 0-4, 8-31 (29 layers; best ub 2048 placement of section 5), p532 = 0-5, 8-32 (31), p633 = 0-6, 8-33 (33).

| Step | Env | Placement, ub | pp4096 | Upload per card (host side) | Notes |
|---|---|---|---|---|---|
| stock op offload | - | p431, 2048 | 116.7 | 2.02 GB/s, SUPER only | used experts only (61% of bytes), all on the first GPU, no overlap |
| P1 own card | GGML_SCHED_OFFLOAD_OWN=1 | p431, 2048 | 124.8 | ~2.0, both cards (one at a time) | +7% |
| P2 own card + pinned staging, 8 threads | + LLAMA_PINNED_STAGING=128, LLAMA_STAGING_THREADS=8 | p431, 2048 | 141.5 | 2.31 | +21% |
| P3a alternate cards by layer, no prefetch | GGML_SCHED_OFFLOAD_ALT=1 | p532, 2048 | 116.9 | 2.05 | alternation alone does nothing: layers still run one after the other |
| P3 alternate + prefetch ring (3 x 538 MiB per card), 8 threads | + LLAMA_PREFETCH=3 | p532, 2048 | 161.0 | 2.02 / 2.14, **both at once** | 0 misses; whole tensors (100% of experts) |
| P4 = P3 with 16 memcpy threads | LLAMA_STAGING_THREADS=16 | p532, 2048 | 169.4 | 2.31 / 2.31 | compute waited 8.0 s (SUPER) / 3.5 s (Ti) in warm-up + run |
| **P5 = P4 at ub 4096** | same | p633, 4096 | **298.8** | 2.48 / 2.49 | compute waited 0.5 s per card: the upload is now hidden |
| stock at the P5 settings | - | p633, 4096 | 177.6 | 1.95, SUPER only (used experts, 68% of bytes) | baseline for P5 |

P5 peak VRAM Ti / SUPER: 10261 / 4841 MiB (ring 1.6 GB per card included).

Earlier single-step test (pinned staging only, own card not yet): 2 x 64 MiB staging with 1 memcpy thread was *slower*
(89.3, 1.56 GB/s: one thread cannot read the mmap'd pages fast enough); 2 x 128 MiB with 8 threads 124.9 (+7%, 2.40 GB/s).

## 4. The P5 configuration at other sizes (llama-bench, -r 1)

| | stock (other runs) | P5 (prefetch, ub 4096, p633) | P5 + GGML_OP_OFFLOAD_MIN_BATCH=600 | stock p633 ub 4096 + MIN_BATCH=600 |
|---|---|---|---|---|
| pp256 | 20.5 (auto plan ub 1024) | 21.6 | **35.6** | 35.4 |
| pp512 | 46-49 (512 plan, -nopo 1) | 42.9 | 36.2 | - |
| pp2048 | 111 (ub 2048) | 165.5 | - | - |
| pp4096 | 117 (ub 2048) | **298.8** | - | - |
| tg128 | 11.2-11.8 (p431 / 512 plan) | 8.54 | - | - |

- Short prompts: one ubatch uploads all experts once whatever its length (~10 s at 2 x 2.5 GB/s), so below ~600 tokens
  computing the experts on the CPU is better; with the threshold, long prompts keep the prefetch path.
- Generation (batch 1) is never offloaded, so tg does not use the patch; tg 8.54 is the cost of the placement (p633 vs p431).

## 5. Bigger -ub with part of the model on the CPU (stock b12375, -r 2)

| Case | best -ub for pp4096 | pp4096 vs baseline | tg128 vs baseline | extra VRAM per card for that ub (Ti / SUPER) |
|---|---|---|---|---|
| Qwen3.8-27B -ngl 57 (baseline ub 512, op offload on) | 2048 | 497 vs 250 (2.0x) | 7.08 vs 7.17 (same) | +1485 / +518 MiB compute buffer, fit at the same -ngl 57 |
| gpt-oss-120b (baseline plan -nopo 1 ub 512) | 2048 | 117 vs 46-49 (2.4x) | 11.22 vs 11.23 (same) | +1212 / +726 MiB compute buffer, paid by moving 1 expert layer per card to RAM (-1618 MiB each) |
| gpt-oss-120b, keeping the plan's placement | 1024 | 66 vs 46-49 (1.4x) | 11.61 vs 11.23 (same) | +404 / +584 MiB, fit without changes |

The compute buffer scales ~linearly with -ub (Qwen, Ti: 495 MiB per 512 tokens). Short prompts are a little slower with
op offload on (gpt-oss pp512 37-40 vs 46).

## 6. Output check

llama-completion, greedy (temp 0, seed 1), 200 tokens, 2890-token prompt, ub 1024 (3 ubatches: the ring is learned in the
first and used in the next two; both cards printed "prefetch order learned"), placement p633: stock vs P5 env
(`GGML_SCHED_OFFLOAD_ALT=1 LLAMA_PREFETCH=3 LLAMA_STAGING_THREADS=16`): **byte-identical** (13947 bytes; prompt eval
47.4 -> 61.1 tok/s, generation 6.08 -> 6.01 tok/s in that run). The pinned-staging-only patch was also byte-identical
(890-token prompt, 200 tokens).

## 7. What limits it now, and what is left

- Upload per card is ~2.3-2.5 GB/s, not the link's 3.1: the CPU copy out of the mmap'd model into the pinned ring (16
  threads, not NUMA-placed). A model loaded with --no-mmap into cudaHostRegister'ed memory (up to ~30 GiB) or NUMA-aware
  threads would take the rest; Gen3 x8 would double the link.
- The ring moves whole expert tensors (100%): the router ids of layer N+1 are only known after layer N, so "used experts
  only" cannot be prefetched across layers. At ub 4096 almost all experts are used anyway.
- Learning the order needs one ubatch: a prompt shorter than 2 ubatches (or a server that makes a new context) runs the
  stock path for its first ubatch.
- Not done: llama-server path, freeing the ring during generation, NUMA pinning, more than 3 slots.
- Bugs found and fixed: the ring kept uploading after the test while the model was freed (access violation at exit; fixed
  by draining at context destruction). A cold file cache costs ~8 min per model load (130 MB/s disk).

## Conclusion

On real hardware, per-card expert streaming over each card's own PCIe link, from a pinned ring and overlapped with the other
card's compute, takes gpt-oss-120b long-prompt reading from 117 tok/s (stock) to 299 tok/s (2.6x), +68% over stock at the
same ub and placement, with identical output. For an own executor this confirms the "prompt streamer" design of
`engine/PLAN.md`; the next gains are the host copy (toward 3.1 GB/s per card) and giving the ring's VRAM back during generation.
For dense models the plan itself (and `--no-host 0`) matters more than an executor.
