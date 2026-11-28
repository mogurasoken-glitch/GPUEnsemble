# CPU experts by weight type, and short prompts (E5, 2026-11-25)

The planner estimated 16.4 tokens/s for Qwen3.8-Flash-Next GSQ-RCO IQ3_XXS (ISTA-DASLab) on the E5
alone, and it generated at 8.5. This page is the measurement that found why, and what the planner now
does about it.

Rig: E5 (2x Xeon E5-2680 v1, AVX without AVX2, 64 GB DDR3), RTX 2080 Ti + RTX 2080 SUPER, llama.cpp
b12375 (CUDA; the CPU backend loaded was `ggml-cpu-sandybridge.dll`), llama-bench, memory-mapped
model file, both cards held at full clocks (cardhold) as `up` does, `CUDA_DEVICE_ORDER=PCI_BUS_ID`.
The other PC was not used.

## Generation

Placement: the planner's llama-server plan before this change (37 layers' experts on the CPU, 4096-token
chunks), written as llama-bench arguments, `-r 2`.

| run | tokens/s |
|---|---|
| that placement, warm | 8.98 ± 0.38 |
| the placement of the night before (33/16 split) | 8.75 ± 0.01 |
| every expert on the CPU | 6.28 ± 0.53 |
| `-t 16` instead of 32 | 7.13 ± 0.18 |
| gpt-oss-120b, its own plan, mapped | 7.73 ± 0.14 (estimate 7.9) |

gpt-oss-120b (MXFP4 experts) still meets its estimate; Qwen3.8-Flash-Next generates at about half of it.

### Why: the CPU's rate per byte depends on the type

`test-backend-ops perf -o MUL_MAT -b CPU`, 4096 x 14336, one token (an older 2025-05 build; it has no
MXFP4 or Q2_0 rows):

| type | bits per weight | time | bytes/s |
|---|---|---|---|
| IQ4_NL | 4.5 | 526 µs | 63 GB/s |
| IQ3_XXS | 3.06 | 891 µs | 25 GB/s (0.40 of IQ4_NL) |
| IQ2_S | 2.5 | 1020 µs | 18 GB/s (0.29) |

On a CPU without AVX2 the low-bit i-quants are bound by their codebook lookups, not by the memory: per
byte they run at a third of the rate of the 4-bit types. With 8 tokens they gain little (IQ3_XXS 153
against 132 GFLOPS).

The IQ3_XXS pack keeps its experts in seven types (GiB): IQ3_S 8.73, IQ4_NL 7.91, Q2_0 6.59, IQ2_S 5.01,
IQ2_XS 4.52, IQ2_XXS 3.63, IQ3_XXS 3.59. 80% of the bytes are in the slow types.

### What the planner does

- The profile records the expert bytes of each type (`ModelProfile.expert_types`, from the GGUF header;
  profile version 6).
- The host lists the CPU's rate per byte for slow types as a share of `expert_bandwidth`
  (`expert_type_rates`; `devices.SLOW_EXPERT_TYPES`, also used without a rig file): 0.33 for IQ1_S, IQ1_M,
  IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S and Q2_0. Other types, MXFP4 among them, keep 1.
- The time of a model's experts on the CPU is the sum over its types, so the IQ3_XXS pack runs at 0.38
  of the MXFP4 rate.

0.33 is the share that makes the estimate meet the 8.98 measured; it lies between the two types
measured alone (0.40 and 0.29). Q2_0 was not measured alone; it is in the list because the fit needs it
there (with Q2_0 at 1 the estimate would be 11% high).

## Short prompts

llama.cpp computes the experts kept in RAM on the CPU for a prompt batch shorter than
`GGML_OP_OFFLOAD_MIN_BATCH` tokens, and copies them to the first GPU for a longer one. The planner set
600, fitted to gpt-oss-120b.

| run (tokens/s) | pp16 | pp64 | pp256 | pp1024 |
|---|---|---|---|---|
| edge 600, warm | 7.54 ± 1.19 | 15.47 ± 1.13 | 19.93 ± 0.38 | |
| edge 600, cold (pages read from the disk) | 4.99 / 2.30 | 10.75 / 9.16 | 18.50 / 17.72 | 64.01 |
| edge 1 (always copied) | 3.84 ± 0.58 | 12.23 ± 2.63 | 33.61 ± 1.44 | 104.98 ± 1.90 |
| no op offload (always on the CPU) | 10.90 ± 2.92 | 16.03 ± 0.96 | 20.06 ± 0.19 | 24.12 ± 0.11 |

- For this model the copy starts to pay between 64 and 256 tokens, not at 600: its experts are slow on
  the CPU, so the CPU's time for a batch overtakes the copy's sooner. The edge now follows the CPU's
  rate for the model's experts: 600 x 0.38 = 228 for the IQ3_XXS pack (`plan.offload_min_batch`);
  gpt-oss-120b keeps 600.
- The 2-8 tokens/s seen the night before were mostly pages of the mapped file read back from the disk:
  a cold run read 10-24 GiB, and pp16 fell to 2-5. After one warm-up the same runs gave 7.5.
- llama-bench's pp4096 ran out of VRAM on the 2080 Ti (4.2 GiB of compute buffer): llama-bench asks for
  the logits of every token (4096 x 248k vocabulary entries), llama-server only for the last one, so
  this does not happen under `up`.

## Check with the new planner (same day)

The planner with these changes, without a rig file (2 cards, 51 GiB of RAM for weights, 32 threads),
gave two plans. llama-bench with them, warm, `-r 2`:

| plan | estimate | tg128 | pp16 | pp64 | pp256 | pp1024 |
|---|---|---|---|---|---|---|
| chunks of 512 (Ti 0-39, SUPER 40-47, 35 layers' experts on the CPU, no op offload) | 8.8 | 6.72 ± 1.47 | 7.69 | 15.98 | 20.15 | out of VRAM* |
| chunks of 4096 (Ti 0-32, SUPER 33-47, 38 layers on the CPU, edge 228) | 7.9 | 8.48 ± 0.56 | 8.37 | 16.19 | 30.83 | 69.41 |
| chunks of 4096, edge 128 | | | | 15.15 | 32.70 | |

\* llama-bench's logits for every token of the 1024-token batch; the plan for llama-server does not set them aside.

- The estimate for chunks of 4096 is now 7% under the measurement (it was twice the measurement).
- Chunks of 4096 also generated faster, though the estimate put 512 ahead by 11%, and they read
  1024-token prompts 2.9 times as fast. The planner had kept 512 (its limit was a 10% loss of
  generation by the estimate); the limit for MoE models is now 13%, so this model gets 4096.
  Qwen3-30B-A3B, which would lose 39% by the estimate, still keeps 512.
- An edge of 128 instead of 228 changed nothing that the noise does not cover, so 228 stays.
