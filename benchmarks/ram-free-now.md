# Plans held to the RAM free right now (4090 PC, 2026-11-25/26)

Qwen3.8-Flash-Next GSQ-RCO IQ2_XS (63.35 GiB, of which 26.8 GiB of lookup tables stay in the mapped
file) on the 4090 PC alone: i9-9980XE, 31.7 GB of RAM, RTX 4090 24 GB, llama.cpp b12375 CUDA 12.4,
llama-bench with the planner's llama-server placement (25 layers' experts on the CPU, chunks of 4096,
mapped file). No speed was measured: every run was stopped by the monitor before it.

The planner, without a rig file, counted 24 GiB of RAM for weights (`ram_for_weights`: all but 8 GiB)
and planned 19.9 GiB on the card and 17.7 GiB in RAM. With a browser, chat apps and WSL open, 18.5-20.1
GiB was free.

| run | free before | what happened |
|---|---|---|
| 11-25, 2 runs | 15.8 GB | free RAM under 2 GB while reading the file |
| 11-26 a | 19.7 GiB | free RAM 1.5 GB within 4 s of the start |
| 11-26 b | 20.9 GB | card loaded (21.5 GiB), then free RAM fell 4 GB every 2 s to 1.4 GB |
| 11-26 c, `--repack 0` | 21.0 GB | free RAM 0.4 GB while reading the file |
| 11-26 d, `--repack 0`, stop at 0.5 GB | 20.9 GB | card loaded, then the CPU's weights paged in from the file (hard faults ~1.37 GB/s), llama-bench's working set 2.8 -> 21.4 GB, free RAM 52 MB |
| 11-26 e, `--repack 0 --no-host 1` | 21.6 GB | the same: working set 20.3 GB, commit 20.6 GB, free RAM 1.4 GB |

- Neither `--repack 0` nor `--no-host 1` changed the amount: the pages of the mapped file that the CPU's
  weights live in stay in llama-bench's working set, and Windows does not count them as available.
- llama-bench's working set came to about 1.2 GiB more than the 17.7 GiB the plan put in RAM.
- Each time, free RAM was back to its level before within 4 s of the stop, and no window stopped
  answering.

## What the planner does now

Without a rig file and without `--ram-gib`, the commands that plan for this PC (`plan`, `args`, `run`,
`recommend`, `up`, `team`) take the lower of the usual share and the RAM free right now less 3 GiB
(`devices.FREE_RAM_MARGIN`), and say so when that is lower. On the 4090 PC above that is 17.1 GiB, and
the model no longer "fits". The Windows app's list (`state`) still uses the usual share, so a model that
is running does not make the others look too large.
