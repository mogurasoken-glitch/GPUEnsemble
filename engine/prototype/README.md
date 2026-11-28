# Prototype: per-card expert streaming (patches against llama.cpp b12375)

Test patches used on the E5 PC to check the "prompt streamer" design of `engine/PLAN.md` inside llama.cpp before writing
an own executor. Measurements: [RESULTS.md](RESULTS.md).

**Licence.** The files in `patches/` are derived from [llama.cpp](https://github.com/ggml-org/llama.cpp)
(Copyright (c) 2023-2026 The ggml authors, MIT licence) and modify its source; applying them gives a modified llama.cpp
that stays under llama.cpp's MIT licence, whose notice (the `LICENSE` file of the llama.cpp tree) must be kept with it.

Everything is **off by default**: without the env vars below, the patched build behaves like stock b12375.
This is test code: some objects are never freed, error handling is minimal. Not for shipping.

| File | What |
|---|---|
| `patches/01-llama-context-staging-prefetch.patch` | `src/llama-context.cpp`, `src/llama-context.h`: (a) `LLAMA_FORCE_PIPELINE` (pipeline parallelism on/off); (b) `LLAMA_COPY_STATS` upload statistics; (c) `LLAMA_PINNED_STAGING` pinned staging for expert uploads; (d) `LLAMA_PREFETCH` prefetch ring + drain at context destruction |
| `patches/02-sched-offload-own-alt.patch` | `ggml/src/ggml-backend.cpp`: op offload to the card that owns the layer (`GGML_SCHED_OFFLOAD_OWN`) or alternating cards by layer (`GGML_SCHED_OFFLOAD_ALT`) |
| `h2d-test.cu` | standalone CUDA test: pinned-memory limits, host-to-card speed, upload/compute overlap, both cards at once |

Steps (a)-(d) share `llama-context.cpp`, so they are one patch; each section is marked `cpp-exec` in the source.

## Build (Windows, CMake + Ninja, CUDA 12.4, without AVX2)

The E5's Xeon E5-2680 v1 has AVX but no AVX2/FMA, so the CPU backend is built without them.
Needs VS 2022 Build Tools (x64 environment, e.g. `vcvars64.bat`), CUDA 12.4, CMake >= 3.21 and Ninja on PATH.

```
git clone https://github.com/ggml-org/llama.cpp
cd llama.cpp
git checkout b12375
git apply <path>\engine\prototype\patches\01-llama-context-staging-prefetch.patch <path>\engine\prototype\patches\02-sched-offload-own-alt.patch
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=75 ^
      -DGGML_NATIVE=OFF -DGGML_AVX=ON -DGGML_AVX2=OFF -DGGML_FMA=OFF -DGGML_F16C=ON -DLLAMA_CURL=OFF
cmake --build build --target llama-bench llama-completion llama-server -j 30
```
Copy `cudart64_12.dll`, `cublas64_12.dll`, `cublasLt64_12.dll` from CUDA 12.4's `bin` next to `build\bin` if CUDA is not on PATH.
(`CMAKE_CUDA_ARCHITECTURES=75` = Turing, the RTX 2080 Ti / 2080 SUPER.)

The CUDA test: `nvcc -O2 -o h2d-test.exe h2d-test.cu` (same environment), then run `h2d-test.exe`.

## Env vars

| Var | Effect |
|---|---|
| `GGML_SCHED_OFFLOAD_OWN=1` | an op whose weights are in host RAM is offloaded to the GPU that holds the other weights of the same layer (`blk.N.`), not to the first GPU |
| `GGML_SCHED_OFFLOAD_ALT=1` | offloaded ops of layer N go to GPU N mod (number of GPUs): the cards alternate layer by layer |
| `LLAMA_PINNED_STAGING=MiB` | expert uploads (the used experts) go through 2 pinned staging buffers of this size per card |
| `LLAMA_STAGING_THREADS=N` | memcpy threads for the staging buffers (default 1 for LLAMA_PINNED_STAGING, 8 for the prefetch ring) |
| `LLAMA_PREFETCH=K` | prefetch ring: K device slots per card (each = one expert tensor, 538 MiB for gpt-oss-120b). The order in which each card needs host expert tensors is learned in the first ubatch; from then on a worker thread per card uploads the next K whole tensors (pinned staging, memcpy threads) on a second stream of the card, and the scheduler's copy is filled by a device-to-device copy |
| `LLAMA_PREFETCH_SLOT_MIB` | slot size override |
| `LLAMA_FORCE_PIPELINE=0/1` | force pipeline parallelism off/on |
| `LLAMA_COPY_STATS=1` | print upload statistics (copy_stats, prefetch_stats, prefetch_final) |
| `LLAMA_PF_DEBUG=1` | print every prefetch job and hit |
| `GGML_OP_OFFLOAD_MIN_BATCH=N` | (stock llama.cpp) batches below N tokens are not offloaded (computed on the CPU) |

## How to run (best configuration found)

gpt-oss-120b MXFP4, RTX 2080 Ti + 2080 SUPER, PCIe Gen2 x8 each:

```
set CUDA_DEVICE_ORDER=PCI_BUS_ID
set GGML_SCHED_OFFLOAD_ALT=1
set LLAMA_PREFETCH=3
set LLAMA_STAGING_THREADS=16
llama-bench -m gpt-oss-120b-MXFP4.gguf -ngl 999 -sm layer -dev CUDA1/CUDA0 -ts 8/29 ^
  -ot "blk\.(0|1|2|3|4|5|6|8|9|10|11|12|13|14|15|16|17|18|19|20|21|22|23|24|25|26|27|28|29|30|31|32|33)\.ffn_.*_exps\.=CPU" ^
  -fa 1 -t 32 -b 4096 -ub 4096 -lm none --no-host 1 -nopo 0 -p 4096 -n 128
```
The prompt must be at least 2 ubatches long (or follow a warm-up) before the ring is used: the first ubatch learns the order.
Add `GGML_OP_OFFLOAD_MIN_BATCH=600` so short prompts compute the experts on the CPU instead.

## パッチ 03: 生成の速さを取り戻す（2026-11-18）

計測: [RESULTS-2.md](RESULTS-2.md)。01 と 02 を当てたツリーに重ねて当てる:

```
git apply <path>\engine\prototype\patches\01-llama-context-staging-prefetch.patch <path>\engine\prototype\patches\02-sched-offload-own-alt.patch <path>\engine\prototype\patches\03-decode-cache-shrink.patch
```

| File | What |
|---|---|
| `patches/03-decode-cache-shrink.patch` | `src/llama-context.cpp`、`ggml/src/ggml-backend.cpp`、`ggml/src/ggml-alloc.c`: 先読みリングの枠を生成用のキャッシュに使う（`LLAMA_PF_DECODE_LAYERS`）、生成の間だけの追加の枠、計算用バッファの縮小（`GGML_GALLOC_SHRINK`） |

これも既定はすべてオフ（環境変数を設定しなければ 01+02 と同じ動き）。

| Var | Effect |
|---|---|
| `LLAMA_PF_DECODE_LAYERS=a;b` | 指定した RAM の層のエキスパートを小さいバッチでもカードに回し、生成の間はカードの先読みの枠に丸ごと置く（`LLAMA_PREFETCH=3` でカードごとに 1 層。`GGML_SCHED_OFFLOAD_ALT` では層 N はカード N mod 2）。区切りは `;` でも `,` でもよい |
| `LLAMA_PF_DECODE_MARGIN_MIB` | 追加の生成用の枠を確保するときに残す VRAM の空き（既定 300） |
| `LLAMA_PF_DECODE_EXTRA_MAXB` | このトークン数より大きいバッチの前に追加の枠を解放する（既定 8） |
| `GGML_GALLOC_SHRINK=1` | グラフが計算用バッファの半分も使わないときに小さく確保し直す。**既定オフ、使わない**: この PC（WDDM）では pp4096 が 141〜184 に落ちた |

おすすめの設定は上の「How to run」に次を足し、`-ot` を p523（エキスパートの 0-5, 8-33 層を RAM）にしたもの:

```
set LLAMA_PF_DECODE_LAYERS=4;5
set GGML_OP_OFFLOAD_MIN_BATCH=600
-ot "blk\.(0|1|2|3|4|5|8|9|10|11|12|13|14|15|16|17|18|19|20|21|22|23|24|25|26|27|28|29|30|31|32|33)\.ffn_.*_exps\.=CPU"
```
→ pp4096 約 303〜314、tg128 9.70（以前は 8.54、llama.cpp そのままは 11.2）、pp256 37.2。出力は llama.cpp そのままとバイト単位で一致。

## パッチ 04: 生成用キャッシュの先読みと、llama-server での確認（2026-11-18）

計測: [RESULTS-server.md](RESULTS-server.md)。01〜03 を当てたツリーに `patches/04-decode-cache-preload.patch` を重ねて当てる。既定はオフ。

| Var | Effect |
|---|---|
| `LLAMA_PF_DECODE_PRELOAD=1` | （`LLAMA_PF_DECODE_LAYERS` と一緒に）プロンプトの最後と思われる塊（出力があるか、n_batch より短いバッチの最後の塊）で、リングの空いた枠に生成用キャッシュのテンソルを先に入れる。続く小さいバッチがその送りを待たなくなる。見込みが外れたとき（n_batch より長いプロンプトの最初の塊）は、次の塊で先読みを捨てる |

llama-server でのおすすめ（配置 p522 = エキスパートの 0-5, 8-32 層を RAM、`-b 4096 -ub 4096 --cache-ram 0`、上の環境変数すべて）:
4096 トークンのプロンプトで最初の文字まで 13.3 秒、8000 トークンで 26〜27 秒、約 190 トークンの追加の質問で 5.2〜5.3 秒、生成 10.0〜10.1 tok/s
（GPUEnsemble の今の計画は 86 秒、166 秒、4.4 秒、11.0 tok/s）。リングは 2 塊以上のプロンプトで順番を覚えるので、起動後に 4800 トークンほどの
プロンプトを 1 回流しておく（33〜39 秒）と、最初の要求から速い。先読みの部分（01、02、04）は出力を変えない。生成用キャッシュ（03）と
しきい値 600 は計算する場所を変えるので、層の配置を変えたときと同じ程度に出力が途中から変わる。

## Results in one line

gpt-oss-120b, pp4096: stock op offload 116.7 tok/s (ub 2048) / 177.6 (ub 4096, same placement) -> **298.8** with
alternate cards + prefetch ring + 16 memcpy threads at ub 4096; greedy output byte-identical to stock. Details: [RESULTS.md](RESULTS.md).
