// gpue-compare: the engine's reference forward pass against llama.cpp on the same model and tokens.
//
//   gpue-compare model.gguf [--tokens N] [--seed S] [--threads T] [--tol X] [--flash]
//
// Feeds N pseudo-random token ids to both, as one sequence on the CPU, and compares the logits of
// every token. Exit code 0 when the largest difference is within the tolerance and every token's
// most likely next token agrees.
#include "gpue.h"
#ifdef GGML_USE_RPC
#include "ggml-rpc.h"
#endif

#include "llama.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <chrono>
#include <ctime>
#include <thread>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

// A placement asked for on the command line, in the terms of both sides.
struct split {
    std::vector<ggml_backend_dev_t> devices;       // --devices, in order
    std::vector<int>                layers;        // --layers: how many layers each device takes, from layer 0;
                                                   // the output counts as one more layer after the last
    std::vector<bool>               host_experts;  // --host-experts: per layer
    bool                            op_offload = false;
    bool                            ring = false;
    bool                            in_ram = false;  // --ram: llama.cpp reads the file into RAM too (-lm none --no-host)
};

// With GPUE_SCHED_TIMING set: counts where the time of the scheduler's splits goes while tokens are
// generated, in a ggml built with tools/sched-timing.patch (it reads GGML_SCHED_TIMING at every graph
// and prints when a scheduler is freed). Without the patch nothing happens.
static void sched_timing(bool on) {
    if (getenv("GPUE_SCHED_TIMING") == nullptr) {
        return;
    }
#ifdef _WIN32
    _putenv_s("GGML_SCHED_TIMING", on ? "1" : "0");
#else
    setenv("GGML_SCHED_TIMING", on ? "1" : "0", 1);
#endif
}

static std::vector<std::string> pieces(const std::string & text, char sep) {
    std::vector<std::string> out;
    size_t from = 0;
    while (from <= text.size()) {
        const size_t to = std::min(text.find(sep, from), text.size());
        if (to > from) {
            out.push_back(text.substr(from, to - from));
        }
        from = to + 1;
    }
    return out;
}

static std::vector<float> llama_logits(const std::string & path, const std::vector<int32_t> & tokens, int n_threads, bool flash,
        const split & sp, int chunk, bool last_only, int profile_tokens = 0, int gen_tokens = 0) {
    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    std::vector<ggml_backend_dev_t> devs = sp.devices;
    std::vector<float> shares(llama_max_devices(), 0.0f);
    std::string pattern;
    std::vector<llama_model_tensor_buft_override> overrides;
    if (!devs.empty()) {
        devs.push_back(nullptr);
        mp.devices = devs.data();
        mp.n_gpu_layers = 0;
        for (size_t i = 0; i < sp.layers.size() && i < shares.size(); i++) {
            shares[i] = (float) sp.layers[i];
            mp.n_gpu_layers += sp.layers[i];
        }
        mp.tensor_split = shares.data();
        for (size_t il = 0; il < sp.host_experts.size(); il++) {
            if (sp.host_experts[il]) {
                pattern += (pattern.empty() ? "" : "|") + std::to_string(il);
            }
        }
        if (!pattern.empty()) {
            pattern = "blk\\.(" + pattern + ")\\.ffn_(up|down|gate)_exps";
            overrides.push_back({ pattern.c_str(), ggml_backend_cpu_buffer_type() });
            overrides.push_back({ nullptr, nullptr });
            mp.tensor_buft_overrides = overrides.data();
        }
    }
    if (sp.in_ram) {
        // as GPUEnsemble starts llama-server for a model larger than the RAM set aside for it
        mp.load_mode = LLAMA_LOAD_MODE_NONE;
        mp.no_host   = true;
    }
    llama_model * model = llama_model_load_from_file(path.c_str(), mp);
    if (model == nullptr) {
        throw std::runtime_error("llama.cpp cannot load " + path);
    }
    const int n = (int) tokens.size();
    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = n + 8 + profile_tokens + gen_tokens;
    if (profile_tokens > 0) {
        cp.cb_eval = gpue::op_profile_node;
        // as llama-server runs it: keys and values in 16-bit
        if (flash) {
            cp.type_k = GGML_TYPE_F16;
            cp.type_v = GGML_TYPE_F16;
        }
    }
    cp.n_batch = chunk > 0 ? std::min(chunk, n) : n;
    cp.n_ubatch = cp.n_batch;
    cp.n_threads = n_threads;
    cp.n_threads_batch = n_threads;
    // llama.cpp keeps keys and values as 16-bit floats by default; the reference keeps 32-bit.
    // (When tokens are generated for their speed, it keeps its 16-bit, as llama-server runs.)
    if (!((profile_tokens > 0 || gen_tokens > 0) && flash)) {
        cp.type_k = GGML_TYPE_F32;
        cp.type_v = GGML_TYPE_F32;
    }
    cp.op_offload = sp.op_offload || sp.ring;  // with the ring the engine computes host experts on the device too
    cp.flash_attn_type = flash ? LLAMA_FLASH_ATTN_TYPE_ENABLED : LLAMA_FLASH_ATTN_TYPE_DISABLED;
    llama_context * ctx = llama_init_from_model(model, cp);
    if (ctx == nullptr) {
        llama_model_free(model);
        throw std::runtime_error("llama.cpp cannot create a context");
    }
    // read in the same chunks as the engine's session: on a GPU, ggml multiplies quantized weights
    // differently for different batch sizes, so only equal chunks give equal numbers
    const int step = chunk > 0 ? std::min(chunk, n) : n;
    const int n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model));
    std::vector<float> out((size_t) (last_only ? 1 : n) * n_vocab);
    llama_batch batch = llama_batch_init(step, 0, 1);
    const auto t0 = std::chrono::steady_clock::now();
    for (int from = 0; from < n; from += step) {
        const int count = std::min(step, n - from);
        for (int i = 0; i < count; i++) {
            batch.token[i] = tokens[from + i];
            batch.pos[i] = from + i;
            batch.n_seq_id[i] = 1;
            batch.seq_id[i][0] = 0;
            batch.logits[i] = !last_only || from + i == n - 1;
        }
        batch.n_tokens = count;
        if (llama_decode(ctx, batch) != 0) {
            throw std::runtime_error("llama_decode failed");
        }
        if (last_only) {
            if (from + count == n) {
                memcpy(out.data(), llama_get_logits_ith(ctx, count - 1), sizeof(float) * n_vocab);
            }
            continue;
        }
        for (int i = 0; i < count; i++) {
            memcpy(out.data() + (size_t) (from + i) * n_vocab, llama_get_logits_ith(ctx, i), sizeof(float) * n_vocab);
        }
    }
    const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    printf("llama.cpp: chunks of %d, %d tokens in %.2f s (%.1f tokens/s)\n", step, n, sec, n / sec);
    if (gen_tokens > 0) {
        // the tokens llama.cpp itself would make after the prompt, one at a time: its speed in this
        // program, with this build of ggml (to tell the engine's graph apart from everything around it)
        std::vector<float> last(out.end() - n_vocab, out.end());
        std::vector<int32_t> made;
        sched_timing(true);
        const auto g0 = std::chrono::steady_clock::now();
        for (int i = 0; i < gen_tokens; i++) {
            const int32_t tok = (int32_t) (std::max_element(last.begin(), last.end()) - last.begin());
            made.push_back(tok);
            batch.token[0] = tok;
            batch.pos[0] = n + i;
            batch.n_seq_id[0] = 1;
            batch.seq_id[0][0] = 0;
            batch.logits[0] = true;
            batch.n_tokens = 1;
            if (llama_decode(ctx, batch) != 0) {
                throw std::runtime_error("llama_decode failed");
            }
            memcpy(last.data(), llama_get_logits_ith(ctx, 0), sizeof(float) * n_vocab);
        }
        const double gs = std::chrono::duration<double>(std::chrono::steady_clock::now() - g0).count();
        sched_timing(false);
        printf("llama.cpp generation: %d tokens in %.2f s (%.2f tokens/s); first tokens", gen_tokens, gs, gen_tokens / gs);
        for (size_t i = 0; i < made.size() && i < 8; i++) {
            printf(" %d", made[i]);
        }
        printf("\n");
    } else if (profile_tokens > 0) {
        // token by token after the prompt, first as usual, then with every operation timed
        for (int pass = 0; pass < 2; pass++) {
            gpue::op_profile(pass == 1);
            const auto g0 = std::chrono::steady_clock::now();
            for (int i = 0; i < profile_tokens / 2; i++) {
                batch.token[0] = tokens[(size_t) i % tokens.size()];
                batch.pos[0] = n + pass * (profile_tokens / 2) + i;
                batch.n_seq_id[0] = 1;
                batch.seq_id[0][0] = 0;
                batch.logits[0] = true;
                batch.n_tokens = 1;
                if (llama_decode(ctx, batch) != 0) {
                    throw std::runtime_error("llama_decode failed");
                }
            }
            const double gs = std::chrono::duration<double>(std::chrono::steady_clock::now() - g0).count();
            printf("llama.cpp generation%s: %d tokens in %.2f s (%.2f tokens/s)\n", pass ? " (timed operations)" : "",
                    profile_tokens / 2, gs, profile_tokens / 2 / gs);
        }
        gpue::op_profile(false);
        gpue::op_profile_print("llama.cpp generation");
    }
    llama_batch_free(batch);
    llama_free(ctx);
    llama_model_free(model);
    return out;
}

int main(int argc, char ** argv) {
    setvbuf(stdout, nullptr, _IONBF, 0);  // every line shows up at once, also in a log file (Windows has no line buffering)
    std::string path;
    int n_tokens = 48, seed = 1, n_threads = 4, chunk = 0, ring = 0, min_batch = 600;
    double tol = 1e-3;
    int block_first = 0;  // --block-first K: with --alternate, the first K devices keep their runs of layers
    bool flash = false, use_pipeline = false, last_only = false, in_ram = false, alternate = false, engine_only = false;
    int repeat = 1, followup = 0, generate = 0, rest_ms = 0, gen_device = -1, again = 0;
    bool profile = false;
    std::string devices_arg, layers_arg, host_experts_arg, gen_sweep;
    split sp;
    for (int i = 1; i < argc; i++) {
        const std::string a = argv[i];
        const auto next = [&]() -> const char * {
            if (i + 1 >= argc) {
                fprintf(stderr, "%s needs a value\n", a.c_str());
                exit(2);
            }
            return argv[++i];
        };
        if (a == "--tokens") n_tokens = atoi(next());
        else if (a == "--seed") seed = atoi(next());
        else if (a == "--threads") n_threads = atoi(next());
        else if (a == "--tol") tol = atof(next());
        else if (a == "--flash") flash = true;
        else if (a == "--chunk") chunk = atoi(next());
        else if (a == "--devices") devices_arg = next();
        else if (a == "--layers") layers_arg = next();
        else if (a == "--host-experts") host_experts_arg = next();
        else if (a == "--op-offload") sp.op_offload = true;
        else if (a == "--pipeline") use_pipeline = true;
        else if (a == "--last-only") last_only = true;
        else if (a == "--ring") ring = atoi(next());
        else if (a == "--ram") in_ram = true;
        else if (a == "--alternate") alternate = true;
        else if (a == "--block-first") block_first = atoi(next());
        else if (a == "--engine-only") engine_only = true;
        else if (a == "--repeat") repeat = atoi(next());
        else if (a == "--followup") followup = atoi(next());
        else if (a == "--generate") generate = atoi(next());
        else if (a == "--rest-ms") rest_ms = atoi(next());
        else if (a == "--gen-device") gen_device = atoi(next());
        else if (a == "--gen-sweep") gen_sweep = next();
        else if (a == "--again") again = atoi(next());
        else if (a == "--profile") profile = true;
        else if (a == "--min-batch") min_batch = atoi(next());
        else if (path.empty()) path = a;
        else {
            fprintf(stderr, "unknown argument %s\n", a.c_str());
            return 2;
        }
    }
    if (path.empty() || n_tokens <= 0) {
        fprintf(stderr, "usage: gpue-compare model.gguf [--tokens N] [--seed S] [--threads T] [--tol X] [--flash] [--chunk N]\n"
                        "       [--devices CUDA0,CUDA1 --layers 9,28 (the last layers, as -ngl) [--host-experts 0-5,9-31] [--op-offload]]\n"
                        "       [--pipeline]  (with --chunk: one thread per stage, chunks overlap across stages)\n"
                        "       [--last-only] (compare the last token's logits only: for long prompts)\n"
                        "       [--ring N [--min-batch M]] (with --pipeline: stream the experts kept in RAM through N slots per\n"
                        "                     device for chunks of at least M tokens; llama.cpp then runs with op offload)\n"
                        "       [--engine-only] (llama.cpp does not run: the engine's time and its most likely token only)\n"
                        "       [--repeat N] (with --pipeline: read the same prompt N times, from the start each time)\n"
                        "       [--alternate] (the engine places the layers on the devices in turn)\n"
                        "       [--gen-device D] (with --pipeline: generated tokens compute their attention on device D alone)\n"
                        "       [--gen-sweep D,D,...] (the generated tokens again for each D in turn, -1: as placed; Da: with\n"
                        "                     the GPUE_AWAKE threads at work (otherwise they rest); Dr: with other values in\n"
                        "                     the rows of the caches past the prompt; prints times of day)\n"
                        "       [--again K] (after generation: K more prompt tokens at once, then 8 generated ones)\n"
                        "       [--ram] (the engine reads the weights left on the host into RAM instead of mapping the file)\n");
        return 2;
    }

    try {
        gpue::model m;
        gpue::load_model(path, m);
        const int n_vocab = m.hp.n_vocab;

        // a small generator of our own, so both sides and every platform see the same ids
        std::vector<int32_t> tokens(n_tokens);
        uint64_t s = 0x9E3779B97F4A7C15ull * (uint64_t) (seed + 1);
        for (int i = 0; i < n_tokens; i++) {
            s ^= s << 13; s ^= s >> 7; s ^= s << 17;
            tokens[i] = (int32_t) (s % (uint64_t) n_vocab);
        }

        // --devices: both sides put the same layers on the same devices (llama.cpp's -dev, -ts, -ot)
        llama_backend_init();
        std::vector<ggml_backend_t> backends;
        gpue::placement pl;
        if (!devices_arg.empty()) {
            pl.layer_device.assign(m.hp.n_layer + 1, -1);
            pl.experts_on_host.assign(m.hp.n_layer, false);
            for (const std::string & name : pieces(devices_arg, ',')) {
                ggml_backend_dev_t dev = ggml_backend_dev_by_name(name.c_str());
#ifdef GGML_USE_RPC
                // (an experiment) rpc:HOST:PORT is the first device of a llama.cpp rpc-server on another PC
                if (dev == nullptr && name.rfind("rpc:", 0) == 0) {
                    ggml_backend_reg_t reg = ggml_backend_rpc_add_server(name.c_str() + 4);
                    dev = reg != nullptr && ggml_backend_reg_dev_count(reg) > 0 ? ggml_backend_reg_dev_get(reg, 0) : nullptr;
                }
#endif
                if (dev == nullptr) {
                    fprintf(stderr, "no device named %s; there are:", name.c_str());
                    for (size_t d = 0; d < ggml_backend_dev_count(); d++) {
                        fprintf(stderr, " %s", ggml_backend_dev_name(ggml_backend_dev_get(d)));
                    }
                    fprintf(stderr, "\n");
                    return 2;
                }
                sp.devices.push_back(dev);
                backends.push_back(ggml_backend_dev_init(dev, nullptr));
            }
            // As llama.cpp's -ngl and -ts: the counts cover the last layers of the model (the output is
            // one more layer after the last); layers before them stay on the host.
            int total = 0;
            for (const std::string & count : pieces(layers_arg, ',')) {
                sp.layers.push_back(atoi(count.c_str()));
                total += sp.layers.back();
            }
            if (total > m.hp.n_layer + 1) {
                fprintf(stderr, "--layers: the model has %d layers and the output\n", m.hp.n_layer);
                return 2;
            }
            int at = m.hp.n_layer + 1 - total;
            for (size_t d = 0; d < sp.layers.size(); d++) {
                for (int k = 0; k < sp.layers[d]; k++) {
                    pl.layer_device[at++] = (int) d;
                }
            }
            if (alternate) {
                // the engine only: the placed layers take the devices in turn (llama.cpp keeps its runs), so
                // one device computes a layer while the next takes in the experts of the layer after
                // (--block-first K: the first K devices keep their runs, for a card on another PC, which
                // holds its experts and should be entered once per chunk; the others take turns after them)
                const int n_block = std::max(0, std::min(block_first, (int) sp.devices.size() - 1));
                int from = m.hp.n_layer + 1 - total;
                for (int d = 0; d < n_block; d++) {
                    from += sp.layers[d];
                }
                int turn = 0;
                for (int il = from; il < m.hp.n_layer; il++) {
                    pl.layer_device[il] = n_block + turn++ % ((int) sp.devices.size() - n_block);
                }
                pl.layer_device[m.hp.n_layer] = pl.layer_device[m.hp.n_layer - 1];
            }
            if (sp.layers.size() != sp.devices.size()) {
                fprintf(stderr, "--layers needs one count for each device\n");
                return 2;
            }
            for (const std::string & range : pieces(host_experts_arg, ',')) {
                const size_t dash = range.find('-');
                const int lo = atoi(range.c_str());
                const int hi = dash == std::string::npos ? lo : atoi(range.c_str() + dash + 1);
                for (int il = lo; il <= hi && il < m.hp.n_layer; il++) {
                    pl.experts_on_host[il] = true;
                }
            }
            sp.host_experts = pl.experts_on_host;
            if (alternate) {
                // llama.cpp cannot place the layers in turn, and with its runs of layers the experts the
                // engine keeps on the devices would land on one card: it keeps all experts in RAM instead
                // (it computes them on the devices all the same, so the numbers do not change)
                sp.host_experts.assign(m.hp.n_layer, true);
            }
            if (chunk <= 0) {
                chunk = n_tokens;  // a placed model runs through a session
            }
        }

        sp.ring = ring > 0;
        sp.in_ram = in_ram;
        // llama.cpp goes first and frees its copy, so the devices hold the weights once at a time
        llama_log_set([](ggml_log_level level, const char * text, void *) {
            // GPUE_LOG_ALL=1 with GGML_SCHED_DEBUG=1 or 2 shows how each side's graph is cut between the devices
            static const bool all = getenv("GPUE_LOG_ALL") != nullptr;
            if (all || level >= GGML_LOG_LEVEL_ERROR) {
                fputs(text, stderr);
            }
        }, nullptr);
        std::vector<float> theirs;
        if (!engine_only) {
            theirs = llama_logits(path, tokens, n_threads, flash, sp, devices_arg.empty() && !use_pipeline ? 0 : chunk, last_only,
                    profile ? generate : 0, profile ? 0 : generate);
        }

        if (!devices_arg.empty()) {
            gpue::place_model(m, backends, pl);
        }
        const auto into_ram = [&]() {
            if (in_ram) {
                const auto t0 = std::chrono::steady_clock::now();
                gpue::load_into_ram(m);
                printf("read into RAM in %.1f s\n", std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
            }
        };
        if (!use_pipeline) {
            into_ram();
        }

        // Without --chunk: the reference path (one graph, nothing cached). With --chunk N: a session that
        // reads N tokens at a time and keeps the keys and values (N = 1 is how generation runs).
        std::vector<float> ours;
        // the keys and values in 16-bit when flash attention reads them so anyway (GPUE_KV_F32: 32-bit, to compare)
        const bool kv_f16 = flash && getenv("GPUE_KV_F32") == nullptr;
        if (use_pipeline) {
            if (chunk <= 0) {
                chunk = n_tokens;
            }
            // the pipeline first: it takes its page-locked memory while RAM is still free (with 6 GiB left
            // after the weights, getting that memory took minutes on the development PC)
            const auto t_made = std::chrono::steady_clock::now();
            gpue::pipeline pipe(m, n_tokens + followup + generate + (again > 0 ? again + 8 : 0), n_threads, backends, sp.op_offload,
                    ring, min_batch, kv_f16);
            printf("pipeline made in %.1f s\n", std::chrono::duration<double>(std::chrono::steady_clock::now() - t_made).count());
            into_ram();
            pipe.set_flash(flash);
            const auto generate_on = [&](int device) {
                const auto tg = std::chrono::steady_clock::now();
                const bool ok = pipe.generate_on(device);
                if (device < 0) {
                    printf("generation where the layers were placed\n");
                    return;
                }
                printf("generation on device %d: %s (%.2f s)\n", device, ok ? "set up" : "not possible, placement unchanged",
                       std::chrono::duration<double>(std::chrono::steady_clock::now() - tg).count());
            };
            if (gen_device >= 0) {
                generate_on(gen_device);
            }
            if (!gen_sweep.empty()) {
                pipe.keep_awake(false);  // with a sweep the keep-awake threads work only in the runs marked a or k
            }
            for (int pass = 0; pass < std::max(1, repeat); pass++) {
            if (pass > 0) {
                pipe.rewind(0);
            }
            const auto t0 = std::chrono::steady_clock::now();
            ours = pipe.decode(tokens, chunk, !last_only);
            const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            printf("pipeline: %d stages, chunks of %d, %d tokens in %.2f s (%.1f tokens/s)\n",
                   pipe.n_stages(), chunk, n_tokens, sec, n_tokens / sec);
            if (ring > 0) {
                printf("expert ring: %d slots per device, %lld layer loads\n", ring, (long long) pipe.ring_loads());
                const gpue::run_times & t = gpue::run_time_totals();
                printf("stage time: graph %.1f s, memory %.1f s, inputs %.1f s, positions %.1f s, masks %.1f s, compute %.1f s, outputs %.1f s; waiting for experts %.1f s, for the device %.1f s\n",
                       t.build_ns / 1e9, t.alloc_ns / 1e9, t.input_ns / 1e9, t.pos_ns / 1e9, t.mask_ns / 1e9, t.compute_ns / 1e9, t.output_ns / 1e9, t.slot_ns / 1e9, t.device_ns / 1e9);
                const gpue::pipeline::ring_times & rt = pipe.ring_time();
                const double gb = rt.bytes.load() / 1e9, up = rt.upload_ns.load() / 1e9, st = rt.stage_ns.load() / 1e9;
                if (gb > 0) {
                    printf("expert ring: %.1f GB sent (%.0f%% through page-locked memory), staging %.1f s, upload %.1f s (%.2f GB/s)\n",
                           gb, 100.0 * rt.staged_bytes.load() / rt.bytes.load(), st, up, up > 0 ? gb / up : 0.0);
                }
            }
            }  // (with --repeat the times printed add up over the passes)
            // What a chat does after the long prompt: a short further question, then the answer token by
            // token (both only timed: llama.cpp is not asked for them here).
            std::vector<float> last(ours.end() - m.hp.n_vocab, ours.end());
            // where the time of a phase went: the totals now, less the totals when the phase began
            struct totals { int64_t v[9]; };
            const auto now_totals = []() {
                const gpue::run_times & t = gpue::run_time_totals();
                return totals{{ t.build_ns.load(), t.alloc_ns.load(), t.input_ns.load(), t.pos_ns.load(), t.mask_ns.load(),
                                t.compute_ns.load(), t.output_ns.load(), t.slot_ns.load(), t.device_ns.load() }};
            };
            const auto print_since = [&](const char * phase, const totals & a) {
                const totals b = now_totals();
                double d[9];
                for (int i = 0; i < 9; i++) d[i] = (b.v[i] - a.v[i]) / 1e9;
                printf("%s stage time: graph %.2f s, memory %.2f s, inputs %.2f s, positions %.2f s, masks %.2f s, compute %.2f s, outputs %.2f s; waiting for experts %.2f s, for the device %.2f s\n",
                       phase, d[0], d[1], d[2], d[3], d[4], d[5], d[6], d[7], d[8]);
            };
            if (followup > 0) {
                const std::vector<int32_t> more(tokens.begin(), tokens.begin() + std::min(followup, n_tokens));
                const totals before = now_totals();
                const auto t0 = std::chrono::steady_clock::now();
                last = pipe.decode(more, 0, false);
                const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
                printf("follow-up: %d more tokens in %.2f s\n", (int) more.size(), sec);
                print_since("follow-up", before);
            }
            const int prompt_end = pipe.n_past();
            const std::vector<float> prompt_last = last;
            if (generate > 0) {
                if (rest_ms > 0) {
                    // an experiment: the cards sit idle between the prompt and the generated tokens
                    std::this_thread::sleep_for(std::chrono::milliseconds(rest_ms));
                    printf("rested %d ms before generation\n", rest_ms);
                }
                std::vector<int32_t> made;
                const totals before = now_totals();
                sched_timing(true);
                const auto t0 = std::chrono::steady_clock::now();
                for (int i = 0; i < generate; i++) {
                    if (profile && i == generate / 2) {
                        // the second half with every operation timed (slower: one node at a time)
                        const double half = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
                        printf("generation, first half as usual: %d tokens in %.2f s (%.2f tokens/s)\n", i, half, i / half);
                        gpue::op_profile(true);
                    }
                    const int32_t next_token = (int32_t) (std::max_element(last.end() - m.hp.n_vocab, last.end()) - (last.end() - m.hp.n_vocab));
                    made.push_back(next_token);
                    last = pipe.decode({ next_token }, 0, false);
                }
                if (profile) {
                    gpue::op_profile(false);
                    gpue::op_profile_print("engine generation");
                }
                const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
                sched_timing(false);
                printf("generation: %d tokens in %.2f s (%.2f tokens/s); first tokens", generate, sec, generate / sec);
                for (size_t i = 0; i < made.size() && i < 12; i++) {
                    printf(" %d", made[i]);
                }
                printf("\n");
                print_since("generation", before);
                {
                    // (counted from the start of the process: only generation and short follow-ups run this way)
                    const gpue::run_times & t = gpue::run_time_totals();
                    const char * names[4] = { "device 0, experts on it", "device 0, experts in RAM", "device 1, experts on it", "device 1, experts in RAM" };
                    for (int k = 0; k < 4; k++) {
                        const long long count = (long long) t.small_n[k].load();
                        if (count > 0) {
                            printf("small stages on %s: %lld runs, %.2f s, %.2f ms each\n", names[k], count,
                                   t.small_ns[k].load() / 1e9, t.small_ns[k].load() / 1e6 / count);
                        }
                    }
                }
            }
            std::vector<int32_t> first_made;  // what the first run of the sweep generated
            if (generate > 0 && !gen_sweep.empty()) {
                // The same tokens again, from the end of the prompt, with the attention gathered on one
                // device after the other (-1: as the model was placed). The first run chooses the tokens;
                // the later ones are given the same tokens, so their logits can be compared with the
                // first run's at every position (a sample of the vocabulary and the largest logit).
                // Each run prints its speed by quarters and the time of day it began and ended, to lay
                // beside a log of the cards' clocks.
                const auto time_of_day = []() {
                    const std::time_t now = std::chrono::system_clock::to_time_t(std::chrono::system_clock::now());
                    char text[16];
                    std::strftime(text, sizeof(text), "%H:%M:%S", std::localtime(&now));
                    return std::string(text);
                };
                const int n_sample = 256;
                const auto sample_of = [&](const std::vector<float> & logits, float * out) {
                    const float * row = logits.data() + logits.size() - m.hp.n_vocab;
                    for (int k = 0; k < n_sample; k++) {
                        out[k] = row[(int) (((int64_t) k * 787 + 13) % m.hp.n_vocab)];
                    }
                    out[n_sample] = *std::max_element(row, row + m.hp.n_vocab);
                };
                std::vector<float> first_sample;  // per position: n_sample logits and the largest
                std::map<int, std::vector<float>> by_device;  // the same of the latest run on each device
                for (const std::string & entry : pieces(gen_sweep, ',')) {
                    // "1a": on device 1 with the keep-awake threads (GPUE_AWAKE) at work (with generation on
                    // one device the engine lets them work at the start of the run only); otherwise they
                    // rest. "1r": other tokens are read first and
                    // taken back, so the rows of the caches past the prompt hold other values than the
                    // run will write (the result must not depend on them)
                    const int device = atoi(entry.c_str());
                    const bool awake = !entry.empty() && entry.back() == 'a';
                    const bool other = !entry.empty() && entry.back() == 'r';
                    const bool first = first_made.empty();
                    pipe.rewind(prompt_end);
                    pipe.keep_awake(awake);
                    generate_on(device);
                    if (other && !first) {
                        std::vector<int32_t> others(first_made.size());
                        for (size_t i = 0; i < others.size(); i++) {
                            others[i] = (int32_t) (((int64_t) first_made[i] * 31 + 7 + (int64_t) i) % m.hp.n_vocab);
                        }
                        pipe.decode(others, 0, false);
                        pipe.rewind(prompt_end);
                    }
                    last = prompt_last;
                    std::vector<float> here(n_sample + 1);
                    if (first) {
                        first_sample.resize((size_t) generate * (n_sample + 1));
                    }
                    std::vector<float> all_here((size_t) generate * (n_sample + 1));
                    const std::vector<float> * earlier = by_device.count(device) ? &by_device[device] : nullptr;
                    double quarter[4] = {};
                    double worst = 0, worst_earlier = 0;
                    int other_top = 0, first_other = -1;
                    const std::string began = time_of_day();
                    const auto t0 = std::chrono::steady_clock::now();
                    auto tq = t0;
                    for (int i = 0; i < generate; i++) {
                        const int32_t top = (int32_t) (std::max_element(last.end() - m.hp.n_vocab, last.end()) - (last.end() - m.hp.n_vocab));
                        sample_of(last, here.data());
                        std::copy(here.begin(), here.end(), all_here.begin() + (size_t) i * (n_sample + 1));
                        if (first) {
                            first_made.push_back(top);
                            sample_of(last, first_sample.data() + (size_t) i * (n_sample + 1));
                        } else {
                            const float * there = first_sample.data() + (size_t) i * (n_sample + 1);
                            for (int k = 0; k <= n_sample; k++) {
                                worst = std::max(worst, (double) std::fabs(here[k] - there[k]));
                            }
                            if (top != first_made[i]) {
                                other_top++;
                                if (first_other < 0) first_other = i;
                            }
                        }
                        if (earlier != nullptr) {
                            const float * there = earlier->data() + (size_t) i * (n_sample + 1);
                            for (int k = 0; k <= n_sample; k++) {
                                worst_earlier = std::max(worst_earlier, (double) std::fabs(here[k] - there[k]));
                            }
                        }
                        last = pipe.decode({ first_made[i] }, 0, false);
                        const int q = std::min(3, i * 4 / generate);
                        const auto now = std::chrono::steady_clock::now();
                        quarter[q] += std::chrono::duration<double>(now - tq).count();
                        tq = now;
                    }
                    const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
                    printf("sweep: generation on device %d (now %d)%s: %d tokens in %.2f s (%.2f tokens/s); by quarters", device,
                           pipe.generation_device(),
                           awake ? ", keep-awake on" : other ? ", other values in the rows past the prompt" : "",
                           generate, sec, generate / sec);
                    for (int q = 0; q < 4; q++) {
                        int count = 0;
                        for (int i = 0; i < generate; i++) count += std::min(3, i * 4 / generate) == q;
                        printf(" %.2f", quarter[q] > 0 ? count / quarter[q] : 0.0);
                    }
                    printf(" tokens/s; %s to %s; ", began.c_str(), time_of_day().c_str());
                    if (first) {
                        printf("first tokens");
                        for (size_t i = 0; i < first_made.size() && i < 12; i++) {
                            printf(" %d", first_made[i]);
                        }
                        printf("\n");
                    } else if (other_top == 0) {
                        printf("given the first run's tokens: largest difference of the logits %.3g, the same most likely token everywhere\n", worst);
                    } else {
                        printf("given the first run's tokens: largest difference of the logits %.3g, most likely token differs at %d of %d positions (first at %d)\n",
                               worst, other_top, generate, first_other);
                    }
                    if (earlier != nullptr) {
                        printf("sweep: against the earlier run on device %d: largest difference of the logits %.3g\n", device, worst_earlier);
                    }
                    by_device[device] = std::move(all_here);
                }
                pipe.keep_awake(false);
            }
            if (again > 0) {
                // a long chunk after generation, then a few more tokens: with generation on one device the
                // keys and values go back to where the layers are and over again
                const std::vector<int32_t> more(tokens.begin(), tokens.begin() + std::min(again, n_tokens));
                const auto again_phase = [&]() {
                    const auto a0 = std::chrono::steady_clock::now();
                    last = pipe.decode(more, 0, false);
                    const double asec = std::chrono::duration<double>(std::chrono::steady_clock::now() - a0).count();
                    const auto g0 = std::chrono::steady_clock::now();
                    printf("again (generation on device %d): %d more tokens in %.2f s; then", pipe.generation_device(), (int) more.size(), asec);
                    double sum = 0;
                    for (int i = 0; i < 8; i++) {
                        const int32_t next_token = (int32_t) (std::max_element(last.end() - m.hp.n_vocab, last.end()) - (last.end() - m.hp.n_vocab));
                        printf(" %d", next_token);
                        last = pipe.decode({ next_token }, 0, false);
                        for (float x : last) sum += x;
                    }
                    printf(" (8 tokens in %.2f s; sum of their logits %.6g)\n", std::chrono::duration<double>(std::chrono::steady_clock::now() - g0).count(), sum);
                };
                again_phase();
                if (pipe.generation_device() >= 0 && !first_made.empty()) {
                    // the same once more with every layer where it was placed, to compare: the generated
                    // tokens of the sweep are read again first (the sweep says whether its runs agreed)
                    pipe.rewind(prompt_end);
                    generate_on(-1);
                    for (int32_t t : first_made) {
                        pipe.decode({ t }, 0, false);
                    }
                    again_phase();
                }
            }
        } else if (last_only) {
            if (chunk <= 0) {
                chunk = n_tokens;
            }
            gpue::session one(m, n_tokens + generate, n_threads, backends, sp.op_offload, kv_f16);
            one.set_flash(flash);
            const auto t0 = std::chrono::steady_clock::now();
            for (int i = 0; i < n_tokens; i += chunk) {
                ours = one.decode(std::vector<int32_t>(tokens.begin() + i, tokens.begin() + std::min(n_tokens, i + chunk)), false);
            }
            const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            printf("session: chunks of %d, %d tokens in %.2f s (%.1f tokens/s)\n", chunk, n_tokens, sec, n_tokens / sec);
            if (generate > 0) {
                // the same tokens as the pipeline would make, through one graph and one scheduler over all
                // devices (as llama.cpp runs): tells the staging apart from the graph itself
                std::vector<int32_t> made;
                std::vector<float> last = ours;
                const gpue::run_times & t = gpue::run_time_totals();
                const int64_t before[7] = { t.build_ns, t.alloc_ns, t.input_ns, t.pos_ns, t.mask_ns, t.compute_ns, t.output_ns };
                sched_timing(true);
                const auto tg = std::chrono::steady_clock::now();
                for (int i = 0; i < generate; i++) {
                    const int32_t tok = (int32_t) (std::max_element(last.end() - n_vocab, last.end()) - (last.end() - n_vocab));
                    made.push_back(tok);
                    last = one.decode({tok}, false);
                }
                const double gsec = std::chrono::duration<double>(std::chrono::steady_clock::now() - tg).count();
                sched_timing(false);
                printf("session generation time: graph %.2f s, memory %.2f s, inputs %.2f s, positions %.2f s, masks %.2f s, compute %.2f s, outputs %.2f s\n",
                       (t.build_ns - before[0]) / 1e9, (t.alloc_ns - before[1]) / 1e9, (t.input_ns - before[2]) / 1e9, (t.pos_ns - before[3]) / 1e9,
                       (t.mask_ns - before[4]) / 1e9, (t.compute_ns - before[5]) / 1e9, (t.output_ns - before[6]) / 1e9);
                printf("session generation: %d tokens in %.2f s (%.2f tokens/s); first tokens", generate, gsec, generate / gsec);
                for (size_t i = 0; i < made.size() && i < 8; i++) {
                    printf(" %d", made[i]);
                }
                printf("\n");
            }
        } else if (chunk <= 0) {
            ours = gpue::forward_reference(m, tokens, n_threads);
        } else {
            // one session at a time: each keeps its own compute buffers on the devices
            double d = 0.0;
            const int half = n_tokens / 2;
            {
                gpue::session all(m, n_tokens, n_threads, backends, sp.op_offload, kv_f16);
                all.set_flash(flash);
                const auto t0 = std::chrono::steady_clock::now();
                for (int i = 0; i < n_tokens; i += chunk) {
                    const std::vector<int32_t> part(tokens.begin() + i, tokens.begin() + std::min(n_tokens, i + chunk));
                    const std::vector<float> got = all.decode(part, true);
                    ours.insert(ours.end(), got.begin(), got.end());
                }
                const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
                printf("session: chunks of %d, %d tokens in %.2f s (%.1f tokens/s)\n", chunk, n_tokens, sec, n_tokens / sec);
                // going back to the middle and reading the rest again must give the same numbers
                // (a model with recurrent layers: to the start, then to a remembered position)
                for (int round = 0; round < (m.hp.recurrent() ? 2 : 1); round++) {
                    const int back = all.can_rewind(half);
                    all.rewind(back);
                    if (back != half) {
                        all.decode(std::vector<int32_t>(tokens.begin() + back, tokens.begin() + half), false);
                        all.remember();
                    }
                    const std::vector<float> again = all.decode(std::vector<int32_t>(tokens.begin() + half, tokens.end()), true);
                    for (size_t j = 0; j < again.size(); j++) {
                        d = std::max(d, (double) fabsf(again[j] - ours[(size_t) half * n_vocab + j]));
                    }
                }
            }
            {
                // and so must asking for the last token's logits alone
                gpue::session last(m, n_tokens, n_threads, backends, sp.op_offload, kv_f16);
                last.set_flash(flash);
                std::vector<float> tail;
                for (int i = 0; i < n_tokens; i += chunk) {
                    tail = last.decode(std::vector<int32_t>(tokens.begin() + i, tokens.begin() + std::min(n_tokens, i + chunk)), false);
                }
                for (int j = 0; j < n_vocab; j++) {
                    d = std::max(d, (double) fabsf(tail[j] - ours[ours.size() - n_vocab + j]));
                }
            }
            printf("chunks of %d: last-token-only and rewind differ from the full run by at most %.3g\n", chunk, d);
            // On a GPU these two read with other batch sizes than the full run (one token in the last layer,
            // the second half at once), which changes the numbers there (see above): reported, not judged.
            if (d > tol && backends.empty()) {
                printf("MISMATCH (tolerance %.3g)\n", tol);
                return 1;
            }
        }

        llama_backend_free();

        if (engine_only) {
            const float * last = ours.data() + ours.size() - n_vocab;
            const int top = (int) (std::max_element(last, last + n_vocab) - last);
            double sum = 0.0;
            for (int j = 0; j < n_vocab; j++) {
                sum += last[j];
            }
            printf("engine only: most likely next token %d (logit %.6g), sum of the last logits %.6g\n", top, last[top], sum);
            return 0;
        }
        if (ours.size() != theirs.size()) {
            fprintf(stderr, "sizes differ: %zu and %zu\n", ours.size(), theirs.size());
            return 1;
        }
        double max_diff = 0.0, max_abs = 0.0;
        int argmax_differs = 0;
        const int n_rows = last_only ? 1 : n_tokens;
        for (int i = 0; i < n_rows; i++) {
            const float * a = ours.data() + (size_t) i * n_vocab;
            const float * b = theirs.data() + (size_t) i * n_vocab;
            for (int j = 0; j < n_vocab; j++) {
                if (!std::isfinite(a[j]) || !std::isfinite(b[j])) {
                    fprintf(stderr, "a logit is not finite (token %d, entry %d)\n", i, j);
                    return 1;
                }
                max_diff = std::max(max_diff, (double) fabsf(a[j] - b[j]));
                max_abs  = std::max(max_abs,  (double) fabsf(b[j]));
            }
            argmax_differs += (std::max_element(a, a + n_vocab) - a) != (std::max_element(b, b + n_vocab) - b);
        }
        {
            // the last token on each side: what a difference in the placement of the two sides does to it
            const float * a = ours.data() + ours.size() - n_vocab;
            const float * b = theirs.data() + theirs.size() - n_vocab;
            const int ta = (int) (std::max_element(a, a + n_vocab) - a);
            const int tb = (int) (std::max_element(b, b + n_vocab) - b);
            double sa = 0.0, sb = 0.0, dl = 0.0;
            int jl = 0;
            for (int j = 0; j < n_vocab; j++) {
                sa += a[j];
                sb += b[j];
                if (fabsf(a[j] - b[j]) > dl) {
                    dl = fabsf(a[j] - b[j]);
                    jl = j;
                }
            }
            printf("last token: engine top %d (logit %.6g, sum %.6g); llama.cpp top %d (logit %.6g, sum %.6g); "
                   "largest difference %.4g at %d (engine %.6g, llama.cpp %.6g)\n",
                   ta, a[ta], sa, tb, b[tb], sb, dl, jl, a[jl], b[jl]);
        }
        printf("%d tokens, %d layers, %d logits each: largest difference %.3g (largest logit %.3g), "
               "most likely next token differs at %d of %d positions\n",
               n_tokens, m.hp.n_layer, n_vocab, max_diff, max_abs, argmax_differs, n_rows);
        const bool ok = max_diff <= tol && argmax_differs == 0;
        printf(ok ? "MATCH (tolerance %.3g)\n" : "MISMATCH (tolerance %.3g)\n", tol);
        return ok ? 0 : 1;
    } catch (const std::exception & e) {
        fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
}
