// gpue-compare: the engine's reference forward pass against llama.cpp on the same model and tokens.
//
//   gpue-compare model.gguf [--tokens N] [--seed S] [--threads T] [--tol X] [--flash]
//
// Feeds N pseudo-random token ids to both, as one sequence on the CPU, and compares the logits of
// every token. Exit code 0 when the largest difference is within the tolerance and every token's
// most likely next token agrees.
#include "gpue.h"
#include "vocab_pre.h"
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
#include <fstream>
#include <functional>
#include <map>
#include <memory>
#include <sstream>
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

// --llama-env NAME=VALUE (a measurement): the variable is set while llama.cpp runs and gone again when the
// engine runs. For a switch a backend reads at every graph (not once), so one process compares llama.cpp
// with the switch against the engine without it.
static std::vector<std::pair<std::string, std::string>> llama_env;

struct llama_env_scope {
    static void put(const std::string & name, const char * value) {
#ifdef _WIN32
        _putenv_s(name.c_str(), value ? value : "");  // (an empty value removes it)
#else
        if (value) {
            setenv(name.c_str(), value, 1);
        } else {
            unsetenv(name.c_str());
        }
#endif
    }
    llama_env_scope() {
        for (const auto & e : llama_env) put(e.first, e.second.c_str());
    }
    ~llama_env_scope() {
        for (const auto & e : llama_env) put(e.first, nullptr);
    }
};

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

static gpue::trace_map & llama_trace() {
    static gpue::trace_map kept;
    return kept;
}

// GPUE_TRACE: per layer, how far what the engine handed on is from what llama.cpp handed on (the first
// chunk of the prompt, the first graph that computed the layer on each side).
static void print_trace(int n_layer) {
    const gpue::trace_map & ours = gpue::engine_trace(), & theirs = llama_trace();
    printf("trace: %zu tensors kept from the engine, %zu from llama.cpp\n", ours.size(), theirs.size());
    for (int il = 0; il < n_layer; il++) {
        for (const char * what : {"ple_out", "hc_norm", "hc_inject", "hc_gate", "hc_mixed", "linear_attn_out", "attn_output", "hc_combine",
                                  "ffn_out", "l_last", "l_out"}) {
            const std::string name = std::string(what) + "-" + std::to_string(il);
            const auto a = ours.find(name), b = theirs.find(name);
            if (a == ours.end() && b == theirs.end()) {
                continue;
            }
            if (a == ours.end() || b == theirs.end()) {
                printf("trace %-16s only on the %s side\n", name.c_str(), a == ours.end() ? "llama.cpp" : "engine's");
                continue;
            }
            if (a->second.size() != b->second.size()) {
                printf("trace %-16s sizes differ: %zu and %zu\n", name.c_str(), a->second.size(), b->second.size());
                continue;
            }
            double worst = 0.0, largest = 0.0, sum = 0.0;
            size_t at = 0;
            for (size_t i = 0; i < a->second.size(); i++) {
                const double d = fabs((double) a->second[i] - b->second[i]);
                if (d > worst) {
                    worst = d;
                    at = i;
                }
                sum += d;
                largest = std::max(largest, fabs((double) b->second[i]));
            }
            printf("trace %-16s largest difference %.3g at %zu of %zu (mean %.3g; largest value %.3g)\n", name.c_str(), worst, at,
                   a->second.size(), sum / a->second.size(), largest);
        }
    }
}

static std::vector<float> llama_logits(const std::string & path, const std::vector<int32_t> & tokens, int n_threads, bool flash,
        const split & sp, int chunk, bool last_only, int profile_tokens = 0, int gen_tokens = 0) {
    const llama_env_scope env_scope;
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
    const std::vector<llama_model_kv_override> pre = vocab_pre_overrides(path);
    if (!pre.empty()) mp.kv_overrides = pre.data();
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
    if (gpue::trace_on()) {
        cp.cb_eval = gpue::trace_node;
        cp.cb_eval_user_data = &llama_trace();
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

// --mtp, llama.cpp's side: the model reads the tokens (in chunks of `chunk`, 0: at once), and its draft
// block (a context of its own, as llama-server makes for --spec-type draft-mtp) reads every position p with
// token p and what the model left for token p - 1. Returns the draft block's logits for every position;
// `hidden` gets what the model left for each token (n_act numbers).
static std::vector<float> llama_draft(const std::string & path, const std::vector<int32_t> & tokens, int n_threads, bool flash,
        const split & sp, int chunk, std::vector<float> & hidden, std::vector<float> * chained = nullptr) {
    const llama_env_scope env_scope;
    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    mp.load_mtp = true;
    std::vector<ggml_backend_dev_t> devs = sp.devices;
    std::vector<float> shares(llama_max_devices(), 0.0f);
    if (!devs.empty()) {
        devs.push_back(nullptr);
        mp.devices = devs.data();
        for (size_t i = 0; i < sp.layers.size() && i < shares.size(); i++) {
            shares[i] = (float) sp.layers[i];
            mp.n_gpu_layers += sp.layers[i];
        }
        mp.tensor_split = shares.data();
    }
    const std::vector<llama_model_kv_override> pre = vocab_pre_overrides(path);
    if (!pre.empty()) mp.kv_overrides = pre.data();
    llama_model * model = llama_model_load_from_file(path.c_str(), mp);
    if (model == nullptr) {
        throw std::runtime_error("llama.cpp cannot load " + path);
    }
    const int n = (int) tokens.size();
    const int step = chunk > 0 ? std::min(chunk, n) : n;
    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = n + 8;
    cp.n_batch = step;
    cp.n_ubatch = step;
    cp.n_threads = n_threads;
    cp.n_threads_batch = n_threads;
    cp.type_k = GGML_TYPE_F32;
    cp.type_v = GGML_TYPE_F32;
    // (as llama_logits: without it a chunk of 32 or more tokens computes its host weights on the first card,
    // and the reference then differs from a CPU's arithmetic)
    cp.op_offload = sp.op_offload || sp.ring;
    cp.flash_attn_type = flash ? LLAMA_FLASH_ATTN_TYPE_ENABLED : LLAMA_FLASH_ATTN_TYPE_DISABLED;
    llama_context * ctx = llama_init_from_model(model, cp);
    if (ctx == nullptr) {
        llama_model_free(model);
        throw std::runtime_error("llama.cpp cannot create a context");
    }
    llama_context_params dp = cp;
    dp.ctx_type  = LLAMA_CONTEXT_TYPE_MTP;
    dp.n_rs_seq  = 0;
    dp.ctx_other = ctx;
    llama_context * draft = llama_init_from_model(model, dp);
    if (draft == nullptr) {
        llama_free(ctx);
        llama_model_free(model);
        throw std::runtime_error("llama.cpp cannot create a draft (MTP) context");
    }
    llama_set_embeddings_nextn(ctx, true, /*masked*/ false);
    llama_set_embeddings_nextn(draft, true, /*masked*/ true);
    const int n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model));
    const size_t n_act = (size_t) llama_model_n_embd_out(model);
    hidden.assign((size_t) n * n_act, 0.0f);
    std::vector<float> out((size_t) n * n_vocab);
    std::vector<float> zero(n_act, 0.0f);
    llama_batch batch = llama_batch_init(step, 0, 1);
    llama_batch_ext * ext = llama_batch_ext_init(draft);
    for (int from = 0; from < n; from += step) {
        const int count = std::min(step, n - from);
        for (int i = 0; i < count; i++) {
            batch.token[i] = tokens[from + i];
            batch.pos[i] = from + i;
            batch.n_seq_id[i] = 1;
            batch.seq_id[i][0] = 0;
            batch.logits[i] = true;
        }
        batch.n_tokens = count;
        if (llama_decode(ctx, batch) != 0) {
            throw std::runtime_error("llama_decode failed");
        }
        memcpy(hidden.data() + (size_t) from * n_act, llama_get_embeddings_nextn(ctx), sizeof(float) * n_act * count);
        llama_batch_ext_clear(ext);
        for (int i = 0; i < count; i++) {
            const int at = from + i;
            const int32_t idx = llama_batch_ext_add_token(ext, 0, tokens[at]);
            const llama_pos pos = at;
            const float * row = at == 0 ? zero.data() : hidden.data() + (size_t) (at - 1) * n_act;
            if (idx < 0 || !llama_batch_ext_set_pos(ext, idx, &pos) || !llama_batch_ext_set_embd_state(ext, idx, { row, 1, n_act }) ||
                    !llama_batch_ext_set_output_logits(ext, idx, true)) {
                throw std::runtime_error("llama.cpp did not take a draft batch entry");
            }
        }
        if (llama_process(draft, LLAMA_PROCESS_TYPE_DECODE, ext) != 0) {
            throw std::runtime_error("llama_process failed for the draft context");
        }
        for (int i = 0; i < count; i++) {
            memcpy(out.data() + (size_t) (from + i) * n_vocab, llama_get_logits_ith(draft, i), sizeof(float) * n_vocab);
        }
        if (chained != nullptr && from + count == n) {
            // a chained guess, as common/speculative.cpp makes its second one: the block reads its guess at
            // the next position, with its own row of the last position in place of the model's
            const float * own = llama_get_embeddings_nextn_ith(draft, count - 1);
            const std::vector<float> h(own, own + n_act);
            const float * l = out.data() + (size_t) (n - 1) * n_vocab;
            const int32_t guess = (int32_t) (std::max_element(l, l + n_vocab) - l);
            llama_batch_ext_clear(ext);
            const int32_t idx = llama_batch_ext_add_token(ext, 0, guess);
            const llama_pos pos = n;
            if (idx < 0 || !llama_batch_ext_set_pos(ext, idx, &pos) || !llama_batch_ext_set_embd_state(ext, idx, { h.data(), 1, n_act }) ||
                    !llama_batch_ext_set_output_logits(ext, idx, true) || llama_process(draft, LLAMA_PROCESS_TYPE_DECODE, ext) != 0) {
                throw std::runtime_error("llama.cpp did not take the chained draft step");
            }
            chained->assign(llama_get_logits_ith(draft, 0), llama_get_logits_ith(draft, 0) + n_vocab);
        }
    }
    llama_batch_ext_free(ext);
    llama_batch_free(batch);
    llama_free(draft);
    llama_free(ctx);
    llama_model_free(model);
    return out;
}

// --state-file PATH (with --pipeline, with or without --mtp): the conversation state on disk.
// The first half of the tokens is read, remembered and saved; the rest is read and `generate` tokens are
// made. Then the file is loaded three times and the same rest and tokens must come out: into the pipeline
// that went on (a server whose live state is another conversation), into a new pipeline (a server started
// again), and a file cut short (nothing may count as read). A file of another model or another text must
// be refused. `make` gives a new pipeline, set up as the run wants it.
static bool state_check(const std::string & file, const std::function<std::unique_ptr<gpue::pipeline>()> & make, bool block,
        const std::vector<int32_t> & tokens, int step, int generate, int n_vocab, double tol) {
    const uint64_t tag = 0x6770756574657374ull;
    const int n = (int) tokens.size(), cut = std::max(1, n / 2);
    const std::vector<int32_t> head(tokens.begin(), tokens.begin() + cut), rest(tokens.begin() + cut, tokens.end());
    const auto best = [&](const std::vector<float> & l) {
        return (int32_t) (std::max_element(l.end() - n_vocab, l.end()) - (l.end() - n_vocab));
    };
    const auto diff = [](const std::vector<float> & p, const std::vector<float> & q) {
        double worst = p.size() == q.size() && !p.empty() ? 0.0 : 1e30;
        for (size_t i = 0; i < p.size() && i < q.size(); i++) worst = std::max(worst, fabs((double) p[i] - q[i]));
        return worst;
    };
    struct made { std::vector<float> last, shares; std::vector<int32_t> tokens; long long guesses = 0, right = 0; };
    // the rest of the prompt and the answer, from the position the pipeline is at
    const auto go_on = [&](gpue::pipeline & p, const std::vector<int32_t> & more) {
        made out;
        out.last = p.decode(more, step, false);
        out.last.assign(out.last.end() - n_vocab, out.last.end());
        if (block) {
            gpue::speculation spec(p, n_vocab);
            spec.seen = [&](float share, bool, bool) { out.shares.push_back(share); };  // (what the block gave each guess)
            spec.start(out.last);
            for (int i = 0; i < generate; i++) {
                const int32_t tok = best(spec.logits());
                spec.accept(tok);
                out.tokens.push_back(tok);
            }
            spec.finish();
            out.guesses = spec.drafted;
            out.right = spec.accepted;
        } else {
            std::vector<float> l = out.last;
            for (int i = 0; i < generate; i++) {
                out.tokens.push_back(best(l));
                l = p.decode({ out.tokens.back() }, 0, false);
            }
        }
        return out;
    };
    bool ok = true;
    const auto report = [&](const char * what, int at, int want, const made & got, const made & first) {
        size_t same = 0;
        while (same < got.tokens.size() && same < first.tokens.size() && got.tokens[same] == first.tokens[same]) same++;
        const double d = diff(got.last, first.last);
        const double ds = block ? diff(got.shares, first.shares) : 0.0;
        const bool good = at == want && d <= tol && same == first.tokens.size() && (!block || (got.guesses == first.guesses && ds <= tol));
        printf("%s: went on from %d (expected %d); logits after the prompt: largest difference %.3g; the same tokens: %zu of %zu",
               what, at, want, d, same, first.tokens.size());
        if (block) {
            printf("; %lld guesses read, %lld right (first time %lld, %lld), their shares: largest difference %.3g", got.guesses,
                   got.right, first.guesses, first.right, ds);
        }
        printf("%s\n", good ? "" : "  <-- WRONG");
        ok = ok && good;
    };
    std::unique_ptr<gpue::pipeline> a = make();
    a->decode(head, step, false);
    a->remember();
    auto t0 = std::chrono::steady_clock::now();
    const bool saved = a->save_state(file, tag);
    const double save_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    long long bytes = 0;
    {
        std::ifstream in(file, std::ios::binary | std::ios::ate);
        bytes = in ? (long long) in.tellg() : 0;
    }
    printf("state file: %d of %d tokens saved: %s, %lld bytes (%.1f KiB a token), %.3f s\n", cut, n, saved ? "yes" : "NO", bytes,
           bytes / 1024.0 / cut, save_s);
    if (!saved) {
        return false;
    }
    const made first = go_on(*a, rest);
    // refused files leave the pipeline as it is
    {
        std::vector<int32_t> other = tokens;
        other[0] = (other[0] + 1) % n_vocab;
        const int at = a->n_past();
        const int r1 = a->load_state(file, tag + 1, tokens), r2 = a->load_state(file, tag, other), r3 = a->load_state(file, tag, head),
                  r4 = a->load_state(file + ".none", tag, tokens);
        const bool good = r1 == -1 && r2 == -1 && r3 == -1 && r4 == -1 && a->n_past() == at;
        printf("refused: another model %d, another text %d, nothing after it %d, no file %d (each -1); position %d (was %d)%s\n", r1, r2,
               r3, r4, a->n_past(), at, good ? "" : "  <-- WRONG");
        ok = ok && good;
    }
    {
        t0 = std::chrono::steady_clock::now();
        const int at = a->load_state(file, tag, tokens);
        const double load_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        printf("loaded in %.3f s\n", load_s);
        report("into the pipeline that went on", at, cut, at == cut ? go_on(*a, rest) : made(), first);
        if (at == cut && a->can_rewind(cut) == cut) {
            // the loaded position is also one to go back to
            a->rewind(cut);
            const int back = a->n_past();
            report("back to the loaded position", back, cut, go_on(*a, rest), first);
        } else {
            printf("back to the loaded position: not possible  <-- WRONG\n");
            ok = false;
        }
    }
    a.reset();
    {
        std::unique_ptr<gpue::pipeline> b = make();
        const int at = b->load_state(file, tag, tokens);
        report("into a new pipeline", at, cut, at == cut ? go_on(*b, rest) : made(), first);
        // a file cut short: nothing counts as read, and reading from the start gives the same
        const std::string half = file + ".cut";
        {
            std::ifstream in(file, std::ios::binary);
            std::vector<char> all((size_t) bytes);
            in.read(all.data(), bytes);
            std::ofstream out(half, std::ios::binary);
            out.write(all.data(), bytes * 2 / 3);
        }
        const int cut_at = b->load_state(half, tag, tokens);
        const int past = b->n_past();
        remove(half.c_str());
        report("a file cut short, then all read again", cut_at == 0 && past == 0 ? 0 : -2, 0, go_on(*b, tokens), first);
    }
    return ok;
}

int main(int argc, char ** argv) {
    setvbuf(stdout, nullptr, _IONBF, 0);  // every line shows up at once, also in a log file (Windows has no line buffering)
    std::string path;
    int n_tokens = 48, seed = 1, n_threads = 4, chunk = 0, ring = 0, min_batch = 600;
    double tol = 1e-3;
    int block_first = 0;  // --block-first K: with --alternate, the first K devices keep their runs of layers
    bool flash = false, use_pipeline = false, last_only = false, in_ram = false, alternate = false, engine_only = false;
    int repeat = 1, followup = 0, generate = 0, rest_ms = 0, gen_device = -1, again = 0;
    bool profile = false, mtp = false, mtp_host_experts = false;
    int mtp_right = -1;  // --mtp-right PCT: that share of the guesses is replaced by the right token (to test both ways)
    float mtp_p = 0;     // --mtp-p X: guesses the block gives less than this share are not read (speculation::p_min)
    // --two-guesses X (with --mtp --generate, or --copy-draft): a second guess behind the first when both have
    // at least this share (speculation::two_min; the pipeline keeps its states two tokens back)
    float two_guesses = 0;
    std::string devices_arg, layers_arg, host_experts_arg, gen_sweep, hot_stats;
    int hot = 0;
    // --tail-rank R: split_tail_rank(R) for the whole run. --tail-check R[,R...] (with --pipeline): what leaving
    // out the least of a token's experts in RAM costs and gains, see below. --text FILE [--vocab other.gguf]:
    // the tokens of that text instead of random ones (at most --tokens of them when given).
    int tail_rank = 0, tail_prompt = 64;
    // --copy-draft N (with --pipeline --generate G): G tokens made alone, and made with guesses copied from the
    // text (speculation::copy_min = N): the tokens must be the same. --copy-right PCT: for the test, that share
    // of the steps reads the right token as a guess and the others a wrong one, whatever the text holds.
    // --copy-period P: the prompt repeats its first P tokens, so that copies are there to find.
    int copy_draft = 0, copy_right = -1, copy_period = 0;
    bool tokens_given = false;
    std::string tail_check, text_path, vocab_path;
    std::string state_file;  // --state-file PATH (with --pipeline): see state_check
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
        if (a == "--tokens") { n_tokens = atoi(next()); tokens_given = true; }
        else if (a == "--tail-rank") tail_rank = atoi(next());
        else if (a == "--copy-draft") copy_draft = atoi(next());
        else if (a == "--copy-right") copy_right = atoi(next());
        else if (a == "--copy-period") copy_period = atoi(next());
        else if (a == "--tail-check") tail_check = next();
        else if (a == "--tail-prompt") tail_prompt = atoi(next());
        else if (a == "--text") text_path = next();
        else if (a == "--state-file") state_file = next();
        else if (a == "--vocab") vocab_path = next();
        else if (a == "--seed") seed = atoi(next());
        else if (a == "--threads") n_threads = atoi(next());
        else if (a == "--tol") tol = atof(next());
        else if (a == "--flash") flash = true;
        else if (a == "--chunk") chunk = atoi(next());
        else if (a == "--devices") devices_arg = next();
        else if (a == "--layers") layers_arg = next();
        else if (a == "--host-experts") host_experts_arg = next();
        else if (a == "--hot") hot = atoi(next());
        else if (a == "--hot-stats") hot_stats = next();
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
        else if (a == "--llama-env") {
            const std::string kv = next();
            const size_t eq = kv.find('=');
            if (eq == std::string::npos || eq == 0) {
                fprintf(stderr, "--llama-env: NAME=VALUE\n");
                return 2;
            }
            llama_env.emplace_back(kv.substr(0, eq), kv.substr(eq + 1));
        }
        else if (a == "--mtp") mtp = true;
        else if (a == "--mtp-host-experts") mtp_host_experts = true;
        else if (a == "--mtp-right") mtp_right = atoi(next());
        else if (a == "--mtp-p") mtp_p = (float) atof(next());
        else if (a == "--two-guesses") two_guesses = (float) atof(next());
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
                        "       [--mtp] (a model with a draft block: compare what the block reads and its logits at every position)\n"
                        "       [--mtp-host-experts] (with --mtp and devices: the draft block's experts stay in RAM)\n"
                        "       [--mtp --pipeline --generate N [--mtp-right PCT] [--mtp-p X]] (the engine alone: N tokens made with the draft\n"
                        "                     block must be the tokens made without it; PCT percent of the guesses are\n"
                        "                     replaced by the right token, since a test model's block guesses at random)\n"
                        "       [--ram] (the engine reads the weights left on the host into RAM instead of mapping the file)\n"
                        "       [--llama-env NAME=VALUE] (the variable is set while llama.cpp runs and gone when the engine runs)\n"
                        "       [--text FILE [--vocab other.gguf]] (the tokens of that text instead of random ones)\n"
                        "       [--tail-rank R] (GPUE_TAIL_RANK: experts in RAM a generated token picked R-th or later are left out)\n"
                        "       [--pipeline --tail-check R[,R...] [--tail-prompt P]] (the engine alone: the first P tokens as a\n"
                        "                     prompt, the others one at a time as generated tokens are, once with every expert and\n"
                        "                     once for each R; prints how far the next-token distributions move and the speed)\n");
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
        if (!text_path.empty()) {
            std::ifstream f(text_path, std::ios::binary);
            if (!f) throw std::runtime_error("cannot read " + text_path);
            std::stringstream text;
            text << f.rdbuf();
            const std::string words = text.str(), from = vocab_path.empty() ? path : vocab_path;
            llama_backend_init();
            llama_model_params vp = llama_model_default_params();
            vp.vocab_only = true;
            const std::vector<llama_model_kv_override> pre = vocab_pre_overrides(from);
            if (!pre.empty()) vp.kv_overrides = pre.data();
            llama_model * vm = llama_model_load_from_file(from.c_str(), vp);
            if (vm == nullptr) throw std::runtime_error("cannot read the tokenizer of " + from);
            const llama_vocab * vocab = llama_model_get_vocab(vm);
            std::vector<llama_token> ids(words.size() + 16);
            const int n = llama_tokenize(vocab, words.data(), (int32_t) words.size(), ids.data(), (int32_t) ids.size(), true, false);
            if (n <= 0) throw std::runtime_error("the text has no tokens");
            ids.resize((size_t) n);
            for (llama_token id : ids) {
                if (id < 0 || id >= n_vocab) throw std::runtime_error("the tokenizer gives ids the model does not have");
            }
            llama_model_free(vm);
            if (tokens_given && n_tokens < n) ids.resize((size_t) n_tokens);
            tokens.assign(ids.begin(), ids.end());
            n_tokens = (int) tokens.size();
            printf("text: %d tokens of %s\n", n_tokens, text_path.c_str());
        }
        if (copy_period > 0) {
            for (int i = copy_period; i < n_tokens; i++) tokens[(size_t) i] = tokens[(size_t) (i % copy_period)];
        }
        if (tail_rank != 0) {
            gpue::split_tail_rank(tail_rank);
            printf("experts in RAM a generated token picked %d-th or later are left out\n", gpue::split_tail_rank());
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
        if (mtp) {
            if (!m.has_draft()) {
                fprintf(stderr, "--mtp: the model has no draft block\n");
                return 2;
            }
            if (use_pipeline) {
                if (!devices_arg.empty()) {
                    pl.draft = true;
                    pl.draft_experts_on_host = mtp_host_experts;
                    gpue::place_model(m, backends, pl);
                }
                if (mtp_host_experts) {
                    const ggml_tensor * exps = m.draft_layer().ffn_up_exps;
                    printf("the draft block's experts: %s\n", exps == nullptr ? "none" : exps->buffer == nullptr ||
                            ggml_backend_buffer_is_host(exps->buffer) ? "in RAM" : "on a device");
                }
                if (in_ram) {
                    gpue::load_into_ram(m);
                }
                const int n_ctx = n_tokens + generate + 8;
                const int step = chunk > 0 ? chunk : n_tokens;
                const auto best = [&](const std::vector<float> & l) {
                    return (int32_t) (std::max_element(l.end() - n_vocab, l.end()) - (l.end() - n_vocab));
                };
                // without the block
                std::vector<int32_t> alone;
                double alone_s = 0;
                {
                    gpue::pipeline pipe(m, n_ctx, n_threads, backends, sp.op_offload, ring, min_batch, false);
                    pipe.set_flash(flash);
                    std::vector<float> l = pipe.decode(tokens, step, false);
                    const auto t0 = std::chrono::steady_clock::now();
                    for (int i = 0; i < generate; i++) {
                        alone.push_back(best(l));
                        l = pipe.decode({ alone.back() }, 0, false);
                    }
                    alone_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
                }
                if (!state_file.empty()) {
                    const bool ok = state_check(state_file, [&] {
                        std::unique_ptr<gpue::pipeline> p(new gpue::pipeline(m, n_ctx, n_threads, backends, sp.op_offload, ring,
                                min_batch, false));
                        p->set_flash(flash);
                        p->enable_draft();
                        return p;
                    }, true, tokens, step, generate, n_vocab, tol);
                    printf("%s\n", ok ? "MATCH" : "MISMATCH");
                    return ok ? 0 : 1;
                }
                // the block's first guess, from a session (the path compared with llama.cpp) and from the pipeline
                std::vector<float> first_session;
                if (devices_arg.empty()) {
                    gpue::session se(m, n_ctx, n_threads, backends, sp.op_offload, false);
                    se.set_flash(flash);
                    se.enable_draft();
                    se.decode(tokens, true);
                    const size_t n_act = (size_t) m.hp.n_act();
                    std::vector<float> shifted(n_act, 0.0f);
                    shifted.insert(shifted.end(), se.hidden().begin(), se.hidden().end() - (ptrdiff_t) n_act);
                    se.draft(tokens, shifted, false);
                    first_session = se.draft({ alone.empty() ? 0 : alone[0] },
                            std::vector<float>(se.hidden().end() - (ptrdiff_t) n_act, se.hidden().end()), false);
                }
                gpue::pipeline pipe(m, n_ctx, n_threads, backends, sp.op_offload, ring, min_batch, false, two_guesses > 0 ? 2 : 1);
                pipe.set_flash(flash);
                pipe.enable_draft();
                bool ok = true;
                for (int pass = 0; pass < std::max(1, repeat); pass++) {
                    if (pass > 0) {
                        // as a server's next request: back to the remembered position, the rest of the prompt again
                        pipe.rewind(pipe.can_rewind(n_tokens - 1));
                    }
                    const int from = pipe.n_past();
                    const int keep = std::max(from, n_tokens - std::min(n_tokens, 9));
                    if (keep > from) {
                        pipe.decode(std::vector<int32_t>(tokens.begin() + from, tokens.begin() + keep), step, false);
                    }
                    pipe.remember();
                    std::vector<float> l = pipe.decode(std::vector<int32_t>(tokens.begin() + keep, tokens.end()), step, false);
                    if (pass == 0 && !first_session.empty() && generate > 0) {
                        const std::vector<float> first = pipe.draft({ alone[0] });
                        double worst = first.size() == first_session.size() ? 0.0 : 1e30;
                        for (size_t i = 0; i < first.size() && i < first_session.size(); i++) {
                            worst = std::max(worst, fabs((double) first[i] - first_session[i]));
                        }
                        printf("the block's first guess, pipeline against session: largest difference %.3g\n", worst);
                        ok = ok && worst <= tol;
                    }
                    gpue::speculation spec(pipe, n_vocab);
                    std::vector<int32_t> made;
                    if (mtp_right >= 0) {
                        int64_t hooked = 0;
                        spec.guess = [&, hooked](const std::vector<int32_t> &, int32_t g) mutable {
                            const size_t at = made.size() + (size_t) spec.asked;  // the token after the pending ones (or one further)
                            return at < alone.size() && (int) (hooked++ * 37 % 100) < mtp_right ? alone[at] : g;
                        };
                    }
                    spec.p_min = mtp_p;
                    spec.two_min = two_guesses;
                    spec.copy_min = copy_draft;  // (--copy-draft N with --mtp: both kinds of guesses)
                    int64_t told = 0, told_right = 0;
                    spec.seen = [&](float, bool right, bool) { told++; told_right += right ? 1 : 0; };
                    spec.start(l);
                    const auto t0 = std::chrono::steady_clock::now();
                    for (int i = 0; i < generate; i++) {
                        const int32_t tok = best(spec.logits());
                        spec.accept(tok);
                        made.push_back(tok);
                    }
                    spec.finish();
                    const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
                    size_t same = 0;
                    while (same < made.size() && same < alone.size() && made[same] == alone[same]) same++;
                    printf("with the draft block: %d tokens in %.2f s (alone %.2f s), %lld guesses read, %lld right, %lld left out "
                           "(%lld guesses in all, %lld right); the same tokens: %zu of %zu; the model has read %d of %d\n",
                           generate, sec, alone_s, (long long) spec.drafted, (long long) spec.accepted, (long long) spec.skipped,
                           (long long) told, (long long) told_right, same, alone.size(), pipe.n_past(), n_tokens + generate);
                    if (copy_draft > 0) {
                        printf("copied guesses: %lld read, %lld right, %lld found, %lld of those right\n", (long long) spec.copied,
                               (long long) spec.copied_right, (long long) spec.copy_found, (long long) spec.copy_found_right);
                    }
                    if (two_guesses > 0) {
                        printf("second guesses: %lld steps read two, %lld of the second ones right; %lld steps read %lld tokens\n",
                               (long long) spec.two, (long long) spec.two_right, (long long) spec.steps, (long long) spec.step_tokens);
                    }
                    ok = ok && same == alone.size();
                    if (pass == std::max(1, repeat) - 1 && n_tokens >= 5 && pipe.n_past() + 4 <= n_ctx) {
                        // One token back, apart from the generation. Four tokens are read at the same
                        // position in several ways, and the logits after the fourth compared with those of
                        // reading them one by one:
                        //   again:  one by one a second time (what the device itself varies by)
                        //   chunks: two tokens at once, then one (no going back: what the kernels for
                        //           several tokens differ by; on a card a choice of experts or of blocks
                        //           can tip over, and the logits then differ by much more than rounding)
                        //   back:   two tokens read and the second taken back, then three and the third
                        //           taken back
                        // and the states of the recurrent layers after the first token, read alone and
                        // read with a second one that is taken back. The first layer's states depend on
                        // nothing that can tip over: they tell whether going back itself is right.
                        const int at = pipe.n_past();
                        const int32_t a = tokens[0], b = tokens[1], c = tokens[2], d = tokens[3], x = tokens[4];
                        const auto diff = [](const std::vector<float> & p, const std::vector<float> & q) {
                            double worst = p.size() == q.size() ? 0.0 : 1e30;
                            for (size_t i = 0; i < p.size() && i < q.size(); i++) {
                                worst = std::max(worst, fabs((double) p[i] - q[i]));
                            }
                            return worst;
                        };
                        const auto states = [&] {
                            std::vector<std::vector<float>> all;
                            for (int il = 0; il < m.hp.n_layer; il++) {
                                all.push_back(pipe.state_now(il));
                            }
                            return all;
                        };
                        pipe.remember();
                        pipe.decode({ a }, 0, false);
                        const std::vector<std::vector<float>> states_alone = states();
                        pipe.decode({ b }, 0, false);
                        pipe.decode({ c }, 0, false);
                        const std::vector<float> one_by_one = pipe.decode({ d }, 0, false);
                        pipe.rewind(pipe.can_rewind(at));
                        pipe.decode({ a }, 0, false);
                        pipe.decode({ b }, 0, false);
                        pipe.decode({ c }, 0, false);
                        const std::vector<float> again = pipe.decode({ d }, 0, false);
                        pipe.rewind(pipe.can_rewind(at));
                        pipe.decode({ a, b }, 0, true);
                        pipe.decode({ c }, 0, false);
                        const std::vector<float> chunks = pipe.decode({ d }, 0, false);
                        pipe.rewind(pipe.can_rewind(at));
                        pipe.decode({ a, x }, 0, true);
                        pipe.step_back();
                        const std::vector<std::vector<float>> states_back = states();
                        pipe.decode({ b, c, x }, 0, true);
                        pipe.step_back();
                        const std::vector<float> with_back = pipe.decode({ d }, 0, false);
                        // two tokens back, where the pipeline keeps them: three tokens read and two taken back, twice
                        double worst2 = 0;
                        std::vector<std::vector<float>> states_back2;
                        if (pipe.state_back() >= 2) {
                            pipe.rewind(pipe.can_rewind(at));
                            pipe.decode({ a, x, c }, 0, true);
                            pipe.step_back(2);
                            states_back2 = states();
                            pipe.decode({ b, x, a }, 0, true);
                            pipe.step_back(2);
                            pipe.decode({ c }, 0, false);
                            const std::vector<float> with_back2 = pipe.decode({ d }, 0, false);
                            worst2 = diff(with_back2, one_by_one);
                            printf("two tokens back, against reading one by one: largest difference %.3g%s\n", worst2,
                                   best(with_back2) == best(one_by_one) ? "" : ", another most likely token");
                        }
                        const double worst = diff(with_back, one_by_one);
                        printf("one token back, against reading one by one: largest difference %.3g%s (again %.3g, chunks %.3g)\n", worst,
                               best(with_back) == best(one_by_one) ? "" : ", another most likely token",
                               diff(again, one_by_one), diff(chunks, one_by_one));
                        double state_worst = 0, state_first = -1, state2_first = -1;
                        int worst_layer = -1, n_states = 0;
                        for (int il = 0; il < m.hp.n_layer; il++) {
                            const std::vector<float> & p = states_alone[(size_t) il], & q = states_back[(size_t) il];
                            if (p.empty()) {
                                continue;
                            }
                            double most = 1e-30;
                            for (float f : p) most = std::max(most, fabs((double) f));
                            const double rel = diff(p, q) / most;
                            if (state_first < 0) {
                                // (the first layer's two states apart: the convolution's inputs, the net's memory)
                                const size_t conv = (size_t) m.hp.conv_state_size(il);
                                printf("the first recurrent layer (%d): the convolution's state differs by %.3g, the net's by %.3g (largest value %.3g)\n", il,
                                       diff(std::vector<float>(p.begin(), p.begin() + (ptrdiff_t) conv), std::vector<float>(q.begin(), q.begin() + (ptrdiff_t) conv)),
                                       diff(std::vector<float>(p.begin() + (ptrdiff_t) conv, p.end()), std::vector<float>(q.begin() + (ptrdiff_t) conv, q.end())), most);
                            }
                            if (state2_first < 0 && !states_back2.empty()) {
                                state2_first = diff(p, states_back2[(size_t) il]) / most;
                                printf("the first recurrent layer's states after one token, alone against two tokens taken back to: %.3g\n", state2_first);
                            }
                            if (state_first < 0) state_first = rel;
                            if (rel >= state_worst) { state_worst = rel; worst_layer = il; }
                            n_states++;
                        }
                        printf("the states after one token, alone against taken back to: the first recurrent layer %.3g, "
                               "the largest %.3g (in layer %d; %d layers have states), as shares of each layer's largest value\n",
                               state_first, state_worst, worst_layer, n_states);
                        if (!devices_arg.empty() && (worst > tol || same != alone.size()) && state_first <= 1e-3) {
                            printf("(on a card the tokens and the logits part ways where a choice of experts or of blocks tips over; "
                                   "the first layer's states say that going back is right)\n");
                        }
                        // (on the host everything is the same to rounding; on a card only the first layer's states must be)
                        ok = ok && (devices_arg.empty() ? worst <= tol && worst2 <= tol : true) && state_first <= 1e-3 && state2_first <= 1e-3;
                    }
                }
                printf(ok ? "MATCH\n" : "MISMATCH\n");
                llama_backend_free();
                return ok ? 0 : 1;
            }
            std::vector<float> their_h;
            std::vector<float> their_chained;
            const std::vector<float> their_logits = llama_draft(path, tokens, n_threads, flash, sp, chunk, their_h, &their_chained);
            if (!devices_arg.empty()) {
                pl.draft = true;
                pl.draft_experts_on_host = mtp_host_experts;
                gpue::place_model(m, backends, pl);
            }
            if (mtp_host_experts) {
                const ggml_tensor * exps = m.draft_layer().ffn_up_exps;
                printf("the draft block's experts: %s\n", exps == nullptr ? "none" : exps->buffer == nullptr ||
                        ggml_backend_buffer_is_host(exps->buffer) ? "in RAM" : "on a device");
            }
            if (in_ram) {
                gpue::load_into_ram(m);
            }
            gpue::session se(m, n_tokens + 8, n_threads, backends, sp.op_offload, false);
            se.set_flash(flash);
            se.enable_draft();
            const size_t n_act = (size_t) m.hp.n_act();
            const int step = chunk > 0 ? std::min(chunk, n_tokens) : n_tokens;
            std::vector<float> our_h, our_logits, before(n_act, 0.0f), own;
            for (int from = 0; from < n_tokens; from += step) {
                const std::vector<int32_t> part(tokens.begin() + from, tokens.begin() + std::min(n_tokens, from + step));
                se.decode(part, true);
                const std::vector<float> & h = se.hidden();
                if (h.size() != part.size() * n_act) {
                    throw std::runtime_error("the session gave no hidden rows");
                }
                // position p reads the row of token p - 1
                std::vector<float> shifted(before);
                shifted.insert(shifted.end(), h.begin(), h.end() - (ptrdiff_t) n_act);
                before.assign(h.end() - (ptrdiff_t) n_act, h.end());
                our_h.insert(our_h.end(), h.begin(), h.end());
                const std::vector<float> lg = se.draft(part, shifted, true, &own);
                our_logits.insert(our_logits.end(), lg.begin(), lg.end());
            }
            // the chained guess: the block's own row in place of the model's (pipeline::draft_more does the same)
            std::vector<float> our_chained;
            if (!our_logits.empty()) {
                const float * l = our_logits.data() + our_logits.size() - (size_t) n_vocab;
                our_chained = se.draft({ (int32_t) (std::max_element(l, l + n_vocab) - l) }, own, false);
            }
            const auto worst_of = [](const std::vector<float> & a, const std::vector<float> & b) {
                double worst = a.size() == b.size() ? 0.0 : 1e30;
                for (size_t i = 0; i < a.size() && i < b.size(); i++) {
                    worst = std::max(worst, fabs((double) a[i] - b[i]));
                }
                return worst;
            };
            int differs = 0;
            for (int r = 0; r < n_tokens && our_logits.size() == their_logits.size(); r++) {
                const float * a = their_logits.data() + (size_t) r * n_vocab, * b = our_logits.data() + (size_t) r * n_vocab;
                differs += (std::max_element(a, a + n_vocab) - a) != (std::max_element(b, b + n_vocab) - b);
            }
            const double dh = worst_of(our_h, their_h), dl = worst_of(our_logits, their_logits);
            const double dc = worst_of(our_chained, their_chained);
            printf("draft block: %d positions in chunks of %d; what it reads: largest difference %.3g; its logits: largest "
                   "difference %.3g, most likely token differs at %d positions; a chained guess: largest difference %.3g\n",
                   n_tokens, step, dh, dl, differs, dc);
            const bool ok = dh <= tol && dl <= tol && dc <= tol;
            printf(ok ? "MATCH (tolerance %.3g)\n" : "MISMATCH (tolerance %.3g)\n", tol);
            llama_backend_free();
            return ok ? 0 : 1;
        }
        std::vector<float> theirs;
        if (!engine_only) {
            theirs = llama_logits(path, tokens, n_threads, flash, sp, devices_arg.empty() && !use_pipeline ? 0 : chunk, last_only,
                    profile ? generate : 0, profile ? 0 : generate);
        }

        // GPUE_LLAMA_CONTROL=N: llama.cpp once more, reading N tokens at a time, against its first run. How far
        // llama.cpp is from itself when only the chunks change says how much of a difference between the engine
        // and llama.cpp can be rounding (on a card, ggml multiplies quantized weights differently for small chunks).
        if (!engine_only && getenv("GPUE_LLAMA_CONTROL") != nullptr && !last_only) {
            const int control_chunk = std::max(1, atoi(getenv("GPUE_LLAMA_CONTROL")));
            const std::vector<float> again = llama_logits(path, tokens, n_threads, flash, sp, control_chunk, false);
            const size_t n_vocab_c = again.size() / tokens.size();
            double worst = 0.0;
            int differs = 0;
            for (size_t r = 0; r < tokens.size() && again.size() == theirs.size(); r++) {
                const float * a = theirs.data() + r * n_vocab_c, * b = again.data() + r * n_vocab_c;
                size_t ta = 0, tb = 0;
                for (size_t j = 0; j < n_vocab_c; j++) {
                    worst = std::max(worst, fabs((double) a[j] - b[j]));
                    if (a[j] > a[ta]) ta = j;
                    if (b[j] > b[tb]) tb = j;
                }
                differs += ta != tb;
            }
            printf("control: llama.cpp in chunks of %d against llama.cpp %s: largest difference %.3g, most likely next token "
                   "differs at %d of %zu positions\n", control_chunk, chunk > 0 ? "in the chunks above" : "at once", worst, differs,
                   tokens.size());
        }

        if (!devices_arg.empty()) {
            pl.hot = gpue::hot_experts(m, pl.experts_on_host, hot, hot_stats);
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
            if (!state_file.empty()) {
                const bool ok = state_check(state_file, [&] {
                    std::unique_ptr<gpue::pipeline> p(new gpue::pipeline(m, n_tokens + generate + 8, n_threads, backends,
                            sp.op_offload, ring, min_batch, kv_f16));
                    p->set_flash(flash);
                    return p;
                }, false, tokens, chunk > 0 ? chunk : n_tokens, generate, n_vocab, tol);
                printf("%s\n", ok ? "MATCH" : "MISMATCH");
                return ok ? 0 : 1;
            }
            if (copy_draft > 0 || copy_right >= 0) {
                const auto best = [&](const std::vector<float> & l) {
                    return (int32_t) (std::max_element(l.end() - n_vocab, l.end()) - (l.end() - n_vocab));
                };
                const int step = chunk > 0 ? chunk : n_tokens;
                std::vector<int32_t> alone;
                std::vector<float> l = pipe.decode(tokens, step, false);
                auto t0 = std::chrono::steady_clock::now();
                for (int i = 0; i < generate; i++) {
                    alone.push_back(best(l));
                    l = pipe.decode({ alone.back() }, 0, false);
                }
                const double alone_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
                gpue::pipeline with(m, n_tokens + generate + 8, n_threads, backends, sp.op_offload, ring, min_batch, kv_f16,
                        two_guesses > 0 ? 2 : 1);
                with.set_flash(flash);
                if (mtp) {
                    with.enable_draft();
                } else {
                    with.enable_steps();
                }
                bool ok = true;
                for (int pass = 0; pass < std::max(1, repeat); pass++) {
                    if (pass > 0) with.rewind(0);
                    l = with.decode(tokens, step, false);
                    gpue::speculation spec(with, n_vocab);
                    spec.copy_min = copy_draft;
                    spec.two_min = two_guesses;
                    std::vector<int32_t> made;
                    int64_t asked = 0;
                    if (copy_right >= 0) {
                        spec.guess = [&](const std::vector<int32_t> &, int32_t g) {
                            const size_t at = made.size();  // the token after the pending ones
                            if (at >= alone.size()) return g;
                            return (int) (asked++ * 37 % 100) < copy_right ? alone[at] : (int32_t) ((alone[at] + 1) % n_vocab);
                        };
                    }
                    spec.start(l);
                    t0 = std::chrono::steady_clock::now();
                    for (int i = 0; i < generate; i++) {
                        const int32_t tok = best(spec.logits());
                        spec.accept(tok);
                        made.push_back(tok);
                    }
                    spec.finish();
                    const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
                    size_t same = 0;
                    while (same < made.size() && same < alone.size() && made[same] == alone[same]) same++;
                    printf("with copied guesses: %d tokens in %.2f s (alone %.2f s), %lld guesses read, %lld right; copied: %lld read, "
                           "%lld right, %lld found, %lld of those right; the same tokens: %zu of %zu; the model has read %d of %d\n",
                           generate, sec, alone_s, (long long) spec.drafted, (long long) spec.accepted, (long long) spec.copied,
                           (long long) spec.copied_right, (long long) spec.copy_found, (long long) spec.copy_found_right, same,
                           alone.size(), with.n_past(), n_tokens + generate);
                    if (two_guesses > 0) {
                        printf("second guesses: %lld steps read two, %lld of the second ones right; %lld steps read %lld tokens\n",
                               (long long) spec.two, (long long) spec.two_right, (long long) spec.steps, (long long) spec.step_tokens);
                    }
                    ok = ok && same == alone.size();
                }
                printf("%s\n", ok ? "MATCH" : "MISMATCH");
                return ok ? 0 : 1;
            }
            if (!tail_check.empty()) {
                // The first tokens as a prompt (exact in every pass), the others one at a time, as generated
                // tokens run: with every expert (twice: what two such passes differ by on this placement), then
                // with the least of each token's experts in RAM left out. Against the first pass: the
                // Kullback-Leibler divergence of the next-token distributions (mean, the worst), how often the
                // most likely token is the same, and how often it stays among the reference's best five.
                const int n_prompt = std::max(1, std::min(tail_prompt, n_tokens - 1)), n_rest = n_tokens - n_prompt;
                std::vector<int> ranks = { 0, 0 };
                for (const std::string & r : pieces(tail_check, ',')) ranks.push_back(atoi(r.c_str()));
                const std::vector<int32_t> head(tokens.begin(), tokens.begin() + n_prompt);
                std::vector<float> ref;  // log-probabilities of the first pass, [n_rest, n_vocab]
                const auto log_softmax = [&](const float * logits, float * out) {
                    const float top = *std::max_element(logits, logits + n_vocab);
                    double sum = 0;
                    for (int v = 0; v < n_vocab; v++) sum += std::exp((double) logits[v] - top);
                    const float lz = top + (float) std::log(sum);
                    for (int v = 0; v < n_vocab; v++) out[v] = logits[v] - lz;
                };
                printf("tail check: %d prompt tokens, %d tokens one at a time; split is %s\n", n_prompt, n_rest,
                       gpue::split_on() ? "on" : "OFF (GPUE_SPLIT: nothing is left out without it)");
                for (size_t pass = 0; pass < ranks.size(); pass++) {
                    gpue::split_tail_rank(ranks[pass]);
                    pipe.rewind(0);
                    std::vector<float> last = pipe.decode(head, chunk, false);
                    const int64_t skipped0 = gpue::split_tail_skipped(), ns0 = gpue::split_ns();
                    std::vector<float> lp((size_t) n_vocab);
                    double kl_sum = 0, kl_max = 0;
                    int same = 0, in5 = 0;
                    const auto t0 = std::chrono::steady_clock::now();
                    for (int i = 0; i < n_rest; i++) {
                        last = pipe.decode({ tokens[(size_t) (n_prompt + i)] }, 0, false);
                        log_softmax(last.data() + last.size() - n_vocab, lp.data());
                        if (pass == 0) {
                            ref.insert(ref.end(), lp.begin(), lp.end());
                            continue;
                        }
                        const float * r = ref.data() + (size_t) i * n_vocab;
                        double kl = 0;
                        for (int v = 0; v < n_vocab; v++) {
                            if (r[v] > -30.0f) kl += std::exp((double) r[v]) * ((double) r[v] - lp[(size_t) v]);
                        }
                        kl_sum += kl;
                        kl_max = std::max(kl_max, kl);
                        const int top_r = (int) (std::max_element(r, r + n_vocab) - r);
                        const int top_o = (int) (std::max_element(lp.begin(), lp.end()) - lp.begin());
                        same += top_r == top_o;
                        int above = 0;  // tokens the reference likes better than this pass's pick
                        for (int v = 0; v < n_vocab; v++) above += r[v] > r[top_o];
                        in5 += above < 5;
                    }
                    const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
                    const double exp_ms = (gpue::split_ns() - ns0) / 1e6 / n_rest;
                    if (pass == 0) {
                        printf("tail check, every expert: %.2f tokens/s (experts in RAM %.2f ms a token)\n", n_rest / sec, exp_ms);
                    } else {
                        printf("tail check, %s: %.2f tokens/s (experts in RAM %.2f ms a token), left out %lld picks; "
                               "KL mean %.5f, worst %.4f; same most likely token %d of %d (%.1f %%), among the best five %d\n",
                               ranks[pass] == 0 ? "every expert again" : ("rank " + std::to_string(ranks[pass]) + " and later left out").c_str(),
                               n_rest / sec, exp_ms, (long long) (gpue::split_tail_skipped() - skipped0), kl_sum / n_rest, kl_max,
                               same, n_rest, 100.0 * same / n_rest, in5);
                    }
                }
                gpue::split_tail_rank(0);
                return 0;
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
        if (gpue::trace_on()) {
            print_trace(m.hp.n_layer);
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
