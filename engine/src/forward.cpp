// The forward pass on the CPU, in two forms that share one graph builder:
//  - forward_reference: one graph for a whole sequence, nothing cached. The yardstick.
//  - session: keeps the keys and values of the tokens it has read, so each call computes only the new ones.
// Both are checked against llama.cpp (tools/compare.cpp): the graph uses the same ggml operations in the
// same order as llama.cpp's src/models/openai-moe.cpp with flash attention off.
#include "gpue.h"
#include "split.h"

#include "ggml-cpu.h"
#include "ggml-alloc.h"

#include <map>
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <condition_variable>
#include <deque>
#include <memory>
#include <mutex>
#include <set>
#include <string>
#include <thread>
#include <limits>
#include <stdexcept>

namespace gpue {
bool trace_on() {
    static const bool on = getenv("GPUE_TRACE") != nullptr;
    return on;
}

// A graph did not get its memory: a device has no room for it. Nothing was computed.
struct no_room : std::runtime_error {
    using std::runtime_error::runtime_error;
};

// After a graph did not get its memory, ggml's allocator still holds the plan it made for that graph, with
// no buffer behind it on the device that had no room. A next graph of the same shape with smaller tensors,
// which is what the same chunk at half the size is, then passes for one that needs no new plan and is
// given addresses in the buffer that is not there: gpue-server ended inside ggml_gallocr_alloc_graph when
// a 4251-token chunk of one layer did not fit on a card and the 2125-token one was tried (two 8 GB cards,
// experiment 143). So the allocator is given a plan that no chunk's graph matches, for one small
// operation: the next graph is then planned from the start, and its buffers are asked for anew.
static void forget_plan(ggml_backend_sched_t sched) {
    const size_t nodes = 8;
    ggml_init_params ip = { ggml_tensor_overhead() * nodes + ggml_graph_overhead_custom(nodes, false), nullptr, /*.no_alloc =*/ true };
    ggml_context * ctx = ggml_init(ip);
    ggml_cgraph * gf = ggml_new_graph_custom(ctx, nodes, false);
    ggml_tensor * one = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 1);
    ggml_set_input(one);
    ggml_build_forward_expand(gf, ggml_scale(ctx, one, 1.0f));
    ggml_backend_sched_reset(sched);
    ggml_backend_sched_reserve(sched, gf);
    ggml_backend_sched_reset(sched);
    ggml_free(ctx);
}

// Gives a graph its memory on the devices. false: one of them has no room.
// GPUE_GRAPH_STATS=1 prints what each graph takes on each device (stderr): the memory of a chunk's graph
// grows with the chunk and with the keys it attends over, and this is how to see by how much on a given
// model. For tests, `limit_env` names a variable (GPUE_TEST_GRAPH_CELLS, GPUE_TEST_KEPT_CELLS,
// GPUE_TEST_DRAFT_CELLS) that holds a number: a graph with more tokens x keys than that counts as one
// without room, on a machine with room for all.
bool give_memory(ggml_backend_sched_t sched, ggml_cgraph * gf, const char * what, int64_t n_tokens, int64_t n_keys,
        const char * limit_env) {
    static const bool stats = getenv("GPUE_GRAPH_STATS") != nullptr && atoi(getenv("GPUE_GRAPH_STATS")) > 0;
    bool fits = ggml_backend_sched_alloc_graph(sched, gf);
    if (!fits) {
        forget_plan(sched);
    }
    const char * limit = getenv(limit_env);
    if (!stats && limit == nullptr) {
        return fits;
    }
    std::string line = std::string("gpue: ") + what + ": " + std::to_string(n_tokens) + " tokens, " + std::to_string(n_keys) + " keys";
    for (int i = 0; i < ggml_backend_sched_get_n_backends(sched); i++) {
        ggml_backend_t b = ggml_backend_sched_get_backend(sched, i);
        const size_t bytes = ggml_backend_sched_get_buffer_size(sched, b);
        if (bytes > 0) {
            char part[160];
            snprintf(part, sizeof(part), ", %s %.1f MiB", ggml_backend_name(b), (double) bytes / (1024.0 * 1024.0));
            line += part;
        }
    }
    if (fits && limit != nullptr && n_tokens * n_keys > atoll(limit)) {
        fits = false;
    }
    if (stats) {
        fprintf(stderr, "%s%s\n", line.c_str(), fits ? "" : " (no room)");
    }
    return fits;
}
trace_map & engine_trace() {
    static trace_map kept;
    return kept;
}
bool trace_node(ggml_tensor * t, bool ask, void * user_data) {
    static const char * const names[] = {"hc_combine-", "ffn_out-", "l_last-", "l_out-", "ple_out-", "hc_norm-", "hc_gate-",
                                         "hc_mixed-", "hc_inject-", "linear_attn_out-", "attn_output-"};
    bool wanted = false;
    for (const char * n : names) {
        wanted = wanted || strncmp(t->name, n, strlen(n)) == 0;
    }
    if (ask || !wanted) {
        return ask ? wanted : true;
    }
    std::vector<float> & into = (*(trace_map *) user_data)[t->name];
    // (A view that skips over memory spans more bytes than its elements take: copying its span overran
    // the vector, which ended gpue-compare on the real Qwen4-35B-A3B with a corrupted heap. Such a tensor is
    // left out.)
    if (t->type == GGML_TYPE_F32 && into.empty() && ggml_is_contiguous(t)
            && ggml_nbytes(t) == (size_t) ggml_nelements(t) * sizeof(float)) {  // (the first of two tensors with one name: llama.cpp's two hc_combine)
        into.resize((size_t) ggml_nelements(t));
        ggml_backend_tensor_get(t, into.data(), 0, ggml_nbytes(t));
    }
    return true;
}
static void trace_name(ggml_tensor * t, const char * what, int il) {
    if (trace_on()) {
        ggml_format_name(t, "%s-%d", what, il);
    }
}

namespace {

struct graph_inputs {
    ggml_tensor * tokens    = nullptr;  // I32 [n_tokens]
    ggml_tensor * pos       = nullptr;  // I32 [n_tokens]
    ggml_tensor * mask_full = nullptr;  // F32 [n_keys, n_tokens]: 0 where a token may look, -inf elsewhere
    ggml_tensor * mask_swa  = nullptr;  // the same for sliding-window layers
    ggml_tensor * act       = nullptr;  // F32 [n_embd, n_tokens]: what the stage before computed
    ggml_tensor * ple_rows  = nullptr;  // I32 [ple_heads * n_tokens]: the rows of the n-gram table each token reads
    // for the layers whose attention picks blocks (see qsa_mask): which blocks each token may pick from
    // (F32 [n_blocks, n_tokens], 0 or -inf), the tokens after its last whole block (F32 [n_keys, n_tokens],
    // 1 or 0) and the blocks' positions (I32 [n_blocks * n_pos])
    ggml_tensor * qsa_blocks = nullptr, * qsa_tail = nullptr, * qsa_pos = nullptr;
    std::vector<ggml_tensor *> zeros;   // states of recurrent layers when nothing is kept (the reference path): to be zeroed
    // set before the graph is built: also give what the draft block reads (h_out, F32 [n_act, n_tokens]:
    // the residual streams of every token before the output mixer). Every token then passes the last layer whole.
    bool          want_h    = false;
    ggml_tensor * h_out     = nullptr;
};

// The keys and values of the tokens read so far (null for the reference path, which has none).
struct kv_view {
    const std::vector<ggml_tensor *> * k = nullptr;  // per layer, [n_rot * n_head_kv, n_ctx rounded up]
    const std::vector<ggml_tensor *> * v = nullptr;
    const std::vector<ggml_tensor *> * x = nullptr;  // the indexer's keys of the layers whose attention picks blocks
    int64_t n_past = 0;
    // every token read so far and the run's own, from position 0 (null: the run's tokens start at 0);
    // read by a model that hashes token n-grams
    const std::vector<int32_t> * seen = nullptr;
    bool    flash  = false;  // flash attention (no n_keys x n_tokens matrix), as llama.cpp's -fa 1
    // A run of two or more tokens also leaves the recurrent layers' states as they were before its last
    // token, in the second row of each state (see alloc_kv and state_backs): a step of `speculation`
    // whose guess was wrong then goes one token back without reading anything again.
    bool    back   = false;
    // masks for this chunk that already sit on the device (null: the run sends its own); 32-bit, or
    // 16-bit as flash attention reads them
    ggml_tensor * mask_full = nullptr;
    ggml_tensor * mask_swa  = nullptr;
    // For a graph that is kept from run to run (see `direct`): what changes with the position comes from
    // small tensors that sit on each layer's device, not from the graph.
    const struct kept_inputs * kept = nullptr;
};

// Per layer: the positions, the cache rows the new keys and values go to, and the mask of the layer's kind.
struct kept_inputs {
    std::vector<ggml_tensor *> pos;   // I32 [n_tokens]
    std::vector<ggml_tensor *> rows;  // I64 [n_tokens]
    std::vector<ggml_tensor *> mask;  // [n_keys, n_tokens], 16-bit with flash attention
    int64_t n_keys = 0;
};

// A run attends over the keys read so far and its own, rounded up to a multiple of 256; the rows past
// the last token are masked out. llama.cpp rounds the same way (llama_kv_cache::get_n_kv). Two things
// depend on it. The graph of one generated token keeps its shapes from token to token, so it can be
// kept (see `direct`). And the CUDA backend picks its flash attention kernel by it: only with a multiple
// of 256 keys does it read each key once for all the query heads that share it (gpt-oss: 8 of them) and
// skip the squares of the mask that are masked out entirely. On the development PC the rounding alone
// made a generated token 8 ms faster (of 130), and the tokens came out the same as llama.cpp's.
// (GPUE_KEYS_PAD=1 turns the rounding off, to measure what it is worth.)
int64_t pad_keys(int64_t n) {
    static const int64_t pad = getenv("GPUE_KEYS_PAD") ? std::max(1, atoi(getenv("GPUE_KEYS_PAD"))) : 256;
    return (n + pad - 1) / pad * pad;
}

// The keys a run of n_tokens attends over (without a cache: its own tokens).
// (A recurrent layer's entries of k and v are its states, not keys and values: see alloc_kv.)
int64_t cache_rows_of(const hparams & hp, const std::vector<ggml_tensor *> & k) {
    for (size_t il = 0; il < k.size(); il++) {
        if (k[il] != nullptr && !hp.recr((int) il)) {
            return k[il]->ne[1];
        }
    }
    return 0;
}

int64_t keys_of(const hparams & hp, const kv_view & kv, int64_t n_tokens) {
    const int64_t used = kv.n_past + n_tokens;
    if (kv.k == nullptr) {
        return used;
    }
    const int64_t rows = cache_rows_of(hp, *kv.k);
    return rows > 0 ? std::max(used, std::min<int64_t>(rows, pad_keys(used))) : used;
}

// Writes the new tokens' rows after the n_past rows already there and returns the first n_keys rows
// (n_past + n_tokens of them hold tokens, the mask hides the rest).
// With `rows` the rows to write come from that tensor, as llama.cpp writes its cache: the graph then does
// not depend on the position.
ggml_tensor * store_and_view(ggml_context * ctx, ggml_cgraph * gf, const hparams & hp, ggml_tensor * cache,
        ggml_tensor * cur, int64_t n_past, int64_t n_keys, ggml_tensor * rows) {
    const int64_t n_tokens = cur->ne[2];
    const size_t  row = ggml_row_size(cache->type, cache->ne[0]);
    if (rows != nullptr) {
        ggml_tensor * flat = ggml_view_2d(ctx, cur, cache->ne[0], n_tokens, cur->nb[2], 0);
        ggml_build_forward_expand(gf, ggml_set_rows(ctx, cache, flat, rows));
    } else {
        ggml_tensor * dst = ggml_view_1d(ctx, cache, n_tokens * cache->ne[0], n_past * row);
        ggml_build_forward_expand(gf, ggml_cpy(ctx, cur, dst));
    }
    return ggml_view_3d(ctx, cache, hp.n_rot, hp.n_head_kv, n_keys,
            ggml_row_size(cache->type, hp.n_rot), row, 0);
}

ggml_tensor * rms_norm(ggml_context * ctx, ggml_tensor * cur, ggml_tensor * weight, float eps) {
    return ggml_mul(ctx, ggml_rms_norm(ctx, cur, eps), weight);
}

ggml_tensor * linear(ggml_context * ctx, ggml_tensor * w, ggml_tensor * b, ggml_tensor * cur) {
    cur = ggml_mul_mat(ctx, w, cur);
    return b ? ggml_add(ctx, cur, b) : cur;
}

ggml_tensor * rope(ggml_context * ctx, const hparams & hp, ggml_tensor * cur, ggml_tensor * pos) {
    if (hp.n_pos == 4) {
        // Qwen3.5: interleaved sections, four position numbers per token (see positions)
        int sections[GGML_MROPE_SECTIONS] = {hp.rope_sections[0], hp.rope_sections[1], hp.rope_sections[2], hp.rope_sections[3]};
        return ggml_rope_multi(ctx, cur, pos, nullptr, hp.n_rope, sections, GGML_ROPE_TYPE_IMROPE, hp.n_ctx_orig_yarn,
                hp.rope_freq_base, hp.rope_freq_scale, hp.yarn_ext_factor, hp.yarn_attn_factor, hp.yarn_beta_fast, hp.yarn_beta_slow);
    }
    return ggml_rope_ext(ctx, cur, pos, nullptr, hp.n_rope, GGML_ROPE_TYPE_NEOX, hp.n_ctx_orig_yarn,
            hp.rope_freq_base, hp.rope_freq_scale, hp.yarn_ext_factor, hp.yarn_attn_factor, hp.yarn_beta_fast, hp.yarn_beta_slow);
}

// The position numbers of n tokens from n_past on, as the graph's position tensor takes them: one per
// token, or four (Qwen3.5: a text token's are p, p, p, 0, each kind together, as llama.cpp's batch gives them).
std::vector<int32_t> positions(const hparams & hp, int64_t n_past, int64_t n) {
    std::vector<int32_t> pos((size_t) (n * hp.n_pos), 0);
    for (int64_t s = 0; s < std::min<int64_t>(hp.n_pos, 3); s++) {
        for (int64_t i = 0; i < n; i++) {
            pos[s * n + i] = (int32_t) (n_past + i);
        }
    }
    return pos;
}

// What the layers whose attention picks blocks need from the host for a run of n tokens at n_past over
// n_keys cache rows (see hparams::qsa_ratio): for each token which blocks are whole at it, its tail, and
// where each block starts.
struct qsa_host {
    std::vector<float>   blocks, tail;
    std::vector<int32_t> pos;
};

int64_t qsa_blocks_of(const hparams & hp, int64_t n_keys) {
    return n_keys / hp.qsa_ratio;
}

qsa_host qsa_inputs(const hparams & hp, int64_t n_past, int64_t n, int64_t n_keys) {
    const int64_t ratio = hp.qsa_ratio, n_blocks = qsa_blocks_of(hp, n_keys);
    const float ninf = -std::numeric_limits<float>::infinity();
    qsa_host out;
    out.blocks.assign((size_t) (n_blocks * n), ninf);
    out.tail.assign((size_t) (n_keys * n), 0.0f);
    for (int64_t i = 0; i < n; i++) {
        const int64_t rank = n_past + i;
        const int64_t whole = std::min(n_blocks, (rank + 1) / ratio);
        std::fill(out.blocks.begin() + i * n_blocks, out.blocks.begin() + i * n_blocks + whole, 0.0f);
        for (int64_t k = 0; k < (rank + 1) % ratio; k++) {
            out.tail[(size_t) (i * n_keys + rank - k)] = 1.0f;
        }
    }
    out.pos.assign((size_t) (n_blocks * hp.n_pos), 0);
    for (int64_t s = 0; s < hp.n_pos; s++) {
        for (int64_t b = 0; b < n_blocks; b++) {
            out.pos[(size_t) (s * n_blocks + b)] = (int32_t) (b * ratio);
        }
    }
    return out;
}

// The mask of a layer whose attention picks blocks (qwen4exp's QSA), [n_keys, n_tokens] with 0 where a
// token looks and -inf elsewhere, as llama.cpp's build_qsa_sel gives it for one sequence. `cur` is the
// layer's input. The indexer's key of each token is written to `cache` (null: the run starts at
// position 0 and has every token); a block's key is the mean of its tokens' keys, normed and rotated to
// the block's first position. A block's score for a token is the sum over the indexer's query heads of
// the positive part of query times key.
ggml_tensor * qsa_mask(ggml_context * ctx, ggml_cgraph * gf, const hparams & hp, const layer & l, ggml_tensor * cur,
        ggml_tensor * pos, graph_inputs & in, ggml_tensor * cache, int64_t n_past, int64_t n_keys, ggml_tensor * rows) {
    const int64_t n = cur->ne[1], ratio = hp.qsa_ratio, dim = hp.idx_dim;
    const int64_t n_blocks = qsa_blocks_of(hp, n_keys);
    if (in.qsa_blocks == nullptr) {
        in.qsa_blocks = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, std::max<int64_t>(n_blocks, 1), n);
        in.qsa_tail   = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_keys, n);
        in.qsa_pos    = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, std::max<int64_t>(n_blocks, 1) * hp.n_pos);
        ggml_set_input(in.qsa_blocks);
        ggml_set_input(in.qsa_tail);
        ggml_set_input(in.qsa_pos);
    }
    ggml_tensor * k_raw = ggml_mul_mat(ctx, l.idx_k, cur);  // [dim, n]
    ggml_tensor * all = k_raw;                               // every token's key, [dim, at least n_blocks * ratio]
    if (cache != nullptr) {
        if (rows != nullptr) {
            ggml_build_forward_expand(gf, ggml_set_rows(ctx, cache, k_raw, rows));
        } else {
            ggml_tensor * dst = ggml_view_1d(ctx, cache, n * dim, n_past * ggml_row_size(cache->type, dim));
            ggml_build_forward_expand(gf, ggml_cpy(ctx, k_raw, dst));
        }
        all = cache;
    } else {
        ggml_build_forward_expand(gf, k_raw);
    }
    if (n_blocks == 0) {
        return ggml_log(ctx, in.qsa_tail);
    }
    const size_t col = ggml_row_size(all->type, dim);
    ggml_tensor * pooled = nullptr;
    for (int64_t i = 0; i < ratio; i++) {
        ggml_tensor * slice = ggml_view_2d(ctx, all, dim, n_blocks, col * ratio, i * col);
        pooled = pooled ? ggml_add(ctx, pooled, slice) : ggml_cont(ctx, slice);
    }
    pooled = rms_norm(ctx, ggml_scale(ctx, pooled, 1.0f / (float) ratio), l.idx_k_norm, hp.norm_rms_eps);
    pooled = ggml_reshape_2d(ctx, rope(ctx, hp, ggml_reshape_3d(ctx, pooled, dim, 1, n_blocks), in.qsa_pos), dim, n_blocks);

    ggml_tensor * q = ggml_reshape_3d(ctx, ggml_mul_mat(ctx, l.idx_q, cur), dim, hp.idx_heads, n);
    q = rope(ctx, hp, rms_norm(ctx, q, l.idx_q_norm, hp.norm_rms_eps), pos);
    q = ggml_cont(ctx, ggml_permute(ctx, q, 0, 2, 1, 3));  // [dim, n, heads]
    ggml_tensor * score = nullptr;
    for (int64_t h = 0; h < hp.idx_heads; h++) {
        ggml_tensor * qh = ggml_view_2d(ctx, q, dim, n, q->nb[1], h * q->nb[2]);
        ggml_tensor * sh = ggml_relu(ctx, ggml_mul_mat(ctx, pooled, qh));  // [n_blocks, n]
        score = score ? ggml_add(ctx, score, sh) : sh;
    }
    score = ggml_add(ctx, ggml_scale(ctx, score, 1.0f / sqrtf((float) dim)), in.qsa_blocks);

    // 1 for the blocks a token may pick from; with more of them than it may pick, 1 for the best ones only
    ggml_tensor * picked = ggml_step(ctx, ggml_scale_bias(ctx, in.qsa_blocks, 1.0f, 1.0f));
    const int64_t n_top = hp.qsa_top_k / ratio;
    if (n_blocks > n_top) {
        ggml_tensor * top = ggml_top_k(ctx, score, (int) n_top);  // [n_top, n]
        ggml_tensor * none = ggml_fill(ctx, ggml_new_tensor_4d(ctx, GGML_TYPE_F32, n_blocks, 1, 1, 1), 0.0f);
        none = ggml_reshape_3d(ctx, ggml_repeat_4d(ctx, none, n_blocks, n, 1, 1), 1, n_blocks, n);
        ggml_tensor * ones = ggml_fill(ctx, ggml_new_tensor_4d(ctx, GGML_TYPE_F32, n_top, 1, 1, 1), 1.0f);
        ones = ggml_reshape_3d(ctx, ggml_repeat_4d(ctx, ones, n_top, n, 1, 1), 1, n_top, n);
        ggml_tensor * best = ggml_set_rows(ctx, none, ones, ggml_reshape_3d(ctx, top, n_top, n, 1));
        picked = ggml_mul(ctx, picked, ggml_reshape_2d(ctx, best, n_blocks, n));
    }
    // every token of a picked block, then the tail
    ggml_tensor * cells = ggml_repeat_4d(ctx, ggml_reshape_3d(ctx, picked, 1, n_blocks, n), ratio, n_blocks, n, 1);
    cells = ggml_reshape_2d(ctx, cells, ratio * n_blocks, n);
    if (ratio * n_blocks < n_keys) {
        ggml_tensor * rest = ggml_fill(ctx, ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_keys - ratio * n_blocks, n), 0.0f);
        cells = ggml_concat(ctx, cells, rest, 0);
    }
    return ggml_log(ctx, ggml_add(ctx, cells, in.qsa_tail));
}

ggml_tensor * attention(ggml_context * ctx, ggml_cgraph * gf, const hparams & hp, const layer & l,
        ggml_tensor * cur, ggml_tensor * pos, ggml_tensor * mask, ggml_tensor * cache_k, ggml_tensor * cache_v, int64_t n_past,
        int64_t n_keys, bool flash, ggml_tensor * rows = nullptr) {
    const int64_t n_tokens = cur->ne[1];

    ggml_tensor * q = linear(ctx, l.wq, l.wq_b, cur);
    ggml_tensor * out_gate = nullptr;
    if (hp.gated_attn) {
        // the query matrix gives, for each head, the query and then a gate for the head's output
        const size_t e = ggml_element_size(q);
        out_gate = ggml_view_3d(ctx, q, hp.n_rot, hp.n_head, n_tokens, e * hp.n_rot * 2, e * hp.n_rot * 2 * hp.n_head, e * hp.n_rot);
        out_gate = ggml_cont_2d(ctx, out_gate, (int64_t) hp.n_rot * hp.n_head, n_tokens);
        q = ggml_view_3d(ctx, q, hp.n_rot, hp.n_head, n_tokens, e * hp.n_rot * 2, e * hp.n_rot * 2 * hp.n_head, 0);
    } else {
        q = ggml_reshape_3d(ctx, q, hp.n_rot, hp.n_head, n_tokens);
    }
    ggml_tensor * k = ggml_reshape_3d(ctx, linear(ctx, l.wk, l.wk_b, cur), hp.n_rot, hp.n_head_kv, n_tokens);
    ggml_tensor * v = ggml_reshape_3d(ctx, linear(ctx, l.wv, l.wv_b, cur), hp.n_rot, hp.n_head_kv, n_tokens);
    if (l.attn_q_norm != nullptr) {
        q = rms_norm(ctx, q, l.attn_q_norm, hp.norm_rms_eps);
        k = rms_norm(ctx, k, l.attn_k_norm, hp.norm_rms_eps);
    }
    q = rope(ctx, hp, q, pos);
    k = rope(ctx, hp, k, pos);
    ggml_build_forward_expand(gf, q);
    ggml_build_forward_expand(gf, v);
    ggml_build_forward_expand(gf, k);
    if (cache_k != nullptr) {
        k = store_and_view(ctx, gf, hp, cache_k, k, n_past, n_keys, rows);
        v = store_and_view(ctx, gf, hp, cache_v, v, n_past, n_keys, rows);
    }

    q = ggml_permute(ctx, q, 0, 2, 1, 3);  // [n_rot, n_tokens, n_head]
    k = ggml_permute(ctx, k, 0, 2, 1, 3);  // [n_rot, n_keys, n_head_kv]
    v = ggml_permute(ctx, v, 0, 2, 1, 3);

    if (flash) {
        // as llama.cpp's build_attn_mha with flash attention: keys and values in 16-bit, the mask too.
        // A cache kept in 16-bit needs no cast: casting all keys and values so far for every layer of
        // every generated token cost most of a millisecond per layer after a 4096-token prompt.
        if (k->type != GGML_TYPE_F16) k = ggml_cast(ctx, k, GGML_TYPE_F16);
        if (v->type != GGML_TYPE_F16) v = ggml_cast(ctx, v, GGML_TYPE_F16);
        cur = ggml_flash_attn_ext(ctx, q, k, v, mask->type == GGML_TYPE_F16 ? mask : ggml_cast(ctx, mask, GGML_TYPE_F16),
                1.0f / sqrtf((float) hp.n_rot), 0.0f, 0.0f);
        if (l.attn_sinks != nullptr) ggml_flash_attn_ext_add_sinks(cur, l.attn_sinks);
        ggml_prec_set_acc(cur, GGML_PREC_F32);
        cur = ggml_reshape_2d(ctx, cur, cur->ne[0] * cur->ne[1], cur->ne[2] * cur->ne[3]);
        ggml_build_forward_expand(gf, cur);
        if (out_gate != nullptr) cur = ggml_mul(ctx, cur, ggml_sigmoid(ctx, out_gate));
        return linear(ctx, l.wo, l.wo_b, cur);
    }

    if (k->type != GGML_TYPE_F32) k = ggml_cast(ctx, k, GGML_TYPE_F32);
    if (v->type != GGML_TYPE_F32) v = ggml_cast(ctx, v, GGML_TYPE_F32);
    ggml_tensor * kq = ggml_mul_mat(ctx, k, q);  // [n_keys, n_tokens (queries), n_head]
    kq = ggml_soft_max_ext(ctx, kq, mask, 1.0f / sqrtf((float) hp.n_rot), 0.0f);
    if (l.attn_sinks != nullptr) ggml_soft_max_add_sinks(kq, l.attn_sinks);

    v = ggml_cont(ctx, ggml_transpose(ctx, v));
    ggml_tensor * kqv = ggml_mul_mat(ctx, v, kq);  // [n_rot, n_tokens, n_head]
    cur = ggml_permute(ctx, kqv, 0, 2, 1, 3);
    cur = ggml_cont_2d(ctx, cur, cur->ne[0] * cur->ne[1], cur->ne[2] * cur->ne[3]);
    ggml_build_forward_expand(gf, cur);
    if (out_gate != nullptr) cur = ggml_mul(ctx, cur, ggml_sigmoid(ctx, out_gate));

    return linear(ctx, l.wo, l.wo_b, cur);
}

// Linear attention (Qwen3.5's gated delta net), as llama.cpp's build_layer_attn_linear builds it for one
// sequence. In place of keys and values the layer has two states that each run reads and writes:
// `conv_state`, the last ssm_d_conv - 1 inputs of a short convolution over the tokens, and `net_state`,
// the delta net's memory. Both must hold what the tokens before this run left (zeros at position 0).
// `conv_back` and `net_both` (with keep, for a run of two tokens or more; null otherwise): where the states
// before the run's last token go as well, and with `backs` 2 those before the last two (a run of three
// tokens or more). conv_back is like conv_state, with one row per token back; net_both is net_state and
// the same size again behind it for each token back ([size, 1, 1 + backs]), which takes the new state and
// the ones before the last tokens.
ggml_tensor * linear_attention(ggml_context * ctx, ggml_cgraph * gf, const hparams & hp, const layer & l,
        ggml_tensor * cur, ggml_tensor * conv_state, ggml_tensor * net_state, bool keep,
        ggml_tensor * conv_back = nullptr, ggml_tensor * net_both = nullptr, int backs = 1) {
    const int64_t n = cur->ne[1];
    const int64_t S = hp.ssm_d_state, Hk = hp.ssm_n_group, Hv = hp.ssm_dt_rank;
    const int64_t key = S * Hk, value = S * Hv, qkv_dim = 2 * key + value;
    const int64_t taps = hp.ssm_d_conv;

    ggml_tensor * qkv = nullptr, * z = nullptr;
    if (l.wqkv_z != nullptr) {
        ggml_tensor * qkvz = ggml_mul_mat(ctx, l.wqkv_z, cur);  // [qkv_dim + value, n]
        qkv = ggml_view_3d(ctx, qkvz, qkv_dim, n, 1, qkvz->nb[1], qkvz->nb[1] * n, 0);
        z   = ggml_view_2d(ctx, qkvz, value, n, qkvz->nb[1], ggml_row_size(qkvz->type, qkv_dim));
    } else {
        qkv = ggml_reshape_3d(ctx, ggml_mul_mat(ctx, l.wqkv, cur), qkv_dim, n, 1);
        z   = ggml_mul_mat(ctx, l.wqkv_gate, cur);
    }
    ggml_tensor * beta = nullptr, * alpha = nullptr;
    if (l.ssm_beta_alpha != nullptr) {
        ggml_tensor * ba = ggml_mul_mat(ctx, l.ssm_beta_alpha, cur);  // [2 Hv, n]
        beta  = ggml_view_4d(ctx, ba, 1, Hv, n, 1, ggml_element_size(ba), ba->nb[1], ba->nb[1] * n, 0);
        alpha = ggml_view_3d(ctx, ba, Hv, n, 1, ba->nb[1], ba->nb[1] * n, ggml_row_size(ba->type, Hv));
    } else {
        beta  = ggml_reshape_4d(ctx, ggml_mul_mat(ctx, l.ssm_beta, cur), 1, Hv, n, 1);
        alpha = ggml_reshape_3d(ctx, ggml_mul_mat(ctx, l.ssm_alpha, cur), Hv, n, 1);
    }
    beta = ggml_sigmoid(ctx, beta);
    ggml_tensor * gate = ggml_mul(ctx, ggml_softplus(ctx, ggml_add(ctx, alpha, l.ssm_dt)), l.ssm_a);
    gate = ggml_reshape_4d(ctx, gate, 1, Hv, n, 1);

    // the convolution reads the last taps - 1 inputs before this run, then this run's
    ggml_tensor * before = ggml_reshape_3d(ctx, conv_state, taps - 1, qkv_dim, 1);
    ggml_tensor * conv_in = ggml_concat(ctx, before, ggml_transpose(ctx, qkv), 0);  // [taps - 1 + n, qkv_dim, 1]
    ggml_tensor * last = ggml_view_3d(ctx, conv_in, taps - 1, qkv_dim, 1, conv_in->nb[1], conv_in->nb[2],
            ggml_row_size(conv_in->type, n));
    if (keep) {
        ggml_build_forward_expand(gf, ggml_cpy(ctx, last, ggml_view_2d(ctx, conv_state, (taps - 1) * qkv_dim, 1, conv_state->nb[1], 0)));
        for (int b = 1; conv_back != nullptr && b <= backs && n > b; b++) {
            ggml_tensor * before_last = ggml_view_3d(ctx, conv_in, taps - 1, qkv_dim, 1, conv_in->nb[1], conv_in->nb[2],
                    ggml_row_size(conv_in->type, n - b));
            ggml_build_forward_expand(gf, ggml_cpy(ctx, before_last,
                    ggml_view_2d(ctx, conv_back, (taps - 1) * qkv_dim, 1, conv_back->nb[1], (size_t) (b - 1) * conv_back->nb[1])));
        }
    }

    ggml_tensor * conv = ggml_silu(ctx, ggml_ssm_conv(ctx, conv_in, l.ssm_conv1d));  // [qkv_dim, n, 1]
    const size_t row = ggml_row_size(conv->type, qkv_dim);
    ggml_tensor * q = ggml_view_4d(ctx, conv, S, Hk, n, 1, ggml_row_size(conv->type, S), row, row * n, 0);
    ggml_tensor * k = ggml_view_4d(ctx, conv, S, Hk, n, 1, ggml_row_size(conv->type, S), row, row * n,
            key * ggml_element_size(conv));
    ggml_tensor * v = ggml_view_4d(ctx, conv, S, Hv, n, 1, ggml_row_size(conv->type, S), row, row * n,
            ggml_row_size(conv->type, 2 * key));
    const auto l2 = [&](ggml_tensor * x) {  // llama.cpp's build_gdn_l2_norm
        return ggml_scale(ctx, ggml_rms_norm(ctx, x, hp.norm_rms_eps / (float) S), 1.0f / sqrtf((float) S));
    };
    q = l2(q);
    k = l2(k);

    // The net reads a copy of the state, as in llama.cpp (which takes the state's row out of its cache):
    // the CUDA backend writes the new state straight into `net_state` in place of the copy below, and
    // would then read and write the same memory.
    // With net_both the op is asked for two or three states (its K): the new one, and behind it the one
    // before the last token (and the one before the last two). One copy takes them all; the CUDA backend
    // writes them to their place itself when the copy comes right after the op and has this shape
    // (ggml_cuda_try_gdn_cache_fusion).
    const bool both = keep && net_both != nullptr && n >= 2;
    const int64_t K = both ? std::min<int64_t>(n, 1 + backs) : 1;
    ggml_tensor * state = ggml_cont(ctx, ggml_reshape_4d(ctx, net_state, S, S, Hv, 1));
    ggml_tensor * net = ggml_gated_delta_net(ctx, q, k, v, gate, beta, state, K);  // the output, then the new state
    ggml_tensor * out = ggml_view_4d(ctx, net, S, Hv, n, 1, ggml_row_size(net->type, S), ggml_row_size(net->type, S * Hv),
            ggml_row_size(net->type, S * Hv * n), 0);
    ggml_tensor * new_state = ggml_view_4d(ctx, net, S, S, Hv, 1, ggml_row_size(net->type, S), ggml_row_size(net->type, S * S),
            ggml_row_size(net->type, S * S * Hv), ggml_row_size(net->type, S * Hv * n));
    if (both) {
        const size_t one = ggml_row_size(net->type, S * S * Hv);
        ggml_tensor * states = ggml_view_3d(ctx, net, S * S * Hv, 1, K, one, one, ggml_row_size(net->type, S * Hv * n));
        ggml_build_forward_expand(gf, ggml_cpy(ctx, states, ggml_view_3d(ctx, net_both, S * S * Hv, 1, K, one, one, 0)));
    } else if (keep) {
        ggml_build_forward_expand(gf, ggml_cpy(ctx, new_state, ggml_view_2d(ctx, net_state, S * S * Hv, 1, net_state->nb[1], 0)));
    }

    ggml_tensor * z4 = ggml_view_4d(ctx, z, S, Hv, n, 1, ggml_row_size(z->type, S), z->nb[1], z->nb[1] * n, 0);
    out = ggml_mul(ctx, rms_norm(ctx, out, l.ssm_norm, hp.norm_rms_eps), hp.gdn_sigmoid ? ggml_sigmoid(ctx, z4) : ggml_silu(ctx, z4));
    out = ggml_reshape_2d(ctx, out, value, n);
    return ggml_mul_mat(ctx, l.ssm_out, out);
}

// The feed-forward block of a model without experts: down(silu(gate x) * up x). Its three matrices are in
// the experts' fields (see layer).
ggml_tensor * ffn(ggml_context * ctx, const layer & l, ggml_tensor * cur) {
    ggml_tensor * up   = ggml_mul_mat(ctx, l.ffn_up_exps, cur);
    ggml_tensor * gate = ggml_mul_mat(ctx, l.ffn_gate_exps, cur);
    return ggml_mul_mat(ctx, l.ffn_down_exps, ggml_swiglu_split(ctx, gate, up));
}

// The mixture of experts: the router picks n_expert_used experts for each token, and their outputs are
// weighted and summed. The weights are the softmax of the picked router scores (gpt-oss), or the picked
// ones of the softmax over all experts, scaled to sum 1 (Qwen3: hp.gate_all).
const int64_t SPLIT_TOKENS = 4;  // the most tokens of one run whose experts in RAM the groups of processors compute

ggml_tensor * moe(ggml_context * ctx, ggml_cgraph * gf, const hparams & hp, const layer & l, ggml_tensor * cur) {
    if (hp.n_expert == 0) {
        return ffn(ctx, l, cur);
    }
    const int64_t n_embd = cur->ne[0], n_tokens = cur->ne[1];
    const int64_t n_used = hp.n_expert_used;
    ggml_tensor * inp = cur;

    ggml_tensor * logits = ggml_mul_mat(ctx, l.ffn_gate_inp, cur);  // [n_expert, n_tokens]
    if (l.ffn_gate_inp_b != nullptr) {
        logits = ggml_add(ctx, logits, l.ffn_gate_inp_b);
    }
    ggml_tensor * probs = hp.gate_all ? ggml_soft_max(ctx, logits) : logits;
    ggml_tensor * selected = ggml_argsort_top_k(ctx, probs, (int) n_used);  // [n_used, n_tokens]
    ggml_tensor * weights = ggml_get_rows(ctx, ggml_reshape_3d(ctx, probs, 1, hp.n_expert, n_tokens), selected);
    weights = ggml_reshape_2d(ctx, weights, n_used, n_tokens);
    if (hp.gate_all) {
        // as llama.cpp's build_moe_ffn with norm_w: the sum is kept away from 0 at the smallest 16-bit number
        ggml_tensor * sum = ggml_clamp(ctx, ggml_sum_rows(ctx, weights), 6.103515625e-5f, INFINITY);
        weights = ggml_div(ctx, weights, sum);
    } else {
        weights = ggml_soft_max(ctx, weights);
    }
    weights = ggml_reshape_3d(ctx, weights, 1, n_used, n_tokens);
    if (hp.expert_weights_scale != 0.0f && hp.expert_weights_scale != 1.0f) {
        weights = ggml_scale(ctx, weights, hp.expert_weights_scale);
    }
    ggml_build_forward_expand(gf, weights);
    ggml_build_forward_expand(gf, cur);

    cur = ggml_reshape_3d(ctx, cur, n_embd, 1, n_tokens);
    // A generated token whose experts are in RAM: on a PC with two processors each computes the rows that
    // lie in its own memory, when asked to (GPUE_SPLIT, see split.h). The numbers are the same.
    // (also the two or three tokens of a step with the draft block)
    const bool split = n_tokens <= SPLIT_TOKENS && split_on() && l.ffn_up_exps->data != nullptr && l.ffn_up_exps->buffer != nullptr &&
                       ggml_backend_buffer_is_host(l.ffn_up_exps->buffer);
    // ... and when the layer's device has the experts most tokens pick (layer::hot_slot), the device computes
    // the picked ones it has and the processors only the others. The card's tables are read at the
    // expert's place in them; an expert that is not there reads place 0 and counts 0.
    const bool hot = split && n_tokens == 1 && l.hot_up_exps != nullptr && !hp.swiglu_oai;
    ggml_tensor * misses = nullptr;
    // GPUE_EXPERT_FUSED=1 (an experiment): the experts in RAM of a generated token as one step on the
    // processors (both matrices, the activation, down, the weights and the sum), so that the token leaves
    // the device once for the layer and not once for up and gate and once more for down.
    static const bool fused_asked = getenv("GPUE_EXPERT_FUSED") != nullptr && atoi(getenv("GPUE_EXPERT_FUSED")) != 0;
    if (split && n_tokens == 1 && !hot && fused_asked && !hp.swiglu_oai && l.ffn_up_exps_b == nullptr && l.ffn_gate_exps_b == nullptr &&
        l.ffn_down_exps_b == nullptr) {
        static const std::vector<int32_t> none(1 << 16, -1);  // no expert is on a device
        ggml_tensor * out = expert_misses(ctx, l.ffn_up_exps, l.ffn_gate_exps, l.ffn_down_exps, cur, selected, weights, &none);
        if (l.ffn_up_shexp != nullptr) {
            ggml_tensor * shared = ggml_mul_mat(ctx, l.ffn_down_shexp,
                    ggml_swiglu_split(ctx, ggml_mul_mat(ctx, l.ffn_gate_shexp, inp), ggml_mul_mat(ctx, l.ffn_up_shexp, inp)));
            shared = ggml_mul(ctx, shared, ggml_sigmoid(ctx, ggml_mul_mat(ctx, l.ffn_gate_inp_shexp, inp)));
            return ggml_add(ctx, out, shared);
        }
        return out;
    }
    if (hot) {
        ggml_tensor * slots = hot_slots(ctx, selected, l.hot_slot.get());
        ggml_tensor * mask = hot_mask(ctx, selected, l.hot_slot.get());
        misses = expert_misses(ctx, l.ffn_up_exps, l.ffn_gate_exps, l.ffn_down_exps, cur, selected, weights, l.hot_slot.get());
        ggml_build_forward_expand(gf, slots);
        ggml_build_forward_expand(gf, mask);
        ggml_build_forward_expand(gf, misses);
        selected = slots;
        weights = ggml_mul(ctx, weights, mask);
    }
    auto mul_mat_id = [&](ggml_tensor * as, ggml_tensor * b) {
        if (hot) {
            return ggml_mul_mat_id(ctx, as == l.ffn_up_exps ? l.hot_up_exps : as == l.ffn_gate_exps ? l.hot_gate_exps : l.hot_down_exps,
                                   b, selected);
        }
        // (the least of the picks may be left out when asked to, split_tail_rank: not with biases, which
        // would give an expert that was left out a part in the sum)
        const bool may_skip = l.ffn_up_exps_b == nullptr && l.ffn_gate_exps_b == nullptr && l.ffn_down_exps_b == nullptr;
        return split ? split_mul_mat_id(ctx, as, b, selected, may_skip) : ggml_mul_mat_id(ctx, as, b, selected);
    };
    const auto add_id = [&](ggml_tensor * a, ggml_tensor * bias) {
        return bias ? ggml_add_id(ctx, a, bias, selected) : a;
    };
    ggml_tensor * up   = add_id(mul_mat_id(l.ffn_up_exps,   cur), l.ffn_up_exps_b);
    ggml_tensor * gate = add_id(mul_mat_id(l.ffn_gate_exps, cur), l.ffn_gate_exps_b);
    cur = hp.swiglu_oai ? ggml_swiglu_oai(ctx, gate, up, 1.702f, 7.0f) : ggml_swiglu_split(ctx, gate, up);
    ggml_tensor * experts = mul_mat_id(l.ffn_down_exps, cur);  // [n_embd, n_used, n_tokens]
    experts = add_id(experts, l.ffn_down_exps_b);
    experts = ggml_mul(ctx, experts, weights);
    ggml_build_forward_expand(gf, experts);

    ggml_tensor * out = nullptr;
    for (int64_t i = 0; i < n_used; i++) {
        ggml_tensor * one = ggml_view_2d(ctx, experts, n_embd, n_tokens, experts->nb[2], i * experts->nb[1]);
        ggml_build_forward_expand(gf, one);
        out = out ? ggml_add(ctx, out, one) : one;
        if (i > 0) {
            ggml_build_forward_expand(gf, out);
        }
    }
    if (misses != nullptr) {
        out = ggml_add(ctx, out, misses);
    }
    if (l.ffn_up_shexp != nullptr) {
        // qwen35moe: the block every token passes, scaled by its own gate (one number for each token)
        ggml_tensor * shared = ggml_mul_mat(ctx, l.ffn_down_shexp,
                ggml_swiglu_split(ctx, ggml_mul_mat(ctx, l.ffn_gate_shexp, inp), ggml_mul_mat(ctx, l.ffn_up_shexp, inp)));
        shared = ggml_mul(ctx, shared, ggml_sigmoid(ctx, ggml_mul_mat(ctx, l.ffn_gate_inp_shexp, inp)));
        return ggml_add(ctx, out, shared);
    }
    return n_used == 1 ? ggml_cont(ctx, out) : out;
}

// The rows of the n-gram table that tokens [first, first + n) of `all` read (qwen4exp's PLE), as llama.cpp
// computes them: for each n-gram size from 2 on, the token and the n - 1 before it are multiplied by fixed
// numbers and xor-ed, and each head of that size takes the remainder by its row count. A token at or
// before an end-of-sequence token, or before the start, counts as that token.
std::vector<int32_t> ple_rows(const hparams & hp, const int32_t * all, int64_t first, int64_t n) {
    std::vector<int32_t> rows((size_t) (hp.ple_heads * n));
    std::vector<int64_t> ctx((size_t) hp.ple_ngram);
    for (int64_t i = 0; i < n; i++) {
        const int64_t at = first + i;
        ctx[0] = all[at];
        bool cut = false;
        for (int64_t s = 1; s < hp.ple_ngram; s++) {
            const int64_t t = cut || at - s < 0 ? -1 : all[at - s];
            cut = cut || t < 0 || t == hp.ple_eos;
            ctx[s] = cut ? hp.ple_eos : t;
        }
        for (int64_t g = 2; g <= hp.ple_ngram; g++) {
            uint64_t mixed = (uint64_t) ctx[0] * hp.ple_multipliers[0];
            for (int64_t j = 1; j < g; j++) {
                mixed ^= (uint64_t) ctx[j] * hp.ple_multipliers[j];
            }
            for (int64_t k = 0; k < hp.ple_per_ngram; k++) {
                const int64_t h = (g - 2) * hp.ple_per_ngram + k;
                rows[i * hp.ple_heads + h] = (int32_t) (mixed % hp.ple_vocab[h] + hp.ple_offsets[h]);
            }
        }
    }
    return rows;
}

// The n-gram embedding added to the residual streams `hidden` [n_embd, n_hc, n], as llama.cpp's build_ple.
// `rows`: see ple_rows. `history` holds the convolution's last inputs before this run ([history tokens x
// channels], zeros at position 0) and takes this run's when `keep`.
ggml_tensor * ple(ggml_context * ctx, ggml_cgraph * gf, const hparams & hp, const layer & l, ggml_tensor * hidden,
        ggml_tensor * rows, ggml_tensor * history, bool keep, ggml_tensor * history_back = nullptr, int backs = 1) {
    const int64_t hc = hp.n_hc, n_embd = hp.n_embd, hc_dim = hp.n_act(), n = hidden->ne[2];
    ggml_tensor * emb = ggml_get_rows(ctx, l.ple_table, rows);
    emb = ggml_reshape_2d(ctx, emb, (int64_t) hp.ple_head_dim * hp.ple_heads, n);
    ggml_tensor * key   = ggml_mul_mat(ctx, l.ple_key, emb);
    ggml_tensor * value = ggml_mul_mat(ctx, l.ple_value, emb);
    const auto grouped_norm = [&](ggml_tensor * x, ggml_tensor * w) {
        return ggml_mul(ctx, ggml_rms_norm(ctx, ggml_reshape_3d(ctx, x, n_embd, hc, n), hp.norm_rms_eps), w);
    };
    key = grouped_norm(key, l.ple_norm_key);
    ggml_tensor * query = grouped_norm(hidden, l.ple_norm_query);

    // for each stream the dot product, then a signed square root before the sigmoid
    ggml_tensor * s = ggml_scale(ctx, ggml_sum_rows(ctx, ggml_mul(ctx, key, query)), 1.0f / sqrtf((float) n_embd));
    ggml_tensor * mag  = ggml_sqrt(ctx, ggml_clamp(ctx, ggml_abs(ctx, s), 1e-6f, INFINITY));
    ggml_tensor * gate = ggml_sigmoid(ctx, ggml_mul(ctx, ggml_sgn(ctx, s), mag));

    ggml_tensor * v3 = ggml_repeat_4d(ctx, ggml_reshape_3d(ctx, value, n_embd, 1, n), n_embd, hc, n, 1);
    ggml_tensor * gated = ggml_mul(ctx, v3, gate);
    ggml_tensor * normalized = grouped_norm(ggml_reshape_2d(ctx, gated, hc_dim, n), l.ple_norm_conv);
    normalized = ggml_reshape_3d(ctx, normalized, hc_dim, n, 1);

    // a convolution over the last tokens, for each channel alone, dilated by the n-gram size: a sum of shifted copies
    const int64_t kern = hp.ple_kernel, dil = hp.ple_ngram, hist = hp.ple_history();
    ggml_tensor * before = ggml_reshape_3d(ctx, history, hist, hc_dim, 1);
    ggml_tensor * padded = ggml_concat(ctx, before, ggml_transpose(ctx, normalized), 0);  // [hist + n, hc_dim, 1]
    if (keep) {
        ggml_tensor * last = ggml_view_3d(ctx, padded, hist, hc_dim, 1, padded->nb[1], padded->nb[2], ggml_row_size(padded->type, n));
        ggml_build_forward_expand(gf, ggml_cpy(ctx, last, ggml_view_2d(ctx, history, hist * hc_dim, 1, history->nb[1], 0)));
        for (int b = 1; history_back != nullptr && b <= backs && n > b; b++) {
            // (the same without the run's last token, or last two; history_back: one row for each)
            ggml_tensor * before_last = ggml_view_3d(ctx, padded, hist, hc_dim, 1, padded->nb[1], padded->nb[2],
                    ggml_row_size(padded->type, n - b));
            ggml_build_forward_expand(gf, ggml_cpy(ctx, before_last,
                    ggml_view_2d(ctx, history_back, hist * hc_dim, 1, history_back->nb[1], (size_t) (b - 1) * history_back->nb[1])));
        }
    }
    ggml_tensor * conv = nullptr;
    for (int64_t k = 0; k < kern; k++) {
        const int64_t start = hist - (kern - 1 - k) * dil;
        ggml_tensor * shifted = ggml_cont(ctx, ggml_transpose(ctx,
                ggml_view_3d(ctx, padded, n, hc_dim, 1, padded->nb[1], padded->nb[2], ggml_row_size(padded->type, start))));
        ggml_tensor * wk = ggml_cont(ctx, ggml_view_2d(ctx, l.ple_conv1d, 1, hc_dim, l.ple_conv1d->nb[1], k * l.ple_conv1d->nb[0]));
        wk = ggml_reshape_1d(ctx, wk, hc_dim);
        if (wk->type != GGML_TYPE_F32) {
            wk = ggml_cast(ctx, wk, GGML_TYPE_F32);
        }
        ggml_tensor * term = ggml_mul(ctx, shifted, wk);
        conv = conv ? ggml_add(ctx, conv, term) : term;
    }
    conv = ggml_reshape_3d(ctx, ggml_cont(ctx, ggml_silu(ctx, conv)), n_embd, hc, n);
    return ggml_add(ctx, hidden, ggml_add(ctx, gated, conv));
}

// Hyper-connections (qwen4exp), as llama.cpp's build_hc_mix and build_hc_combine. `x` is the residual streams [n_embd, n_hc, n_tokens]. The mixer norms each stream, a small
// two-step network gives a gate for every number of every stream, and the gated streams' mean is the
// block's input [n_embd, n_tokens]. `inject` ([n_hc, n_tokens], null for the mixer before the output
// matrix) says how much of the block's output each stream then takes.
struct hc_mixed {
    ggml_tensor * cur    = nullptr;
    ggml_tensor * inject = nullptr;
};

// GPUE_HC_SPLIT=1: the mixers as single operations, as this file had them before (to compare; llama.cpp
// uses the fused ones wherever the backend has them, and on a card their rounding is not the same).
static bool hc_fused() {
    static const bool on = getenv("GPUE_HC_SPLIT") == nullptr;
    return on;
}

hc_mixed hc_mix(ggml_context * ctx, const hparams & hp, ggml_tensor * x, ggml_tensor * w_norm, ggml_tensor * w_down,
        ggml_tensor * w_up, ggml_tensor * w_inject, ggml_tensor * w_down_inject, bool in_layer = true, int trace_il = -1) {
    const int64_t hc = hp.n_hc, n_embd = hp.n_embd, nt = x->ne[2];
    ggml_tensor * xn = ggml_mul(ctx, ggml_rms_norm(ctx, x, hp.norm_rms_eps), w_norm);
    xn = ggml_reshape_2d(ctx, xn, n_embd * hc, nt);
    if (trace_il >= 0) trace_name(xn, "hc_norm", trace_il);

    hc_mixed out;
    ggml_tensor * lo = nullptr;
    if (w_down_inject != nullptr) {
        const int64_t n_lo = w_down_inject->ne[1] - hc;
        ggml_tensor * both = ggml_scale(ctx, ggml_mul_mat(ctx, w_down_inject, xn), 1.0f / (float) hc);
        lo         = ggml_view_2d(ctx, both, n_lo, nt, both->nb[1], 0);
        out.inject = ggml_view_2d(ctx, both, hc, nt, both->nb[1], ggml_row_size(both->type, n_lo));
    } else {
        lo = ggml_scale(ctx, ggml_mul_mat(ctx, w_down, xn), 1.0f / (float) hc);
    }
    ggml_tensor * gate = ggml_mul_mat(ctx, w_up, ggml_silu(ctx, lo));
    if (trace_il >= 0) trace_name(gate, "hc_gate", trace_il);
    if (in_layer && hc_fused()) {
        // the sigmoid gate and the mean over the streams in one operation (llama.cpp does the same in the
        // layers, not before the output matrix)
        out.cur = ggml_dsv4_hc_pre_gated(ctx, ggml_reshape_3d(ctx, xn, n_embd, hc, nt), ggml_reshape_3d(ctx, gate, n_embd, hc, nt),
                1.0f / (float) hc);
    } else {
        ggml_tensor * gated = ggml_reshape_3d(ctx, ggml_mul(ctx, xn, ggml_sigmoid(ctx, gate)), n_embd, hc, nt);
        const size_t stream = ggml_row_size(gated->type, n_embd);
        ggml_tensor * mixed = ggml_cont(ctx, ggml_view_2d(ctx, gated, n_embd, nt, stream * hc, 0));
        for (int64_t c = 1; c < hc; c++) {
            mixed = ggml_add(ctx, mixed, ggml_view_2d(ctx, gated, n_embd, nt, stream * hc, stream * c));
        }
        out.cur = ggml_scale(ctx, mixed, 1.0f / (float) hc);
    }
    if (w_down_inject == nullptr && w_inject != nullptr) {
        out.inject = ggml_scale(ctx, ggml_mul_mat(ctx, w_inject, xn), 1.0f / (float) hc);
    }
    if (trace_il >= 0) {
        trace_name(out.cur, "hc_mixed", trace_il);
        if (out.inject != nullptr) trace_name(out.inject, "hc_inject", trace_il);
    }
    return out;
}

// every stream adds the block's output, scaled by twice the sigmoid of its inject value (1 at zero)
ggml_tensor * hc_combine(ggml_context * ctx, const hparams & hp, ggml_tensor * residual, ggml_tensor * block_out, ggml_tensor * inject) {
    const int64_t hc = hp.n_hc, nt = residual->ne[2];
    if (hc_fused()) {
        return ggml_dsv4_hc_post(ctx, block_out, residual, ggml_scale(ctx, ggml_sigmoid(ctx, inject), 2.0f), nullptr);
    }
    ggml_tensor * w = ggml_reshape_3d(ctx, ggml_scale(ctx, ggml_sigmoid(ctx, inject), 2.0f), 1, hc, nt);
    ggml_tensor * b = ggml_repeat_4d(ctx, ggml_reshape_3d(ctx, block_out, hp.n_embd, 1, nt), hp.n_embd, hc, nt, 1);
    return ggml_add(ctx, residual, ggml_mul(ctx, b, w));
}

// Builds layers [l0, l1) of the model. With `embd` the range starts from the token ids, otherwise from
// the activations of the layer before (in.act); with `head` it ends with the output norm and matrix,
// otherwise with the activations of its last layer.
// With last_only, the model's last layer keeps the last token alone: the other tokens skip its experts
// and the output matrix, as in llama.cpp when only the last token's logits are asked for.
ggml_tensor * build_range(ggml_context * ctx, ggml_cgraph * gf, const model & m, int64_t n_tokens, graph_inputs & in,
        const kv_view & kv, bool last_only, int l0, int l1, bool embd, bool head, const layer * swapped = nullptr) {
    const hparams & hp = m.hp;
    const int64_t n_keys = kv.kept ? kv.kept->n_keys : keys_of(hp, kv, n_tokens);

    ggml_tensor * inpL = nullptr;
    if (embd) {
        in.tokens = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, n_tokens);
        ggml_set_input(in.tokens);
        inpL = ggml_get_rows(ctx, m.tok_embd, in.tokens);
    } else {
        in.act = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, hp.n_act(), n_tokens);
        ggml_set_input(in.act);
        inpL = in.act;
    }
    if (l1 > l0 && kv.kept == nullptr) {
        in.pos       = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, n_tokens * hp.n_pos);
        ggml_set_input(in.pos);
        in.mask_full = kv.mask_full;
        in.mask_swa  = kv.mask_swa;
        if (in.mask_full == nullptr) {
            in.mask_full = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_keys, n_tokens);
            ggml_set_input(in.mask_full);
        }
        if (in.mask_swa == nullptr) {
            in.mask_swa = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_keys, n_tokens);
            ggml_set_input(in.mask_swa);
        }
    }

    // qwen4exp: the residual is n_hc streams, at first n_hc copies of the embedding
    const bool hyper = hp.n_hc > 0;
    int64_t n_res = n_tokens;  // tokens the residual has (1 after the last layer's attention with last_only)
    if (hyper) {
        inpL = embd ? ggml_repeat_4d(ctx, ggml_reshape_3d(ctx, inpL, hp.n_embd, 1, n_tokens), hp.n_embd, hp.n_hc, n_tokens, 1)
                    : ggml_reshape_3d(ctx, inpL, hp.n_embd, hp.n_hc, n_tokens);
        if (embd) {
            ggml_build_forward_expand(gf, inpL);
        }
    }

    ggml_tensor * mask16_full = nullptr, * mask16_swa = nullptr;
    for (int il = l0; il < l1; il++) {
        // swapped: the layers from l0 on with some of their weights elsewhere (one layer, or the whole range)
        const layer & l = swapped ? swapped[il - l0] : m.layers[il];

        // a recurrent layer's states (the layer with the n-gram embedding keeps one more behind its first)
        ggml_tensor * conv_state = nullptr, * net_state = nullptr, * ple_state = nullptr;
        ggml_tensor * conv_back = nullptr, * net_both = nullptr, * ple_back = nullptr;
        bool keep = false;
        int backs = 0;
        if (hp.recr(il)) {
            conv_state = kv.k ? (*kv.k)[il] : nullptr;
            net_state  = kv.v ? (*kv.v)[il] : nullptr;
            keep = conv_state != nullptr;
            if (keep) {
                // each kept state has a second row, for the state one token back, and may have a third
                // for the state two tokens back (see alloc_kv)
                ggml_tensor * convs = conv_state, * nets = net_state;
                const size_t conv_row = ggml_row_size(convs->type, hp.conv_state_size(il));
                conv_state = ggml_view_2d(ctx, convs, hp.conv_state_size(il), 1, conv_row, 0);
                net_state  = ggml_view_2d(ctx, nets, hp.net_state_size(), 1, ggml_row_size(nets->type, hp.net_state_size()), 0);
                if (kv.back && n_tokens >= 2) {
                    backs     = (int) std::min<int64_t>(n_tokens, convs->ne[1]) - 1;
                    conv_back = ggml_view_2d(ctx, convs, hp.conv_state_size(il), backs, conv_row, conv_row);
                    net_both  = nets;
                }
            }
            if (!keep) {
                conv_state = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, hp.conv_state_size(il), 1);
                net_state  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, hp.net_state_size(), 1);
                ggml_set_input(conv_state);
                ggml_set_input(net_state);
                in.zeros.push_back(conv_state);
                in.zeros.push_back(net_state);
            }
            if (il == hp.ple_layer) {
                ple_state  = ggml_view_2d(ctx, conv_state, hp.ple_history() * hp.n_act(), 1, conv_state->nb[1],
                        ggml_row_size(conv_state->type, hp.conv_state_size()));
                if (conv_back != nullptr) {
                    ple_back  = ggml_view_2d(ctx, conv_back, hp.ple_history() * hp.n_act(), backs, conv_back->nb[1],
                            ggml_row_size(conv_back->type, hp.conv_state_size()));
                    conv_back = ggml_view_2d(ctx, conv_back, hp.conv_state_size(), backs, conv_back->nb[1], 0);
                }
                conv_state = ggml_view_2d(ctx, conv_state, hp.conv_state_size(), 1, conv_state->nb[1], 0);
            }
        }
        if (il == hp.ple_layer) {
            in.ple_rows = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, (int64_t) hp.ple_heads * n_tokens);
            ggml_set_input(in.ple_rows);
            inpL = ple(ctx, gf, hp, l, inpL, in.ple_rows, ple_state, keep, ple_back, backs);
            trace_name(inpL, "ple_out", il);
        }

        hc_mixed mix;
        if (hyper) {
            mix = hc_mix(ctx, hp, inpL, l.hc_attn_norm, l.hc_attn_down, l.hc_attn_up, l.hc_attn_inject, l.hc_attn_down_inject, true, il);
        }
        ggml_tensor * cur = hyper ? mix.cur : rms_norm(ctx, inpL, l.attn_norm, hp.norm_rms_eps);
        if (hp.recr(il)) {
            ggml_build_forward_expand(gf, cur);
            cur = linear_attention(ctx, gf, hp, l, cur, conv_state, net_state, keep, conv_back, net_both, backs);
            trace_name(cur, "linear_attn_out", il);
        } else if (hp.qsa_ratio > 0) {
            // the attention over selected blocks: the mask comes from the indexer
            ggml_build_forward_expand(gf, cur);
            ggml_tensor * pos  = kv.kept ? kv.kept->pos[il] : in.pos;
            ggml_tensor * rows = kv.kept ? kv.kept->rows[il] : nullptr;
            ggml_tensor * mask = qsa_mask(ctx, gf, hp, l, cur, pos, in, kv.x ? (*kv.x)[il] : nullptr, kv.n_past, n_keys, rows);
            if (kv.flash) {
                mask = ggml_cast(ctx, mask, GGML_TYPE_F16);
            }
            ggml_build_forward_expand(gf, mask);
            cur = attention(ctx, gf, hp, l, cur, pos, mask, kv.k ? (*kv.k)[il] : nullptr, kv.v ? (*kv.v)[il] : nullptr, kv.n_past,
                    n_keys, kv.flash, rows);
        } else if (kv.kept != nullptr) {
            cur = attention(ctx, gf, hp, l, cur, kv.kept->pos[il], kv.kept->mask[il], (*kv.k)[il], (*kv.v)[il], kv.n_past, n_keys,
                    kv.flash, kv.kept->rows[il]);
        } else {
            // with flash attention the mask is read in 16-bit: cast once for all layers of a kind, not per layer
            ggml_tensor *& mask16 = hp.is_swa[il] ? mask16_swa : mask16_full;
            if (kv.flash && mask16 == nullptr) {
                ggml_tensor * mask = hp.is_swa[il] ? in.mask_swa : in.mask_full;
                mask16 = mask->type == GGML_TYPE_F16 ? mask : ggml_cast(ctx, mask, GGML_TYPE_F16);
            }
            cur = attention(ctx, gf, hp, l, cur, in.pos, kv.flash ? mask16 : hp.is_swa[il] ? in.mask_swa : in.mask_full,
                    kv.k ? (*kv.k)[il] : nullptr, kv.v ? (*kv.v)[il] : nullptr, kv.n_past, n_keys, kv.flash);
        }
        if (last_only && il == hp.n_layer - 1 && n_tokens > 1 && !(in.want_h && head && hyper)) {
            cur  = ggml_view_2d(ctx, cur,  hp.n_embd, 1, cur->nb[1],  (n_tokens - 1) * cur->nb[1]);
            if (hyper) {
                mix.inject = ggml_view_2d(ctx, mix.inject, hp.n_hc, 1, mix.inject->nb[1], (n_tokens - 1) * mix.inject->nb[1]);
                inpL = ggml_view_3d(ctx, inpL, hp.n_embd, hp.n_hc, 1, inpL->nb[1], inpL->nb[2], (n_tokens - 1) * inpL->nb[2]);
            } else {
                inpL = ggml_view_2d(ctx, inpL, hp.n_embd, 1, inpL->nb[1], (n_tokens - 1) * inpL->nb[1]);
            }
            n_res = 1;
        }
        if (hyper) {
            inpL = hc_combine(ctx, hp, inpL, cur, mix.inject);
            trace_name(inpL, "hc_combine", il);
            mix = hc_mix(ctx, hp, inpL, l.hc_ffn_norm, l.hc_ffn_down, l.hc_ffn_up, l.hc_ffn_inject, l.hc_ffn_down_inject);
            cur = moe(ctx, gf, hp, l, mix.cur);
            trace_name(cur, "ffn_out", il);
            inpL = hc_combine(ctx, hp, inpL, cur, mix.inject);
            trace_name(inpL, "l_last", il);
            continue;
        }
        ggml_tensor * ffn_inp = ggml_add(ctx, cur, inpL);

        cur = rms_norm(ctx, ffn_inp, l.attn_post_norm, hp.norm_rms_eps);
        cur = moe(ctx, gf, hp, l, cur);
        trace_name(cur, "ffn_out", il);
        inpL = ggml_add(ctx, cur, ffn_inp);
        trace_name(inpL, "l_out", il);
    }

    ggml_tensor * cur = inpL;
    if (in.want_h && head && hyper) {
        in.h_out = ggml_cont_2d(ctx, cur, hp.n_act(), n_tokens);
        ggml_set_output(in.h_out);
        ggml_build_forward_expand(gf, in.h_out);
        if (last_only && n_tokens > 1) {
            cur = ggml_view_3d(ctx, cur, hp.n_embd, hp.n_hc, 1, cur->nb[1], cur->nb[2], (n_tokens - 1) * cur->nb[2]);
        }
    }
    if (head && hyper) {
        // the mixer before the output matrix is the output norm: there is no other
        cur = hc_mix(ctx, hp, cur, m.hc_head_norm, m.hc_head_down, m.hc_head_up, nullptr, nullptr, false).cur;
        cur = ggml_mul_mat(ctx, m.output, cur);
    } else if (hyper) {
        cur = ggml_cont_2d(ctx, cur, hp.n_act(), n_res);
    } else if (head) {
        cur = rms_norm(ctx, cur, m.output_norm, hp.norm_rms_eps);
        cur = ggml_mul_mat(ctx, m.output, cur);  // [n_vocab, n_tokens]
    } else if (l1 == l0) {
        cur = ggml_cont(ctx, cur);  // a stage with nothing to do still hands a tensor of its own on
    }
    ggml_set_output(cur);
    ggml_build_forward_expand(gf, cur);
    return cur;
}

// What a token may look at. mask[key + query * n_keys]: token n_past + query looks at itself and at
// earlier tokens, a sliding-window layer only at the last n_swa of them (llama.cpp: masked when
// query - key >= n_swa).
// The attention mask for n_tokens queries at n_past over n_keys keys (at least n_past + n_tokens; the
// ones after the last token are never looked at): 0 where a query may look, -inf elsewhere. swa: only
// the last n_swa keys. Every layer of one kind uses the same mask for a chunk, so the last ones made
// are kept (making 4096 x 4096 of them for each layer took most of a stage's time).
std::shared_ptr<const std::vector<float>> attention_mask(const hparams & hp, int64_t n_past, int64_t n_tokens, int64_t n_keys,
        bool swa) {
    struct entry {
        int64_t n_past = -1, n_tokens = -1, n_keys = -1;
        int32_t n_swa = -1;
        bool    swa = false;
        std::shared_ptr<const std::vector<float>> mask;
    };
    static std::mutex mutex;
    static entry kept[4];
    static int next = 0;
    std::lock_guard<std::mutex> lock(mutex);
    for (const entry & e : kept) {
        if (e.mask && e.n_past == n_past && e.n_tokens == n_tokens && e.n_keys == n_keys && e.swa == swa &&
                e.n_swa == (int32_t) hp.n_swa) {
            return e.mask;
        }
    }
    const float ninf = -std::numeric_limits<float>::infinity();
    auto mask = std::make_shared<std::vector<float>>((size_t) (n_keys * n_tokens));
    float * out = mask->data();
    for (int64_t i = 0; i < n_tokens; i++) {
        const int64_t query = n_past + i;
        const int64_t first = swa ? std::max<int64_t>(0, query - (int64_t) hp.n_swa + 1) : 0;
        float * row = out + i * n_keys;
        for (int64_t key = 0; key < n_keys; key++) {
            row[key] = key >= first && key <= query ? 0.0f : ninf;
        }
    }
    entry & e = kept[next++ % 4];
    e.n_past = n_past; e.n_tokens = n_tokens; e.n_keys = n_keys; e.n_swa = (int32_t) hp.n_swa; e.swa = swa; e.mask = mask;
    return mask;
}

size_t graph_max_nodes(const hparams & hp) {
    return 1024 + (size_t) hp.n_layer * (96 + 4 * (size_t) hp.n_expert_used);
}

void check_tokens(const hparams & hp, const std::vector<int32_t> & tokens) {
    for (int32_t t : tokens) {
        if (t < 0 || t >= hp.n_vocab) {
            throw std::runtime_error("gpue: token id out of range");
        }
    }
}

// Page-locked host memory of a device that the inputs and outputs of a run pass through: on the
// development PC a copy between ordinary memory and a card ran at 0.1 to 0.25 GB/s, through page-locked
// memory at 3 GB/s. Grows on demand; used by one thread.
struct pinned_io {
    ggml_backend_buffer_type_t host = nullptr;  // null: no such memory, copy directly
    ggml_backend_buffer_t      buf  = nullptr;
    size_t                     size = 0;

    std::vector<char>          plain;           // GPUE_STAGE_IO=1: stage through ordinary memory (to test the path)

    char * room(size_t n) {
        if (host == nullptr) {
            static const bool forced = getenv("GPUE_STAGE_IO") != nullptr;
            if (!forced) {
                return nullptr;
            }
            if (plain.size() < n) plain.resize(n);
            return plain.data();
        }
        if (n > size) {
            if (buf) ggml_backend_buffer_free(buf);
            buf = ggml_backend_buft_alloc_buffer(host, n);
            size = buf ? n : 0;
        }
        return buf ? (char *) ggml_backend_buffer_get_base(buf) : nullptr;
    }
    static size_t min_bytes() {
        static const size_t n = getenv("GPUE_STAGE_IO") ? 1 : (1u << 20);  // small copies go directly
        return n;
    }
    void set(ggml_tensor * t, const void * data) {
        const size_t n = ggml_nbytes(t);
        char * staged = n >= min_bytes() ? room(n) : nullptr;
        if (staged) {
            memcpy(staged, data, n);
            data = staged;
        }
        ggml_backend_tensor_set(t, data, 0, n);
    }
    void get(const ggml_tensor * t, void * data, size_t n) {
        char * staged = n >= min_bytes() ? room(n) : nullptr;
        ggml_backend_tensor_get(t, staged ? staged : data, 0, n);
        if (staged) {
            memcpy(data, staged, n);
        }
    }
    void release() {
        if (buf) ggml_backend_buffer_free(buf);
        buf = nullptr;
        size = 0;
    }
};

struct lap {
    std::chrono::steady_clock::time_point t = std::chrono::steady_clock::now();
    void to(std::atomic<int64_t> & sum) {
        const auto now = std::chrono::steady_clock::now();
        sum += std::chrono::duration_cast<std::chrono::nanoseconds>(now - t).count();
        t = now;
    }
};

// Fills a mask that sits on a device: t is [n_keys, n_tokens] in 32-bit or 16-bit, for queries at n_past.
// Written a few rows at a time through a small buffer: a second copy of a whole mask in host memory
// (64 MB and more) took seconds to get when the PC's RAM was nearly full.
void upload_mask(ggml_tensor * t, pinned_io & io, std::vector<char> & scratch, const hparams & hp, int64_t n_past, bool swa) {
    const bool    f16      = t->type == GGML_TYPE_F16;
    const int64_t n_keys   = t->ne[0], n_tokens = t->ne[1];
    const size_t  cell     = ggml_type_size(t->type);
    const int64_t rows     = std::min(n_tokens, std::max<int64_t>(1, (int64_t) (4u << 20) / (n_keys * (int64_t) cell)));
    const size_t  bytes    = (size_t) (rows * n_keys) * cell;
    char * staged = bytes >= pinned_io::min_bytes() ? io.room(bytes) : nullptr;
    if (staged == nullptr) {
        if (scratch.size() < bytes) scratch.resize(bytes);
        staged = scratch.data();
    }
    const float       ninf   = -std::numeric_limits<float>::infinity();
    const ggml_fp16_t open16 = ggml_fp32_to_fp16(0.0f), shut16 = ggml_fp32_to_fp16(ninf);
    for (int64_t i0 = 0; i0 < n_tokens; i0 += rows) {
        const int64_t n = std::min(rows, n_tokens - i0);
        for (int64_t i = 0; i < n; i++) {
            const int64_t query = n_past + i0 + i;
            const int64_t first = swa ? std::max<int64_t>(0, query - (int64_t) hp.n_swa + 1) : 0;
            if (f16) {
                ggml_fp16_t * row = (ggml_fp16_t *) staged + i * n_keys;
                for (int64_t key = 0; key < n_keys; key++) {
                    row[key] = key >= first && key <= query ? open16 : shut16;
                }
            } else {
                float * row = (float *) staged + i * n_keys;
                for (int64_t key = 0; key < n_keys; key++) {
                    row[key] = key >= first && key <= query ? 0.0f : ninf;
                }
            }
        }
        ggml_backend_tensor_set(t, staged, (size_t) (i0 * n_keys) * cell, (size_t) (n * n_keys) * cell);
    }
}

namespace {
std::atomic<bool> profiling{false};
std::mutex        profile_mutex;
struct profile_row {
    int64_t ns = 0, runs = 0, bytes = 0;  // bytes: of the weights a matrix product read (0 for the rest)
};
std::map<std::string, profile_row> profile;  // by kind of operation
thread_local int64_t profile_t0 = 0;
bool op_profile_on() { return profiling.load(); }
static ggml_backend_sched_eval_callback eval_callback() {
    return trace_on() ? trace_node : op_profile_on() ? op_profile_node : nullptr;
}
int64_t profile_now() {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch()).count();
}
}  // namespace

// One piece of work: layers [l0, l1) for n tokens at positions kv.n_past.. . The input is the token ids
// (embd) or the activations of the layer before; the result is the logits (head) or the activations.
struct range {
    int  l0 = 0, l1 = 0;
    bool embd = true, head = true;
};

// Runs one piece of work. With probe_tokens the work is not done: the graph for that many tokens is built
// and given its memory, nothing more (no_room is thrown when a device has no room for it), and the
// memory stays with the scheduler, so a graph that needs no more finds it there.
// `recycle`: a vector whose memory the result may take; it may be `act` itself,
// which has gone to the device by then. The activations of a 4096-token chunk are 47 MB, and a new
// vector for the result of every stage means that many pages asked of the system and given back, stage
// after stage.
std::vector<float> run(const model & m, ggml_backend_sched_t sched, const std::vector<int32_t> & tokens,
        const std::vector<float> & act, const kv_view & kv, bool last_only, const range & r, const layer * swapped = nullptr,
        pinned_io * io = nullptr, std::vector<float> * recycle = nullptr, std::vector<float> * hidden = nullptr,
        int64_t probe_tokens = 0) {
    pinned_io direct;
    if (io == nullptr) {
        io = &direct;
    }
    const hparams & hp = m.hp;
    const int64_t n_tokens = probe_tokens > 0 ? probe_tokens
                           : r.embd ? (int64_t) tokens.size() : (int64_t) (act.size() / hp.n_act());
    const size_t max_nodes = graph_max_nodes(hp);
    const size_t meta_size = ggml_tensor_overhead() * max_nodes + ggml_graph_overhead_custom(max_nodes, false);
    lap clock;
    // kept from run to run: a fresh zero-filled buffer of this size for every stage of every token took
    // more time than the handover between the stages (ggml sets up what it uses of it)
    thread_local std::vector<uint8_t> meta;
    if (meta.size() < meta_size) {
        meta.resize(meta_size);
    }
    ggml_init_params ip = { meta_size, meta.data(), /*.no_alloc =*/ true };
    ggml_context * ctx = ggml_init(ip);
    std::vector<float> out;
    try {
        ggml_cgraph * gf = ggml_new_graph_custom(ctx, max_nodes, false);
        graph_inputs in;
        in.want_h = hidden != nullptr && r.head;  // (what the draft block reads, see graph_inputs)
        ggml_tensor * result = build_range(ctx, gf, m, n_tokens, in, kv, last_only, r.l0, r.l1, r.embd, r.head, swapped);

        clock.to(run_time_totals().build_ns);
        ggml_backend_sched_reset(sched);
        if (!give_memory(sched, gf, "graph", n_tokens, keys_of(hp, kv, n_tokens), "GPUE_TEST_GRAPH_CELLS")) {
            throw no_room("gpue: cannot allocate the graph");
        }
        clock.to(run_time_totals().alloc_ns);
        if (probe_tokens > 0) {
            ggml_free(ctx);
            return out;
        }
        if (in.tokens) {
            ggml_backend_tensor_set(in.tokens, tokens.data(), 0, ggml_nbytes(in.tokens));
        }
        if (in.act) {
            io->set(in.act, act.data());
        }
        if (in.ple_rows && in.ple_rows->buffer) {
            const std::vector<int32_t> rows = kv.seen ? ple_rows(hp, kv.seen->data(), kv.n_past, n_tokens)
                                                      : ple_rows(hp, tokens.data(), 0, n_tokens);
            ggml_backend_tensor_set(in.ple_rows, rows.data(), 0, ggml_nbytes(in.ple_rows));
        }
        if (in.qsa_blocks) {
            const qsa_host h = qsa_inputs(hp, kv.n_past, n_tokens, keys_of(hp, kv, n_tokens));
            if (in.qsa_blocks->buffer) ggml_backend_tensor_set(in.qsa_blocks, h.blocks.data(), 0, h.blocks.size() * sizeof(float));
            if (in.qsa_tail->buffer)   ggml_backend_tensor_set(in.qsa_tail, h.tail.data(), 0, ggml_nbytes(in.qsa_tail));
            if (in.qsa_pos->buffer)    ggml_backend_tensor_set(in.qsa_pos, h.pos.data(), 0, h.pos.size() * sizeof(int32_t));
        }
        clock.to(run_time_totals().input_ns);
        for (ggml_tensor * t : in.zeros) {
            if (t->buffer) ggml_backend_tensor_memset(t, 0, 0, ggml_nbytes(t));
        }
        if (in.pos) {
            // (a stage whose layers are all recurrent uses neither the positions nor a mask: no memory then)
            const std::vector<int32_t> pos = positions(hp, kv.n_past, n_tokens);
            if (in.pos->buffer) ggml_backend_tensor_set(in.pos, pos.data(), 0, ggml_nbytes(in.pos));
            clock.to(run_time_totals().pos_ns);
            // a stage whose layers are all of one kind uses one of the masks only; the other has no memory
            const int64_t n_keys = keys_of(hp, kv, n_tokens);
            if (kv.mask_full == nullptr && in.mask_full->buffer) {
                io->set(in.mask_full, attention_mask(hp, kv.n_past, n_tokens, n_keys, false)->data());
            }
            if (kv.mask_swa == nullptr && in.mask_swa->buffer) {
                io->set(in.mask_swa, attention_mask(hp, kv.n_past, n_tokens, n_keys, true)->data());
            }
        }

        clock.to(run_time_totals().mask_ns);
        ggml_backend_sched_set_eval_callback(sched, eval_callback(), trace_on() ? (void *) &engine_trace() : nullptr);
        if (ggml_backend_sched_graph_compute(sched, gf) != GGML_STATUS_SUCCESS) {
            throw std::runtime_error("gpue: the graph did not compute");
        }
        ggml_backend_sched_synchronize(sched);  // so the time of the kernels is not counted with the output
        clock.to(run_time_totals().compute_ns);
        const size_t n_out = (size_t) ggml_nelements(result);
        if (recycle != nullptr && recycle->capacity() >= n_out && recycle->capacity() <= 2 * n_out + (1u << 18)) {
            out = std::move(*recycle);  // (not for a small result, the logits of one token: it would hold on to all of it)
        }
        out.resize(n_out);
        io->get(result, out.data(), out.size() * sizeof(float));
        if (in.h_out != nullptr) {
            hidden->resize((size_t) ggml_nelements(in.h_out));
            io->get(in.h_out, hidden->data(), hidden->size() * sizeof(float));
        }
        clock.to(run_time_totals().output_ns);
    } catch (...) {
        ggml_free(ctx);
        throw;
    }
    ggml_free(ctx);
    return out;
}

// Keys and values for the given layers on one backend (entries of k and v of other layers are left
// alone). The rows are rounded up so that the keys of a run can be (pad_keys), and start as zeros: a row
// no token was written to is masked out, but must not hold something that is not a number.
ggml_backend_buffer_t alloc_kv(const hparams & hp, int n_ctx, const std::vector<int> & layers, ggml_backend_t backend,
        std::vector<ggml_tensor *> & k, std::vector<ggml_tensor *> & v, ggml_context ** ctx_out, bool f16 = false,
        std::vector<ggml_tensor *> * x = nullptr, int state_back = 1) {
    const ggml_type type = f16 ? GGML_TYPE_F16 : GGML_TYPE_F32;
    ggml_init_params ip = { ggml_tensor_overhead() * 3 * layers.size(), nullptr, /*.no_alloc =*/ true };
    ggml_context * ctx = ggml_init(ip);
    for (int il : layers) {
        if (hp.recr(il)) {
            // a recurrent layer has two states in place of keys and values (see linear_attention), small
            // and of a size that does not grow with the context. Each has a second row: the state as it
            // was one token back, where a run was asked to leave it (kv_view::back); with state_back 2 a
            // third, for two tokens back.
            k[il] = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, hp.conv_state_size(il), 1 + state_back);
            v[il] = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, hp.net_state_size(), 1 + state_back);
            continue;
        }
        k[il] = ggml_new_tensor_2d(ctx, type, (int64_t) hp.n_rot * hp.n_head_kv, pad_keys(n_ctx));
        v[il] = ggml_new_tensor_2d(ctx, type, (int64_t) hp.n_rot * hp.n_head_kv, pad_keys(n_ctx));
        if (hp.qsa_ratio > 0 && x != nullptr) {
            (*x)[il] = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, hp.idx_dim, pad_keys(n_ctx));  // the indexer's keys
        }
    }
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
    if (buf == nullptr) {
        ggml_free(ctx);
        throw std::runtime_error("gpue: no memory for the keys and values");
    }
    ggml_backend_buffer_clear(buf, 0);
    *ctx_out = ctx;
    return buf;
}

} // namespace

// The recurrent layers' states (see alloc_kv) of one position, to go back to it later. The copies stay on
// the device the states are on, and one graph per device copies them: fetching the bytes was two round
// trips per recurrent layer to a card of another PC, at every prompt (experiment 76: 5.6 s with 62 layers
// there and a round trip of 17 ms). GPUE_STATE_BYTES=1 fetches the bytes as before, to compare.
struct kept_states {
    struct group {
        ggml_backend_t        backend = nullptr;
        ggml_context *        ctx = nullptr;
        ggml_backend_buffer_t buf = nullptr;
        ggml_cgraph *         out = nullptr;   // states -> copies
        ggml_cgraph *         in  = nullptr;   // copies -> states
        std::vector<ggml_tensor *> states;
        std::vector<ggml_tensor *> copies;
    };
    std::vector<group>                groups;
    std::vector<std::vector<uint8_t>> bytes;   // GPUE_STATE_BYTES
    bool                              as_bytes = getenv("GPUE_STATE_BYTES") != nullptr;

    ~kept_states() {
        for (group & g : groups) {
            if (g.buf) ggml_backend_buffer_free(g.buf);
            if (g.ctx) ggml_free(g.ctx);
        }
    }

    // the states of the given layers, all on this backend
    void add(const hparams & hp, const std::vector<int> & layers, ggml_backend_t backend,
            const std::vector<ggml_tensor *> & k, const std::vector<ggml_tensor *> & v) {
        group g;
        g.backend = backend;
        for (int il : layers) {
            if (hp.recr(il)) {
                g.states.push_back(k[il]);
                g.states.push_back(v[il]);
            }
        }
        if (g.states.empty()) {
            return;
        }
        const size_t n = g.states.size();
        ggml_init_params params = { ggml_tensor_overhead() * n * 3 + 2 * ggml_graph_overhead_custom(4 * n, false), nullptr, true };
        g.ctx = ggml_init(params);
        std::vector<ggml_tensor *> copies;
        for (ggml_tensor * t : g.states) {
            copies.push_back(ggml_dup_tensor(g.ctx, t));
        }
        g.buf = ggml_backend_alloc_ctx_tensors(g.ctx, backend);
        if (g.buf == nullptr) {
            ggml_free(g.ctx);
            throw std::runtime_error("gpue: no memory for the copies of the recurrent states");
        }
        g.out = ggml_new_graph_custom(g.ctx, 4 * n, false);
        g.in  = ggml_new_graph_custom(g.ctx, 4 * n, false);
        for (size_t i = 0; i < n; i++) {
            for (bool out : {true, false}) {
                ggml_tensor * to = ggml_cpy(g.ctx, out ? g.states[i] : copies[i], out ? copies[i] : g.states[i]);
                if (to->buffer == nullptr) {
                    ggml_backend_view_init(to);
                }
                ggml_build_forward_expand(out ? g.out : g.in, to);
            }
        }
        g.copies = copies;
        groups.push_back(g);
    }

    // the first row (the state itself) of the copy kept of `state`; false when there is none
    bool read_copy(const ggml_tensor * state, std::vector<char> & out) const {
        size_t i = 0;
        for (const group & g : groups) {
            for (size_t j = 0; j < g.states.size(); j++, i++) {
                if (g.states[j] != state) {
                    continue;
                }
                out.resize(ggml_row_size(state->type, state->ne[0]));
                if (as_bytes) {
                    if (i >= bytes.size() || bytes[i].size() < out.size()) return false;
                    memcpy(out.data(), bytes[i].data(), out.size());
                } else {
                    ggml_backend_tensor_get(g.copies[j], out.data(), 0, out.size());
                }
                return true;
            }
        }
        return false;
    }

    void run(bool out) {
        if (as_bytes) {
            size_t i = 0;
            if (out) bytes.clear();
            for (group & g : groups) {
                for (ggml_tensor * t : g.states) {
                    if (out) {
                        bytes.emplace_back(ggml_nbytes(t));
                        ggml_backend_tensor_get(t, bytes.back().data(), 0, bytes.back().size());
                    } else {
                        ggml_backend_tensor_set(t, bytes[i++].data(), 0, ggml_nbytes(t));
                    }
                }
            }
            return;
        }
        for (group & g : groups) {
            if (ggml_backend_graph_compute(g.backend, out ? g.out : g.in) != GGML_STATUS_SUCCESS) {
                throw std::runtime_error("gpue: could not copy the recurrent states");
            }
        }
    }

    // zeros: the states before the first token
    void zero() {
        for (group & g : groups) {
            for (ggml_tensor * t : g.states) {
                ggml_backend_tensor_memset(t, 0, 0, ggml_nbytes(t));
            }
        }
    }
};

// One token back for the recurrent layers: the second row of each state (what a run with kv_view::back
// left: the state before its last token) becomes the state. Two tokens back, where the states have a
// third row: that one does. One graph per device and distance, as for kept_states.
struct state_backs {
    struct group {
        ggml_backend_t backend = nullptr;
        ggml_context * ctx = nullptr;
        ggml_cgraph *  gf[2] = { nullptr, nullptr };  // one token back, two
    };
    std::vector<group> groups;

    ~state_backs() {
        for (group & g : groups) {
            if (g.ctx) ggml_free(g.ctx);
        }
    }

    void add(const hparams & hp, const std::vector<int> & layers, ggml_backend_t backend,
            const std::vector<ggml_tensor *> & k, const std::vector<ggml_tensor *> & v) {
        std::vector<ggml_tensor *> states;
        for (int il : layers) {
            if (hp.recr(il)) {
                states.push_back(k[il]);
                states.push_back(v[il]);
            }
        }
        if (states.empty()) {
            return;
        }
        const size_t n = states.size();
        group g;
        g.backend = backend;
        ggml_init_params params = { 2 * (ggml_tensor_overhead() * n * 3 + ggml_graph_overhead_custom(4 * n, false)), nullptr, true };
        g.ctx = ggml_init(params);
        for (int back = 1; back <= 2; back++) {
            if (states[0]->ne[1] <= back) {
                break;
            }
            ggml_cgraph * gf = g.gf[back - 1] = ggml_new_graph_custom(g.ctx, 4 * n, false);
            for (ggml_tensor * t : states) {
                ggml_tensor * row[2];
                for (int r = 0; r < 2; r++) {
                    row[r] = ggml_view_2d(g.ctx, t, t->ne[0], 1, t->nb[1], (size_t) (r * back) * t->nb[1]);
                    if (row[r]->buffer == nullptr) {
                        ggml_backend_view_init(row[r]);
                    }
                }
                ggml_tensor * to = ggml_cpy(g.ctx, row[1], row[0]);
                if (to->buffer == nullptr) {
                    ggml_backend_view_init(to);
                }
                ggml_build_forward_expand(gf, to);
            }
        }
        groups.push_back(g);
    }

    void run(int back = 1) {
        for (group & g : groups) {
            ggml_cgraph * gf = back >= 1 && back <= 2 ? g.gf[back - 1] : nullptr;
            if (gf == nullptr || ggml_backend_graph_compute(g.backend, gf) != GGML_STATUS_SUCCESS) {
                throw std::runtime_error("gpue: could not take the recurrent states back");
            }
        }
    }
};

namespace {

// Where a model can go back to from n_past_now when asked for n_past: anywhere, unless it has recurrent
// layers; then only where it is, the remembered position, or the start.
int rewind_to(const hparams & hp, int n_past_now, int kept_at, int n_past) {
    if (!hp.recurrent() || n_past >= n_past_now) {
        return std::min(n_past, n_past_now);
    }
    return kept_at >= 0 && kept_at <= n_past ? kept_at : 0;
}

int device_of(const model & m, int il) {
    return il < (int) m.layer_device.size() ? m.layer_device[il] : -1;
}

} // namespace

void op_profile(bool on) { profiling = on; }

bool op_profile_node(ggml_tensor * t, bool ask, void *) {
    if (!profiling.load()) {
        return false;
    }
    if (ask) {
        profile_t0 = profile_now();
        return true;
    }
    const int64_t ns = profile_now() - profile_t0;
    const ggml_tensor * owner = t->view_src ? t->view_src : t;
    const bool host = owner->buffer == nullptr || ggml_backend_buffer_is_host(owner->buffer);
    std::string name = std::string(host ? "host   " : "device ") + ggml_op_name(t->op);
    int64_t bytes = 0;
    if (t->op == GGML_OP_MUL_MAT || t->op == GGML_OP_MUL_MAT_ID) {
        // The matrix it reads: all of it, or the chosen experts of it (ids: experts used x tokens). The size
        // goes into the name as a power of two, so that the 2 MB matrices of a mix and the 26 MB ones of a
        // layer get rows of their own; a matrix that grows with the conversation (keys times queries) moves
        // from row to row.
        const ggml_tensor * w = t->src[0];
        bytes = (int64_t) ggml_nbytes(w);
        if (t->op == GGML_OP_MUL_MAT_ID && w->ne[2] > 0 && t->src[2] != nullptr) {
            const int64_t used = std::min<int64_t>(w->ne[2], t->src[2]->ne[0] * std::max<int64_t>(1, t->src[2]->ne[1]));
            bytes = bytes / w->ne[2] * used;
        }
        int64_t mb = 1;
        while (mb * 1024 * 1024 < bytes) mb *= 2;
        char size[32];
        snprintf(size, sizeof size, " <=%lld MB", (long long) mb);
        name += std::string(" ") + ggml_type_name(w->type) + size;
    }
    std::lock_guard<std::mutex> lock(profile_mutex);
    auto & e = profile[name];
    e.ns += ns;
    e.runs++;
    e.bytes += bytes;
    return true;
}

void op_profile_print(const char * title) {
    std::lock_guard<std::mutex> lock(profile_mutex);
    std::vector<std::pair<std::string, profile_row>> rows(profile.begin(), profile.end());
    std::sort(rows.begin(), rows.end(), [](const auto & a, const auto & b) { return a.second.ns > b.second.ns; });
    int64_t total = 0;
    // What one operation costs here when it is waited for and does next to nothing: the floor under every
    // row. Taken as the middle of the device operations that read no matrix, each counted by its runs (the
    // quickest row would not do: a FILL or a DUP can end without a kernel).
    double floor_us = 0;
    {
        std::vector<std::pair<double, int64_t>> small;  // (us each, runs)
        int64_t runs = 0;
        for (const auto & r : rows) {
            total += r.second.ns;
            const bool no_kernel = r.first.find("RESHAPE") != std::string::npos || r.first.find("VIEW") != std::string::npos ||
                                   r.first.find("PERMUTE") != std::string::npos || r.first.find("TRANSPOSE") != std::string::npos;
            if (r.first.compare(0, 7, "device ") == 0 && !no_kernel && r.second.bytes == 0) {
                small.push_back({ r.second.ns / 1e3 / (double) r.second.runs, r.second.runs });
                runs += r.second.runs;
            }
        }
        std::sort(small.begin(), small.end());
        int64_t seen = 0;
        for (const auto & e : small) {
            seen += e.second;
            if (seen * 2 >= runs) {
                floor_us = e.first;
                break;
            }
        }
    }
    printf("%s: operations, %.2f s in all\n", title, total / 1e9);
    for (const auto & r : rows) {
        const double each = r.second.ns / 1e3 / (double) r.second.runs;
        printf("  %-36s %8lld runs %8.3f s %7.1f us each", r.first.c_str(), (long long) r.second.runs, r.second.ns / 1e9, each);
        if (r.second.bytes > 0) {
            // what the matrix products read, and how fast above the floor (a card's memory gives a few
            // hundred GB a second: a row far below that is not held back by reading)
            const double mb   = r.second.bytes / 1048576.0 / (double) r.second.runs;
            const double over = each - floor_us;
            printf("  %7.2f MB each", mb);
            if (over > 0.5) {
                printf(" %6.0f GB/s", mb / 1024.0 / (over / 1e6));
            }
        }
        printf("\n");
    }
    if (floor_us > 0) {
        double above = 0;
        for (const auto & r : rows) {
            const double each = r.second.ns / 1e3 / (double) r.second.runs;
            if (r.first.compare(0, 7, "device ") == 0 && each > floor_us) {
                above += r.second.ns / 1e3 - floor_us * (double) r.second.runs;
            }
        }
        printf("  floor: %.1f us an operation on a device (the middle of those that read no matrix); device time above the floor %.3f s\n",
                floor_us, above / 1e6);
    }
    profile.clear();
}

run_times & run_time_totals() {
    static run_times t;
    return t;
}

std::vector<float> forward_reference(const model & m, const std::vector<int32_t> & tokens, int n_threads) {
    if (tokens.empty()) {
        return {};
    }
    check_tokens(m.hp, tokens);
    ggml_backend_t cpu = ggml_backend_cpu_init();
    ggml_backend_cpu_set_n_threads(cpu, n_threads > 0 ? n_threads : 1);
    ggml_backend_sched_t sched = ggml_backend_sched_new(&cpu, nullptr, 1, graph_max_nodes(m.hp), false, false);
    std::vector<float> out;
    try {
        range all;
        all.l1 = m.hp.n_layer;
        out = run(m, sched, tokens, {}, {}, false, all);
    } catch (...) {
        ggml_backend_sched_free(sched);
        ggml_backend_free(cpu);
        throw;
    }
    ggml_backend_sched_free(sched);
    ggml_backend_free(cpu);
    return out;
}

// ---- one graph over all layers, kept from run to run ----

// The weights of a layer other than its experts: small, so a second device can hold a copy (pipeline::generate_on).
// (Entries an architecture does not have are null; the first, attn_norm, every layer has.)
using small_set = std::array<ggml_tensor *, 15>;
static std::array<ggml_tensor **, 15> small_weights(layer & l) {
    return {&l.attn_norm, &l.attn_post_norm, &l.wq, &l.wq_b, &l.wk, &l.wk_b, &l.wv, &l.wv_b,
            &l.wo, &l.wo_b, &l.attn_sinks, &l.ffn_gate_inp, &l.ffn_gate_inp_b, &l.attn_q_norm, &l.attn_k_norm};
}

// The six expert tensors of a layer (gate, gate bias, up, up bias, down, down bias). The biases are null
// outside gpt-oss; the first, the gate matrix, every layer has.
using expert_set = std::array<ggml_tensor *, 6>;
ggml_tensor ** expert_tensors(layer & l, int i);

// Where the model's layers were placed: per layer and one more entry for the output, a device index or -1.
static std::vector<int> placed_where(const model & m) {
    std::vector<int> where(m.hp.n_layer + 1, -1);
    for (int il = 0; il <= m.hp.n_layer; il++) {
        where[il] = device_of(m, il);
    }
    return where;
}

// A norm has no weights of its own, so ggml's scheduler computes it where its input was made: at the
// first layer of a device that is the device before. Then two tensors cross to the next device for
// every token, the layer's input (for the residual) and its norm. Each is fetched on its own, which
// with a card on another PC is one more round trip over the network per token (two get_tensor calls
// per token seen in the rpc-server's log; experiment 75). Here the norm is put on the device of the
// weight it is multiplied with, so only the layer's input crosses.
static void norms_with_their_weights(ggml_backend_sched_t sched, ggml_cgraph * gf) {
    if (getenv("GPUE_NORM_BEFORE") != nullptr) {
        return;  // (to measure the difference)
    }
    const int n_backends = ggml_backend_sched_get_n_backends(sched);
    for (int i = 0; i < ggml_graph_n_nodes(gf); i++) {
        ggml_tensor * node = ggml_graph_node(gf, i);
        if (node->op != GGML_OP_MUL || node->src[0] == nullptr || node->src[1] == nullptr) {
            continue;
        }
        ggml_tensor * norm = node->src[0], * weight = node->src[1];
        if (norm->op != GGML_OP_RMS_NORM || weight->op != GGML_OP_NONE || weight->buffer == nullptr) {
            continue;
        }
        for (int b = 0; b < n_backends; b++) {
            ggml_backend_t backend = ggml_backend_sched_get_backend(sched, b);
            if (ggml_backend_supports_buft(backend, ggml_backend_buffer_get_type(weight->buffer))) {
                ggml_backend_sched_set_tensor_backend(sched, norm, backend);
                break;
            }
        }
    }
}

// All layers in one graph and one ggml scheduler over every device, as llama.cpp runs a model. The graph
// is built once for a number of tokens and of keys and then only computed again: nothing in it depends
// on the position. What does (the positions, the cache rows the new keys and values go to, the masks)
// is in small tensors on each device that are rewritten before a run. Two things follow, both measured
// on the development PC against llama.cpp in the same process. Building, splitting and planning the
// graph is not repeated for every token. And the CUDA backend can replay the kernels of a split with
// one call (a CUDA graph), which it only does while the split's nodes stay exactly the same: a graph
// rebuilt for every token, with the cache position in it, was launched kernel by kernel (11 ms of calls
// per token against 2 ms).
struct direct {
    // what a backend holds for the kept graph
    struct place {
        ggml_backend_t        backend = nullptr;
        ggml_context *        ctx = nullptr;
        ggml_backend_buffer_t buf = nullptr;
        ggml_tensor *         pos = nullptr;
        ggml_tensor *         rows = nullptr;
        ggml_tensor *         mask[2] = {};   // full, sliding window (null: no such layer here)
        bool                  used = false;   // a layer is here
        bool                  kind[2] = {};
        pinned_io             own_io;
        pinned_io *           io = nullptr;   // own_io, or one lent by the owner (already page-locked)
        void release() {
            if (buf) ggml_backend_buffer_free(buf);
            if (ctx) ggml_free(ctx);
            buf = nullptr; ctx = nullptr; pos = rows = mask[0] = mask[1] = nullptr;
        }
    };

    const model &                        m;
    const std::vector<ggml_tensor *> *   k;
    const std::vector<ggml_tensor *> *   v;
    const std::vector<ggml_tensor *> *   x = nullptr;  // the indexer's keys (set by the owner; never rearranged)
    // Where the graph computes each layer (and, last entry, the output): as the model was placed, unless
    // `arrange` said otherwise. twins: per layer, the small weights that are on that device (null entries:
    // the model's own).
    std::vector<int>                     where;
    const std::vector<small_set> *       twins = nullptr;
    // per layer, the experts of the layer when they are in a ring slot of the layer's device (null
    // entries: the model's own); see pipeline::park
    const std::vector<expert_set> *      parked = nullptr;
    std::vector<layer>                   swapped;
    ggml_backend_t                       cpu = nullptr;
    ggml_backend_sched_t                 sched = nullptr;
    std::vector<place>                   places;   // the devices, then the host
    std::vector<uint8_t>                 meta;
    ggml_context *                       ctx = nullptr;
    ggml_cgraph *                        gf = nullptr;
    graph_inputs                         in;
    ggml_tensor *                        result = nullptr;
    kept_inputs                          kept;
    int64_t                              n_tokens = -1;
    bool                                 last_only = false, flash = false;
    std::vector<char>                    scratch;
    std::vector<ggml_backend_t>          sched_backends;
    bool                                 sched_offload = false;
    // Set by an owner that keeps more graphs than this one (the draft block's, those for other token
    // counts): called before a graph that is in use is built again, and forgets them all. Building it
    // again frees memory on the devices, and a llama.cpp rpc-server then drops every graph it keeps; one
    // that was forgotten is built anew without freeing anything.
    std::function<void()>                before_rebuild;
    bool                                 want_h = false;  // also fetch what the draft block reads (see graph_inputs)
    bool                                 back = false;    // also leave the states before the last token (kv_view::back)
    std::vector<float>                   hidden;          // of the last decode, n_act for each of its tokens

    direct(const model & m_, int n_threads, const std::vector<ggml_backend_t> & devices, bool op_offload,
            const std::vector<ggml_tensor *> & k_, const std::vector<ggml_tensor *> & v_)
            : m(m_), k(&k_), v(&v_), where(placed_where(m_)) {
        cpu = ggml_backend_cpu_init();
        ggml_backend_cpu_set_n_threads(cpu, n_threads > 0 ? n_threads : 1);
        std::vector<ggml_backend_t> backends = devices;
        backends.push_back(cpu);  // the scheduler wants the host last
        places.resize(backends.size());
        for (size_t p = 0; p < backends.size(); p++) {
            places[p].backend = backends[p];
            places[p].io = &places[p].own_io;
            if (p < devices.size()) {
                places[p].own_io.host = ggml_backend_dev_host_buffer_type(ggml_backend_get_device(devices[p]));
            }
        }
        mark();
        sched_backends = backends;
        sched_offload = op_offload;
        sched = ggml_backend_sched_new(backends.data(), nullptr, (int) backends.size(), graph_max_nodes(m.hp), false, op_offload);
    }

    // which places hold layers, and of which kind
    void mark() {
        for (place & pl : places) {
            pl.used = false;
            pl.kind[0] = pl.kind[1] = false;
        }
        for (int il = 0; il < m.hp.n_layer; il++) {
            place & pl = places[place_of(il)];
            pl.used = true;
            if (!m.hp.recr(il)) pl.kind[m.hp.is_swa[il] ? 1 : 0] = true;
        }
    }

    // Another arrangement of the same model: where each layer is computed, the small weights that are
    // there and the keys and values to use. The graph is built again at the next decode.
    void arrange(const std::vector<int> & where_, const std::vector<small_set> * twins_,
            const std::vector<ggml_tensor *> & k_, const std::vector<ggml_tensor *> & v_) {
        forget();
        where = where_;
        twins = twins_;
        k = &k_;
        v = &v_;
        mark();
    }

    void park(const std::vector<expert_set> * parked_) {
        forget();
        parked = parked_;
    }

    ~direct() {
        forget();
        ggml_backend_sched_free(sched);
        for (place & pl : places) {
            pl.own_io.release();
        }
        ggml_backend_free(cpu);
    }

    size_t place_of(int il) const {
        const int dev = where[il];
        return dev < 0 ? places.size() - 1 : (size_t) dev;
    }

    // the rows of the caches (all layers have the same number)
    int64_t cache_rows() const {
        return cache_rows_of(m.hp, *k);
    }

    void forget() {
        if (ctx != nullptr) {
            ggml_backend_sched_reset(sched);
            ggml_free(ctx);
            if (before_rebuild) {
                // (with other kept graphs about: nothing of this one stays on the devices, see before_rebuild)
                ggml_backend_sched_free(sched);
                sched = ggml_backend_sched_new(sched_backends.data(), nullptr, (int) sched_backends.size(), graph_max_nodes(m.hp),
                        false, sched_offload);
            }
        }
        ctx = nullptr;
        gf = nullptr;
        result = nullptr;
        n_tokens = -1;
        for (place & pl : places) {
            pl.release();
        }
    }

    // Builds the graph for n tokens that attend over n_keys keys, and gives it memory.
    void build(int64_t n, int64_t n_keys, bool last, bool fl) {
        forget();
        const hparams & hp = m.hp;
        const ggml_type mask_type = fl ? GGML_TYPE_F16 : GGML_TYPE_F32;
        for (place & pl : places) {
            if (!pl.used) {
                continue;
            }
            ggml_init_params ip = { ggml_tensor_overhead() * 4, nullptr, /*.no_alloc =*/ true };
            pl.ctx = ggml_init(ip);
            pl.pos  = ggml_new_tensor_1d(pl.ctx, GGML_TYPE_I32, n * hp.n_pos);
            pl.rows = ggml_new_tensor_1d(pl.ctx, GGML_TYPE_I64, n);
            for (int kind = 0; kind < 2; kind++) {
                if (pl.kind[kind]) {
                    pl.mask[kind] = ggml_new_tensor_2d(pl.ctx, mask_type, n_keys, n);
                }
            }
            pl.buf = ggml_backend_alloc_ctx_tensors(pl.ctx, pl.backend);
            if (pl.buf == nullptr) {
                forget();
                throw std::runtime_error("gpue: no memory for the inputs of the graph");
            }
        }
        kept.n_keys = n_keys;
        kept.pos.assign(hp.n_layer, nullptr);
        kept.rows.assign(hp.n_layer, nullptr);
        kept.mask.assign(hp.n_layer, nullptr);
        for (int il = 0; il < hp.n_layer; il++) {
            const place & pl = places[place_of(il)];
            kept.pos[il]  = pl.pos;
            kept.rows[il] = pl.rows;
            kept.mask[il] = pl.mask[hp.is_swa[il] ? 1 : 0];
        }

        const size_t max_nodes = graph_max_nodes(hp);
        const size_t meta_size = ggml_tensor_overhead() * max_nodes + ggml_graph_overhead_custom(max_nodes, false);
        if (meta.size() < meta_size) {
            meta.resize(meta_size);
        }
        ggml_init_params ip = { meta_size, meta.data(), /*.no_alloc =*/ true };
        ctx = ggml_init(ip);
        gf = ggml_new_graph_custom(ctx, max_nodes, false);
        kv_view kv;
        kv.k = k;
        kv.v = v;
        kv.x = x;
        kv.flash = fl;
        kv.kept = &kept;
        kv.back = back;
        in = graph_inputs();
        in.want_h = want_h && m.hp.n_hc > 0;
        const layer * layers = nullptr;
        if (twins != nullptr || parked != nullptr) {
            // the layers as the model has them now (reading the weights into RAM moves the experts), with
            // the small weights of the moved ones taken from the device that computes them here, and the
            // experts of the parked ones from their ring slots
            swapped.assign(m.layers.begin(), m.layers.end());
            for (int il = 0; il < hp.n_layer; il++) {
                if (twins != nullptr && (*twins)[il][0] != nullptr) {
                    const auto to = small_weights(swapped[il]);
                    for (size_t t = 0; t < to.size(); t++) {
                        *to[t] = (*twins)[il][t];
                    }
                }
                if (parked != nullptr && (*parked)[il][0] != nullptr) {
                    for (int t = 0; t < 6; t++) {
                        *expert_tensors(swapped[il], t) = (*parked)[il][t];
                    }
                }
            }
            layers = swapped.data();
        }
        result = build_range(ctx, gf, m, n, in, kv, last, 0, hp.n_layer, true, true, layers);
        ggml_backend_sched_reset(sched);
        norms_with_their_weights(sched, gf);
        if (!give_memory(sched, gf, "kept graph", n, n_keys, "GPUE_TEST_KEPT_CELLS")) {
            forget();
            throw no_room("gpue: cannot allocate the graph");
        }
        n_tokens = n;
        last_only = last;
        flash = fl;
    }

    // Reads `tokens` at position n_past: the logits of the last one (last) or of all.
    std::vector<float> decode(const std::vector<int32_t> & tokens, int64_t n_past, bool last, bool fl,
            const std::vector<int32_t> & seen) {
        const hparams & hp = m.hp;
        const int64_t n = (int64_t) tokens.size();
        const int64_t used = n_past + n;
        const int64_t n_keys = std::max(used, std::min(cache_rows(), pad_keys(used)));
        lap clock;
        if (gf == nullptr || n != n_tokens || n_keys != kept.n_keys || last != last_only || fl != flash) {
            if (gf != nullptr && before_rebuild) {
                before_rebuild();
            }
            build(n, n_keys, last, fl);
            clock.to(run_time_totals().build_ns);
        }
        ggml_backend_tensor_set(in.tokens, tokens.data(), 0, ggml_nbytes(in.tokens));
        if (in.ple_rows != nullptr) {
            const std::vector<int32_t> rows = ple_rows(hp, seen.data(), n_past, n);
            ggml_backend_tensor_set(in.ple_rows, rows.data(), 0, ggml_nbytes(in.ple_rows));
        }
        if (in.qsa_blocks != nullptr) {
            const qsa_host h = qsa_inputs(hp, n_past, n, kept.n_keys);
            if (in.qsa_blocks->buffer) ggml_backend_tensor_set(in.qsa_blocks, h.blocks.data(), 0, h.blocks.size() * sizeof(float));
            if (in.qsa_tail->buffer)   ggml_backend_tensor_set(in.qsa_tail, h.tail.data(), 0, ggml_nbytes(in.qsa_tail));
            if (in.qsa_pos->buffer)    ggml_backend_tensor_set(in.qsa_pos, h.pos.data(), 0, h.pos.size() * sizeof(int32_t));
        }
        clock.to(run_time_totals().input_ns);
        const std::vector<int32_t> pos = positions(hp, n_past, n);
        std::vector<int64_t> rows(n);
        for (int64_t i = 0; i < n; i++) {
            rows[i] = n_past + i;
        }
        for (place & pl : places) {
            if (pl.used) {
                ggml_backend_tensor_set(pl.pos,  pos.data(),  0, ggml_nbytes(pl.pos));
                ggml_backend_tensor_set(pl.rows, rows.data(), 0, ggml_nbytes(pl.rows));
            }
        }
        clock.to(run_time_totals().pos_ns);
        for (place & pl : places) {
            for (int kind = 0; kind < 2; kind++) {
                if (pl.mask[kind] != nullptr) {
                    upload_mask(pl.mask[kind], *pl.io, scratch, hp, n_past, kind == 1);
                }
            }
        }
        clock.to(run_time_totals().mask_ns);
        ggml_backend_sched_set_eval_callback(sched, eval_callback(), trace_on() ? (void *) &engine_trace() : nullptr);
        if (ggml_backend_sched_graph_compute(sched, gf) != GGML_STATUS_SUCCESS) {
            throw std::runtime_error("gpue: the graph did not compute");
        }
        clock.to(run_time_totals().compute_ns);
        std::vector<float> out(ggml_nelements(result));
        places[place_of(hp.n_layer)].io->get(result, out.data(), out.size() * sizeof(float));
        if (in.h_out != nullptr) {
            hidden.resize((size_t) ggml_nelements(in.h_out));
            places[place_of(hp.n_layer)].io->get(in.h_out, hidden.data(), hidden.size() * sizeof(float));
        }
        clock.to(run_time_totals().output_ns);
        return out;
    }
};

// The draft block of a model (model::draft_layer) with keys and values of its own, on the device of the
// output (or the host). Like `direct`, a graph is built once for a number of tokens and of keys and then
// computed again: what changes with the position is in small tensors beside it. A few graphs are kept,
// since the block reads one position in some steps and two in others (see speculation); building one
// again for every change would also make the CUDA backend record its kernels again.
struct drafter {
    struct graph {
        ggml_backend_sched_t          sched = nullptr;
        ggml_context *                in_ctx = nullptr;    // positions, rows and mask
        ggml_backend_buffer_t         in_buf = nullptr;
        ggml_tensor *                 pos = nullptr, * rows = nullptr, * mask = nullptr;
        std::vector<uint8_t>          meta;
        ggml_context *                ctx = nullptr;
        ggml_cgraph *                 gf = nullptr;
        graph_inputs                  in;
        ggml_tensor *                 h_in = nullptr, * result = nullptr;
        ggml_tensor *                 h_out = nullptr;     // the block's own row of the last position (for a chained guess)
        int64_t                       n_tokens = -1, n_keys = -1;
        bool                          last_only = false, flash = false;
        int64_t                       used = 0;

        void forget() {
            if (ctx != nullptr) {
                ggml_free(ctx);
            }
            if (sched) ggml_backend_sched_free(sched);  // (nothing of a forgotten graph stays on the device)
            sched = nullptr;
            if (in_buf) ggml_backend_buffer_free(in_buf);
            if (in_ctx) ggml_free(in_ctx);
            ctx = nullptr; gf = nullptr; result = nullptr; h_out = nullptr; in_buf = nullptr; in_ctx = nullptr;
            n_tokens = -1;
        }
        ~graph() {
            forget();
        }
    };

    const model &                 m;
    ggml_backend_t                backend = nullptr;   // where the block is
    ggml_backend_t                cpu = nullptr;
    int                           n_threads = 1, gen_threads = 0;  // of `cpu`: for many positions, for a few (0: the same)
    bool                          host_experts = false;            // the block is on a device, its experts in RAM
    std::vector<ggml_backend_t>   backends;
    std::vector<ggml_tensor *>    k, v, x;             // sized n_layer + 1: only the block's entries are set
    ggml_context *                kv_ctx = nullptr;
    ggml_backend_buffer_t         kv_buf = nullptr;
    std::vector<std::unique_ptr<graph>> graphs;
    int64_t                       clock = 0;
    pinned_io                     io;
    std::vector<char>             scratch;
    static const size_t           MAX_GRAPHS = 3;
    std::function<void()>         before_rebuild;      // as direct's

    drafter(const model & m_, int n_ctx, int n_threads_, const std::vector<ggml_backend_t> & devices, bool kv_f16) : m(m_) {
        const hparams & hp = m.hp;
        cpu = ggml_backend_cpu_init();
        n_threads = n_threads_ > 0 ? n_threads_ : 1;
        ggml_backend_cpu_set_n_threads(cpu, n_threads);
        // the block is where its weights are: on the output's device when it was placed there
        const int dev = m.layer_device.empty() ? -1 : m.layer_device[(size_t) hp.n_layer];
        const bool placed = dev >= 0 && dev < (int) devices.size() && devices[(size_t) dev] != nullptr &&
                            !m.in_file_buffer(m.nextn_eh_proj) && m.nextn_eh_proj->buffer != nullptr &&
                            !ggml_backend_buffer_is_host(m.nextn_eh_proj->buffer);
        backend = placed ? devices[(size_t) dev] : cpu;
        const ggml_tensor * exps = m.draft_layer().ffn_up_exps;
        host_experts = placed && hp.n_expert > 0 && exps != nullptr && exps->buffer != nullptr &&
                       ggml_backend_buffer_is_host(exps->buffer);
        if (placed) {
            io.host = ggml_backend_dev_host_buffer_type(ggml_backend_get_device(backend));
            backends.push_back(backend);
        }
        backends.push_back(cpu);
        k.assign((size_t) hp.n_layer + 1, nullptr);
        v.assign((size_t) hp.n_layer + 1, nullptr);
        x.assign((size_t) hp.n_layer + 1, nullptr);
        try {
            kv_buf = alloc_kv(hp, n_ctx, {hp.n_layer}, backend, k, v, &kv_ctx, kv_f16, &x);
        } catch (...) {
            ggml_backend_free(cpu);
            throw;
        }
    }

    ~drafter() {
        graphs.clear();
        io.release();
        if (kv_buf) ggml_backend_buffer_free(kv_buf);
        if (kv_ctx) ggml_free(kv_ctx);
        ggml_backend_free(cpu);
    }

    void forget() {
        for (auto & g : graphs) {
            g->forget();
        }
    }

    // the kept graph of this shape, or the one used longest ago, built again
    graph & graph_for(int64_t n, int64_t keys, bool last, bool fl) {
        graph * oldest = nullptr;
        for (auto & g : graphs) {
            if (g->gf != nullptr && g->n_tokens == n && g->n_keys == keys && g->last_only == last && g->flash == fl) {
                g->used = ++clock;
                return *g;
            }
            if (oldest == nullptr || g->used < oldest->used) oldest = g.get();
        }
        // one that holds nothing, a new one, or the oldest: that one is in use, and everything kept goes with it
        graph * empty = nullptr;
        for (auto & g : graphs) {
            if (g->gf == nullptr) empty = g.get();
        }
        if (empty != nullptr) {
            oldest = empty;
        } else if (graphs.size() < MAX_GRAPHS) {
            graphs.emplace_back(new graph);
            oldest = graphs.back().get();
        } else if (before_rebuild) {
            before_rebuild();
        }
        build(*oldest, n, keys, last, fl);
        oldest->used = ++clock;
        return *oldest;
    }

    void build(graph & g, int64_t n, int64_t keys, bool last, bool fl) {
        g.forget();
        g.sched = ggml_backend_sched_new(backends.data(), nullptr, (int) backends.size(), graph_max_nodes(m.hp), false, false);
        const hparams & hp = m.hp;
        const int il = hp.n_layer;
        const layer & l = m.draft_layer();
        ggml_init_params ip0 = { ggml_tensor_overhead() * 4, nullptr, /*.no_alloc =*/ true };
        g.in_ctx = ggml_init(ip0);
        g.pos  = ggml_new_tensor_1d(g.in_ctx, GGML_TYPE_I32, n * hp.n_pos);
        g.rows = ggml_new_tensor_1d(g.in_ctx, GGML_TYPE_I64, n);
        g.mask = hp.draft_qsa ? nullptr : ggml_new_tensor_2d(g.in_ctx, fl ? GGML_TYPE_F16 : GGML_TYPE_F32, keys, n);
        g.in_buf = ggml_backend_alloc_ctx_tensors(g.in_ctx, backend);
        if (g.in_buf == nullptr) {
            g.forget();
            throw std::runtime_error("gpue: no memory for the inputs of the draft graph");
        }

        const size_t max_nodes = graph_max_nodes(hp);
        const size_t meta_size = ggml_tensor_overhead() * max_nodes + ggml_graph_overhead_custom(max_nodes, false);
        if (g.meta.size() < meta_size) {
            g.meta.resize(meta_size);
        }
        ggml_init_params ip = { meta_size, g.meta.data(), /*.no_alloc =*/ true };
        ggml_context * ctx = g.ctx = ggml_init(ip);
        ggml_cgraph * gf = g.gf = ggml_new_graph_custom(ctx, max_nodes, false);
        graph_inputs & in = g.in;
        in = graph_inputs();
        const int64_t n_embd = hp.n_embd, hc = hp.n_hc;

        in.tokens = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, n);
        ggml_set_input(in.tokens);
        g.h_in = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, hp.n_act(), n);
        ggml_set_input(g.h_in);
        // what the block reads: the token's embedding beside each stream of the token before, each normed
        ggml_tensor * e = rms_norm(ctx, ggml_get_rows(ctx, m.tok_embd, in.tokens), m.nextn_enorm, hp.norm_rms_eps);
        e = ggml_repeat_4d(ctx, ggml_reshape_3d(ctx, e, n_embd, 1, n), n_embd, hc, n, 1);
        ggml_tensor * h = rms_norm(ctx, ggml_reshape_3d(ctx, g.h_in, n_embd, hc, n), m.nextn_hnorm, hp.norm_rms_eps);
        ggml_tensor * res = ggml_mul_mat(ctx, m.nextn_eh_proj, ggml_concat(ctx, e, h, 0));  // [n_embd, hc, n]

        hc_mixed mix = hc_mix(ctx, hp, res, l.hc_attn_norm, l.hc_attn_down, l.hc_attn_up, l.hc_attn_inject, l.hc_attn_down_inject);
        ggml_tensor * cur = mix.cur;
        if (hp.draft_qsa) {
            ggml_build_forward_expand(gf, cur);
            ggml_tensor * qm = qsa_mask(ctx, gf, hp, l, cur, g.pos, in, x[(size_t) il], 0, keys, g.rows);
            if (fl) {
                qm = ggml_cast(ctx, qm, GGML_TYPE_F16);
            }
            ggml_build_forward_expand(gf, qm);
            cur = attention(ctx, gf, hp, l, cur, g.pos, qm, k[(size_t) il], v[(size_t) il], 0, keys, fl, g.rows);
        } else {
            cur = attention(ctx, gf, hp, l, cur, g.pos, g.mask, k[(size_t) il], v[(size_t) il], 0, keys, fl, g.rows);
        }
        res = hc_combine(ctx, hp, res, cur, mix.inject);
        mix = hc_mix(ctx, hp, res, l.hc_ffn_norm, l.hc_ffn_down, l.hc_ffn_up, l.hc_ffn_inject, l.hc_ffn_down_inject);
        cur = moe(ctx, gf, hp, l, mix.cur);
        res = hc_combine(ctx, hp, res, cur, mix.inject);
        // what a chained guess reads in place of the model's row: the streams of the last position as the
        // block leaves them, before its head (llama.cpp's h_nextn of the block)
        ggml_tensor * last_res = n > 1 ? ggml_view_3d(ctx, res, n_embd, hc, 1, res->nb[1], res->nb[2], (n - 1) * res->nb[2]) : res;
        if (last) {
            res = last_res;
        }
        g.h_out = ggml_cont(ctx, ggml_reshape_2d(ctx, ggml_cont(ctx, last_res), hp.n_act(), 1));
        ggml_set_output(g.h_out);
        cur = hc_mix(ctx, hp, res, m.nextn_head_norm, m.nextn_head_down, m.nextn_head_up, nullptr, nullptr).cur;
        g.result = ggml_mul_mat(ctx, m.output, cur);
        ggml_set_output(g.result);
        ggml_build_forward_expand(gf, g.result);
        ggml_build_forward_expand(gf, g.h_out);

        norms_with_their_weights(g.sched, gf);
        if (!give_memory(g.sched, gf, "draft graph", n, keys, "GPUE_TEST_DRAFT_CELLS")) {
            g.forget();
            throw no_room("gpue: cannot allocate the draft graph");
        }
        g.n_tokens = n;
        g.n_keys = keys;
        g.last_only = last;
        g.flash = fl;
    }

    // Positions n_past.. take `tokens` and the rows of h (n_act each): the logits of the last (last) or of all.
    // where the time of the calls went: setting the inputs, and computing with fetching the logits; and the
    // positions read
    int64_t in_ns = 0, run_ns = 0, n_read = 0;
    static int64_t clock_ns() {
        return std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch()).count();
    }

    // h_out: also the block's own row of the last position (see build)
    std::vector<float> decode(const std::vector<int32_t> & tokens, const std::vector<float> & h, int64_t n_past, bool last, bool fl,
            std::vector<float> * h_out = nullptr) {
        const hparams & hp = m.hp;
        const int64_t n = (int64_t) tokens.size();
        const int64_t used = n_past + n;
        const int64_t cache_rows = k[(size_t) hp.n_layer]->ne[1];
        const int64_t keys = std::max(used, std::min(cache_rows, pad_keys(used)));
        graph & g = graph_for(n, keys, last, fl);
        graph_inputs & in = g.in;
        if (host_experts) {
            // as for the model's own layers with experts in RAM (pipeline::decode): the experts of a few
            // positions have threads of their own, or take the count set for generated tokens
            const bool few = n <= SPLIT_TOKENS;
            ggml_backend_cpu_set_n_threads(cpu, !few ? n_threads : split_on() ? 1 :
                    gen_threads > 0 && gen_threads < n_threads ? gen_threads : n_threads);
        }
        const int64_t t0 = clock_ns();
        ggml_backend_tensor_set(in.tokens, tokens.data(), 0, ggml_nbytes(in.tokens));
        io.set(g.h_in, h.data());
        if (in.qsa_blocks != nullptr) {
            const qsa_host q = qsa_inputs(hp, n_past, n, keys);
            if (in.qsa_blocks->buffer) ggml_backend_tensor_set(in.qsa_blocks, q.blocks.data(), 0, q.blocks.size() * sizeof(float));
            if (in.qsa_tail->buffer)   ggml_backend_tensor_set(in.qsa_tail, q.tail.data(), 0, ggml_nbytes(in.qsa_tail));
            if (in.qsa_pos->buffer)    ggml_backend_tensor_set(in.qsa_pos, q.pos.data(), 0, q.pos.size() * sizeof(int32_t));
        }
        const std::vector<int32_t> p = positions(hp, n_past, n);
        std::vector<int64_t> r((size_t) n);
        for (int64_t i = 0; i < n; i++) {
            r[(size_t) i] = n_past + i;
        }
        ggml_backend_tensor_set(g.pos, p.data(), 0, ggml_nbytes(g.pos));
        ggml_backend_tensor_set(g.rows, r.data(), 0, ggml_nbytes(g.rows));
        if (g.mask != nullptr) {
            upload_mask(g.mask, io, scratch, hp, n_past, false);
        }
        const int64_t t1 = clock_ns();
        ggml_backend_sched_set_eval_callback(g.sched, eval_callback(), trace_on() ? (void *) &engine_trace() : nullptr);
        if (ggml_backend_sched_graph_compute(g.sched, g.gf) != GGML_STATUS_SUCCESS) {
            throw std::runtime_error("gpue: the draft graph did not compute");
        }
        std::vector<float> out((size_t) ggml_nelements(g.result));
        io.get(g.result, out.data(), out.size() * sizeof(float));
        if (h_out != nullptr) {
            h_out->resize((size_t) ggml_nelements(g.h_out));
            ggml_backend_tensor_get(g.h_out, h_out->data(), 0, ggml_nbytes(g.h_out));
        }
        in_ns += t1 - t0;
        run_ns += clock_ns() - t1;
        n_read += n;
        return out;
    }
};

session::session(const model & m, int n_ctx, int n_threads, const std::vector<ggml_backend_t> & devices, bool op_offload,
        bool kv_f16)
        : m_(m), n_ctx_(n_ctx) {
    if (n_ctx <= 0) {
        throw std::runtime_error("gpue: the context size must be positive");
    }
    const hparams & hp = m.hp;
    k_.assign(hp.n_layer, nullptr);
    x_.assign(hp.n_layer, nullptr);
    v_.assign(hp.n_layer, nullptr);
    direct_.reset(new direct(m, n_threads, devices, op_offload, k_, v_));
    direct_->x = &x_;
    draft_threads_ = n_threads;
    draft_devices_ = devices;
    draft_f16_     = kv_f16;

    // the keys and values of a layer go where the layer is
    for (size_t p = 0; p < direct_->places.size(); p++) {
        std::vector<int> mine;
        for (int il = 0; il < hp.n_layer; il++) {
            if (direct_->place_of(il) == p) {
                mine.push_back(il);
            }
        }
        if (mine.empty()) {
            continue;
        }
        ggml_context * ctx = nullptr;
        ggml_backend_buffer_t buf = nullptr;
        try {
            buf = alloc_kv(hp, n_ctx, mine, direct_->places[p].backend, k_, v_, &ctx, kv_f16, &x_);
        } catch (...) {
            for (ggml_backend_buffer_t b : kv_buffers_) ggml_backend_buffer_free(b);
            for (ggml_context * c : kv_ctx_) ggml_free(c);
            throw;
        }
        kv_ctx_.push_back(ctx);
        kv_buffers_.push_back(buf);
        if (hp.recurrent()) {
            if (!states_) states_.reset(new kept_states);
            states_->add(hp, mine, direct_->places[p].backend, k_, v_);
        }
    }
}

session::~session() {
    drafter_.reset();
    states_.reset();
    direct_.reset();
    for (ggml_backend_buffer_t b : kv_buffers_) {
        ggml_backend_buffer_free(b);
    }
    for (ggml_context * c : kv_ctx_) {
        ggml_free(c);
    }
}

std::vector<float> session::decode(const std::vector<int32_t> & tokens, bool all_logits) {
    if (tokens.empty()) {
        return {};
    }
    check_tokens(m_.hp, tokens);
    if (n_past_ + (int) tokens.size() > n_ctx_) {
        throw std::runtime_error("gpue: the context is full");
    }
    seen_.resize((size_t) n_past_);
    seen_.insert(seen_.end(), tokens.begin(), tokens.end());
    std::vector<float> out = direct_->decode(tokens, n_past_, !all_logits, flash_, seen_);
    n_past_ += (int) tokens.size();
    return out;
}

void session::enable_draft() {
    if (!m_.has_draft()) {
        throw std::runtime_error("gpue: the model has no draft block");
    }
    if (!drafter_) {
        drafter_.reset(new drafter(m_, n_ctx_, draft_threads_, draft_devices_, draft_f16_));
        direct_->want_h = true;
        direct_->forget();
        const auto all = [this] {
            direct_->forget();
            drafter_->forget();
        };
        direct_->before_rebuild = all;
        drafter_->before_rebuild = all;
    }
}

const std::vector<float> & session::hidden() const {
    return direct_->hidden;
}

std::vector<float> session::draft(const std::vector<int32_t> & tokens, const std::vector<float> & h, bool all_logits,
        std::vector<float> * own) {
    if (!drafter_) {
        throw std::runtime_error("gpue: enable_draft was not called");
    }
    if (tokens.empty()) {
        return {};
    }
    check_tokens(m_.hp, tokens);
    if (h.size() != tokens.size() * (size_t) m_.hp.n_act()) {
        throw std::runtime_error("gpue: the draft block needs one hidden row for each token");
    }
    if (n_draft_past_ + (int) tokens.size() > n_ctx_) {
        throw std::runtime_error("gpue: the context is full");
    }
    std::vector<float> out = drafter_->decode(tokens, h, n_draft_past_, !all_logits, flash_, own);
    n_draft_past_ += (int) tokens.size();
    return out;
}

void session::draft_rewind(int n_past) {
    if (n_past < 0 || n_past > n_draft_past_) {
        throw std::runtime_error("gpue: the draft block cannot go to a position it has not read");
    }
    n_draft_past_ = n_past;
}

void session::rewind(int n_past) {
    if (n_past < 0 || n_past > n_past_ || can_rewind(n_past) != n_past) {
        throw std::runtime_error("gpue: cannot rewind to a position that was not read (or, with recurrent layers, not remembered)");
    }
    if (m_.hp.recurrent() && n_past < n_past_) {
        if (n_past == 0) {
            states_->zero();
        } else {
            states_->run(false);
        }
    }
    if (kept_at_ > n_past) {
        kept_at_ = -1;
    }
    n_past_ = n_past;
}

int session::can_rewind(int n_past) const {
    return rewind_to(m_.hp, n_past_, kept_at_, n_past);
}

void session::remember() {
    if (m_.hp.recurrent()) {
        states_->run(true);
        kept_at_ = n_past_;
    }
}

// ---- the staged executor ----

// The experts of one layer, on a device: what a ring slot holds.
struct expert_slot {
    enum state_t { FREE, LOADING, READY };
    ggml_context *        ctx = nullptr;
    ggml_backend_buffer_t buf = nullptr;
    ggml_tensor *         t[6] = {};   // gate, gate bias, up, up bias, down, down bias
    state_t               state = FREE;
    int64_t               job = 0;
    int                   il = -1;
    bool                  discard = false;  // its job failed while it was loading
    int                   holds = -1;       // the layer whose experts are whole in the slot now (-1: none)
};

ggml_tensor ** expert_tensors(layer & l, int i) {
    ggml_tensor ** all[6] = {&l.ffn_gate_exps, &l.ffn_gate_exps_b, &l.ffn_up_exps, &l.ffn_up_exps_b, &l.ffn_down_exps, &l.ffn_down_exps_b};
    return all[i];
}

struct share;
// A stage's hold on its device: says so before it waits, so the keep-awake thread stays out of the way.
struct computing_lock {
    share & sh;
    explicit computing_lock(share & s);
    ~computing_lock();
};

// What the stages on one device share: the scheduler with its compute buffer (one stage computes at a
// time) and the expert ring. Layers may alternate between devices, so that one device computes a layer
// while the other takes in the experts of the next; many stages then sit on each device.
struct share {
    ggml_backend_t             device = nullptr;  // null: the CPU
    ggml_backend_t             cpu    = nullptr;
    ggml_backend_sched_t       sched  = nullptr;
    std::mutex                 compute;
    pinned_io                  io;               // for the worker thread's inputs and outputs
    // the masks of the chunk at work, kept on the device (every layer of a kind uses the same one)
    struct kept_mask {
        ggml_context *        ctx = nullptr;
        ggml_backend_buffer_t buf = nullptr;
        ggml_tensor *         t   = nullptr;
        int64_t               n_past = -1, n_tokens = -1;  // what it holds now (-1: nothing yet)
        void release() {
            if (buf) ggml_backend_buffer_free(buf);
            if (ctx) ggml_free(ctx);
            buf = nullptr; ctx = nullptr; t = nullptr; n_past = n_tokens = -1;
        }
    } masks[2];
    std::vector<char> mask_scratch;

    // The mask on the device, or null when it cannot be kept there (the run then sends its own). n_keys
    // columns for each of the n_tokens queries; f16: in 16-bit, as flash attention reads it (a 32-bit
    // mask would be converted again by every run).
    ggml_tensor * mask(const hparams & hp, int64_t n_past, int64_t n_tokens, int64_t n_keys, bool swa, bool f16) {
        if (device == nullptr) {
            return nullptr;
        }
        const ggml_type type = f16 ? GGML_TYPE_F16 : GGML_TYPE_F32;
        kept_mask & k = masks[swa ? 1 : 0];
        const bool fits = k.t && k.t->type == type && k.t->ne[0] == n_keys && k.t->ne[1] == n_tokens;
        if (fits && k.n_past == n_past && k.n_tokens == n_tokens) {
            return k.t;
        }
        lap clock;
        // while tokens are generated the shape stays (the keys are rounded up) and only the content
        // changes: the memory on the device is kept, not freed and taken again for every token
        if (!fits) {
            k.release();
            ggml_init_params ip = { ggml_tensor_overhead(), nullptr, /*.no_alloc =*/ true };
            k.ctx = ggml_init(ip);
            k.t = ggml_new_tensor_2d(k.ctx, type, n_keys, n_tokens);
            k.buf = ggml_backend_alloc_ctx_tensors(k.ctx, device);
            if (k.buf == nullptr) {
                k.release();
                return nullptr;
            }
        }
        k.n_past = k.n_tokens = -1;
        upload_mask(k.t, io, mask_scratch, hp, n_past, swa);
        k.n_past = n_past;
        k.n_tokens = n_tokens;
        clock.to(run_time_totals().mask_ns);
        return k.t;
    }
    // one thread does the work of all stages on the device, in the order chunks pass through them (the
    // same order the ring loads the experts in); the stages' queues are guarded by work_mutex
    std::thread                worker;
    std::mutex                 work_mutex;
    std::condition_variable    work_ready;
    std::vector<size_t>        stage_ids;        // the stages on this device, in order
    size_t                     at = 0;           // index into stage_ids of the stage that works next
    int64_t                    expected_job = 1; // ... on this chunk
    bool                       stop = false;
    int                        shape_layer = -1;  // a layer whose experts stream here (-1: none)
    // The layers whose experts stay in the ring slots while tokens are generated (pipeline::park): the
    // last streamed layers of the device, one per slot. Those are what a long chunk leaves in the slots.
    std::vector<int>           park_layers;
    bool parks(int il) const {
        return std::find(park_layers.begin(), park_layers.end(), il) != park_layers.end();
    }

    // the expert ring (no slots when nothing on the device streams)
    std::vector<expert_slot>          slots;
    std::deque<std::pair<int64_t, int>> wanted;       // (job, layer) still to load, in the order of use
    std::mutex                        ring_mutex;
    std::condition_variable           ring_changed;
    std::thread                       loader;       // staged experts -> a free slot on the device
    std::thread                       stager;       // RAM -> page-locked staging areas
    // An experiment (GPUE_AWAKE=sleep_ms[,size[,device[,always[,own]]]]): a small kernel on the device between
    // the stages of a token and for half a second after one (always = 1: all the time), so that a card
    // which only works in short bursts keeps its clocks. On the development
    // PC the card with the display fell to its low memory clock while tokens were generated.
    // own = 1: the kernel runs on a second backend of the same device (a stream of its own), so it also
    // runs while the kept graph of a few tokens holds the device for a whole token. With generation on
    // one device (pipeline::generate_on) it then works at the start of a run only (see pipeline::decode).
    std::thread                       awake;
    std::atomic<bool>                 awake_stop{false};
    std::atomic<bool>                 awake_on{true};     // pipeline::keep_awake(false) rests it
    std::atomic<int>                  stages_waiting{0};  // stages that hold or want `compute`
    std::atomic<int64_t>              awake_until{0};     // steady-clock ns; the loop rests after it
    static int64_t now_ns() {
        return std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch()).count();
    }
    void keep_awake(int sleep_ms, int size, bool always, bool own) {
        ggml_backend_t on = device;
        if (own) {
            on = ggml_backend_dev_init(ggml_backend_get_device(device), nullptr);
            if (on == nullptr) {
                return;
            }
        }
        ggml_init_params ip = { ggml_tensor_overhead() * 8 + ggml_graph_overhead(), nullptr, /*.no_alloc =*/ true };
        ggml_context * ctx = ggml_init(ip);
        ggml_tensor * a = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, size, size);
        ggml_set_input(a);
        ggml_tensor * b = ggml_mul_mat(ctx, a, a);
        ggml_set_output(b);
        ggml_cgraph * gf = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf, b);
        ggml_gallocr_t galloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(on));
        if (ggml_gallocr_alloc_graph(galloc, gf)) {
            const std::vector<float> zeros((size_t) size * size, 0.0f);
            {
                std::unique_lock<std::mutex> lock(compute, std::defer_lock);
                if (!own) lock.lock();
                ggml_backend_tensor_set(a, zeros.data(), 0, ggml_nbytes(a));
            }
            while (!awake_stop.load()) {
                // only while tokens are generated (the card would draw its full power all day otherwise)
                if (!awake_on.load() || (!always && now_ns() > awake_until.load())) {
                    std::this_thread::sleep_for(std::chrono::milliseconds(5));
                    continue;
                }
                static const bool through = getenv("GPUE_AWAKE_THROUGH") != nullptr;  // (as before, to compare)
                if (!through && split_busy()) {
                    std::this_thread::yield();  // the experts in RAM are being computed: not now
                    continue;
                }
                if (own) {
                    ggml_backend_graph_compute(on, gf);
                    ggml_backend_synchronize(on);
                } else if (stages_waiting.load() == 0) {
                    // only between stages: without this check a loop with no sleep took the mutex again
                    // right after releasing it, and the stages hardly ever got it
                    std::lock_guard<std::mutex> lock(compute);
                    ggml_backend_graph_compute(device, gf);
                    ggml_backend_synchronize(device);
                } else if (sleep_ms == 0) {
                    std::this_thread::yield();
                }
                if (sleep_ms > 0) {
                    std::this_thread::sleep_for(std::chrono::milliseconds(sleep_ms));
                }
            }
        }
        ggml_gallocr_free(galloc);
        ggml_free(ctx);
        if (own) {
            ggml_backend_free(on);
        }
    }
    bool                              ring_stop = false;
    int                               copy_threads = 8;
    // Page-locked host memory the experts pass through on their way to the device, each area as large
    // as the largest expert tensor (none: the device takes them straight from RAM). With more than one
    // area the next tensor is copied there while the device still takes in the one before, and the
    // next layer while the slot is still at work.
    std::vector<ggml_backend_buffer_t> staging;
    std::vector<int>                  free_staging;
    bool                              staging_locked = false;  // false: the device handed out ordinary memory instead
    struct staged_tensor {
        int64_t      job;
        int          il, i;
        const char * data;
        size_t       size;
        int          area;  // index into staging, -1: data is the model's own memory
        const ggml_tensor * like;  // the model's tensor: its type is what the slot's tensor becomes
    };
    std::deque<staged_tensor>         staged;       // in the order of use
    std::set<int64_t>                 dead;         // failed jobs: what is staged for them is dropped

    static int64_t ns_between(std::chrono::steady_clock::time_point a, std::chrono::steady_clock::time_point b) {
        return (int64_t) std::chrono::duration_cast<std::chrono::nanoseconds>(b - a).count();
    }

    // The stager thread: copies the experts of the next wanted layers into the staging areas.
    void stage_experts(const model & m, pipeline::ring_times & times) {
        using clock = std::chrono::steady_clock;
        for (;;) {
            int64_t job;
            int il;
            {
                std::unique_lock<std::mutex> lock(ring_mutex);
                ring_changed.wait(lock, [&] { return ring_stop || !wanted.empty(); });
                if (ring_stop) {
                    return;
                }
                job = wanted.front().first;
                il = wanted.front().second;
                wanted.pop_front();
            }
            layer from = m.layers[il];
            for (int i = 0; i < 6; i++) {
                const ggml_tensor * src = *expert_tensors(from, i);
                // (a tensor the architecture does not have still takes its turn, with nothing to send:
                // the loader counts the six)
                const size_t size = src ? ggml_nbytes(src) : 0;
                staged_tensor st = { job, il, i, src ? (const char *) src->data : nullptr, size, -1, src };
                times.bytes += (int64_t) size;
                if (!staging.empty() && size > 0) {
                    {
                        std::unique_lock<std::mutex> lock(ring_mutex);
                        ring_changed.wait(lock, [&] { return ring_stop || !free_staging.empty(); });
                        if (ring_stop) {
                            return;
                        }
                        st.area = free_staging.back();
                        free_staging.pop_back();
                    }
                    if (staging_locked) times.staged_bytes += (int64_t) size;
                    const auto t0 = clock::now();
                    // Several threads copy the tensor into page-locked memory; from there the device takes
                    // it at the full speed of its link (a copy from ordinary memory goes through the
                    // driver's own single-threaded staging).
                    char * to = (char *) ggml_backend_buffer_get_base(staging[st.area]);
                    const char * data = st.data;
                    const int n_copy = size >= (64u << 20) ? copy_threads : 1;
                    std::vector<std::thread> copiers;
                    for (int c = 0; c < n_copy; c++) {
                        const size_t from_byte = size * c / n_copy, to_byte = size * (c + 1) / n_copy;
                        copiers.emplace_back([=] { memcpy(to + from_byte, data + from_byte, to_byte - from_byte); });
                    }
                    for (std::thread & t : copiers) {
                        t.join();
                    }
                    st.data = to;
                    times.stage_ns += ns_between(t0, clock::now());
                }
                {
                    std::lock_guard<std::mutex> lock(ring_mutex);
                    staged.push_back(st);
                }
                ring_changed.notify_all();
            }
        }
    }

    // The loader thread: sends the staged experts of the next layer into a free slot.
    void load(std::atomic<int64_t> & loads, pipeline::ring_times & times) {
        using clock = std::chrono::steady_clock;
        expert_slot * slot = nullptr;
        for (;;) {
            staged_tensor st;
            bool skip;
            {
                std::unique_lock<std::mutex> lock(ring_mutex);
                ring_changed.wait(lock, [&] { return ring_stop || !staged.empty(); });
                if (ring_stop) {
                    return;
                }
                st = staged.front();
                staged.pop_front();
                if (st.i == 0) {
                    ring_changed.wait(lock, [&] {
                        if (ring_stop) return true;
                        for (expert_slot & s : slots) if (s.state == expert_slot::FREE) return true;
                        return false;
                    });
                    if (ring_stop) {
                        return;
                    }
                    slot = nullptr;
                    for (expert_slot & s : slots) {
                        if (s.state != expert_slot::FREE) continue;
                        if (slot == nullptr) slot = &s;
                        // (a layer loaded to be parked must not take the slot of another parked one)
                        if (st.job >= 0 || !parks(s.holds)) { slot = &s; break; }
                    }
                    slot->state = expert_slot::LOADING;
                    slot->holds = -1;
                    slot->job = st.job;
                    slot->il = st.il;
                    slot->discard = dead.count(st.job) > 0;
                }
                skip = slot->discard;
            }
            if (!skip) {
                const auto t0 = clock::now();
                if (st.size > 0) {
                    // The layers of a model need not keep their experts in one type (Qwen3.8-Flash-Next
                    // IQ3_XXS mixes four, and its later layers are larger): the slot has room for the
                    // largest, and its tensor takes the type of the layer it holds.
                    ggml_tensor * to = slot->t[st.i];
                    to->type = st.like->type;
                    for (int d = 0; d < GGML_MAX_DIMS; d++) to->nb[d] = st.like->nb[d];
                    ggml_backend_tensor_set(to, st.data, 0, st.size);
                }
                times.upload_ns += ns_between(t0, clock::now());
            }
            {
                std::lock_guard<std::mutex> lock(ring_mutex);
                if (st.area >= 0) {
                    free_staging.push_back(st.area);
                }
                if (st.i == 5) {
                    slot->state = slot->discard ? expert_slot::FREE : expert_slot::READY;
                    slot->holds = slot->discard ? -1 : slot->il;
                    slot = nullptr;
                }
            }
            if (st.i == 5) {
                loads++;
            }
            ring_changed.notify_all();
        }
    }

    // Waits for the slot that holds layer il for this job.
    expert_slot * take(int64_t job, int il) {
        std::unique_lock<std::mutex> lock(ring_mutex);
        expert_slot * found = nullptr;
        ring_changed.wait(lock, [&] {
            for (expert_slot & s : slots) {
                if (s.state == expert_slot::READY && s.job == job && s.il == il) { found = &s; return true; }
            }
            return false;
        });
        return found;
    }

    void give_back(expert_slot * slot) {
        {
            std::lock_guard<std::mutex> lock(ring_mutex);
            slot->state = expert_slot::FREE;
        }
        ring_changed.notify_all();
    }

    // A job failed: nothing of it may stay in the ring.
    void forget(int64_t job) {
        {
            std::lock_guard<std::mutex> lock(ring_mutex);
            dead.insert(job);
            for (auto it = wanted.begin(); it != wanted.end(); ) {
                it = it->first == job ? wanted.erase(it) : it + 1;
            }
            for (expert_slot & s : slots) {
                if (s.job != job) continue;
                if (s.state == expert_slot::READY)   s.state = expert_slot::FREE;
                if (s.state == expert_slot::LOADING) s.discard = true;
            }
        }
        ring_changed.notify_all();
    }
};


// One stage: a run of layers on one device, with its keys and values.
struct pipeline::stage {
    range                      r;
    int                        device = -1;
    std::shared_ptr<share>     sh;
    ggml_context *             kv_ctx = nullptr;
    ggml_backend_buffer_t      kv_buf = nullptr;
    std::deque<pipeline::job>  queue;          // work waiting for this stage, in order
    std::vector<int>           stream_layers;  // layers of the stage whose experts are in RAM and stream

    bool streams(int il) const {
        return std::find(stream_layers.begin(), stream_layers.end(), il) != stream_layers.end();
    }
};

// Generation on one device (pipeline::generate_on).
struct pipeline::gen_plan {
    int                         device = -1;
    share *                     sh     = nullptr;  // of that device
    std::vector<small_set>      twin;              // per layer: copies of the small weights on the device (null: none)
    std::vector<ggml_tensor *>  k, v;              // per layer: the keys and values generation uses
    std::vector<int>            where;             // per layer and the output: the device that computes it in generation
    std::vector<int>            moved;             // the layers that have a twin
    ggml_context *              w_ctx  = nullptr;
    ggml_backend_buffer_t       w_buf  = nullptr;
    ggml_context *              kv_ctx = nullptr;
    ggml_backend_buffer_t       kv_buf = nullptr;
    // How many rows of the moved layers' keys and values are current in the twins, and how many where
    // the layers were placed: generated tokens are written to the twins only, long chunks to the
    // placed ones only, and the missing rows are copied over when the other side is used next.
    int64_t                     twin_rows = 0, home_rows = 0;

    ~gen_plan() {
        if (w_buf)  ggml_backend_buffer_free(w_buf);
        if (w_ctx)  ggml_free(w_ctx);
        if (kv_buf) ggml_backend_buffer_free(kv_buf);
        if (kv_ctx) ggml_free(kv_ctx);
    }
};

// The shares of a pipeline, each once.
template <class stages_t>
static std::vector<share *> shares_of(const stages_t & stages) {
    std::vector<share *> out;
    for (auto & s : stages) {
        if (s->sh && std::find(out.begin(), out.end(), s->sh.get()) == out.end()) {
            out.push_back(s->sh.get());
        }
    }
    return out;
}

pipeline::pipeline(const model & m, int n_ctx, int n_threads, const std::vector<ggml_backend_t> & devices, bool op_offload,
        int ring_slots, int min_batch, bool kv_f16, int state_back)
        : m_(m), n_ctx_(n_ctx), ring_slots_(ring_slots), min_batch_(min_batch), n_threads_(n_threads > 0 ? n_threads : 1) {
    if (state_back < 1 || state_back > 2) {
        throw std::runtime_error("gpue: the states are kept one or two tokens back");
    }
    state_back_ = state_back;
    draft_f16_ = kv_f16;
    devices_ = devices;
    op_offload_ = op_offload;
    if (n_ctx <= 0) {
        throw std::runtime_error("gpue: the context size must be positive");
    }
    const hparams & hp = m.hp;
    k_.assign(hp.n_layer, nullptr);
    x_.assign(hp.n_layer, nullptr);
    v_.assign(hp.n_layer, nullptr);

    // cut the layers where the device changes; the output goes with the last layer if it is on the same device
    for (int il = 0; il <= hp.n_layer; ) {
        const int dev = device_of(m, il);
        int end = il;
        while (end < hp.n_layer && device_of(m, end) == dev) {
            end++;
        }
        const bool head = end == hp.n_layer && (il == hp.n_layer || device_of(m, hp.n_layer) == dev);
        std::unique_ptr<stage> s(new stage());
        s->r.l0 = il;
        s->r.l1 = std::min(end, hp.n_layer);
        s->r.embd = il == 0;
        s->r.head = head;
        s->device = dev;
        stages_.push_back(std::move(s));
        if (head) {
            break;
        }
        il = end == il ? il + 1 : end;
    }

    try {
        std::vector<std::shared_ptr<share>> by_device(devices.size());
        for (auto & s : stages_) {
            if (s->device >= 0 && by_device.at(s->device)) {
                s->sh = by_device[s->device];
            } else {
                s->sh = std::make_shared<share>();
                s->sh->cpu = ggml_backend_cpu_init();
                ggml_backend_cpu_set_n_threads(s->sh->cpu, n_threads > 0 ? n_threads : 1);
                std::vector<ggml_backend_t> backends;
                if (s->device >= 0) {
                    s->sh->device = devices.at(s->device);
                    s->sh->io.host = ggml_backend_dev_host_buffer_type(ggml_backend_get_device(s->sh->device));
                    // taken now, for a whole context of activations: page-locked memory is slow to get once
                    // RAM is nearly full (a caller may read the weights into RAM after this)
                    s->sh->io.room(std::max<size_t>(4u << 20, (size_t) n_ctx * (size_t) hp.n_act() * sizeof(float)));
                    backends.push_back(s->sh->device);
                    by_device[s->device] = s->sh;
                }
                backends.push_back(s->sh->cpu);
                s->sh->sched = ggml_backend_sched_new(backends.data(), nullptr, (int) backends.size(), graph_max_nodes(hp), false, op_offload);
            }
            share & sh = *s->sh;
            std::vector<int> layers;
            for (int il = s->r.l0; il < s->r.l1; il++) {
                layers.push_back(il);
            }
            if (!layers.empty()) {
                s->kv_buf = alloc_kv(hp, n_ctx, layers, sh.device ? sh.device : sh.cpu, k_, v_, &s->kv_ctx, kv_f16, &x_, state_back_);
                if (hp.recurrent()) {
                    if (!states_) states_.reset(new kept_states);
                    states_->add(hp, layers, sh.device ? sh.device : sh.cpu, k_, v_);
                }
            }
            // the expert ring: for layers of a device stage whose experts stayed in the file mapping
            if (ring_slots > 0 && s->device >= 0) {
                for (int il : layers) {
                    if (m.in_file_buffer(m.layers[il].ffn_up_exps)) {
                        s->stream_layers.push_back(il);
                        sh.shape_layer = il;
                    }
                }
            }
        }
        for (share * shp : shares_of(stages_)) {
            share & sh = *shp;
            if (sh.shape_layer < 0) {
                continue;
            }
            layer shape = m.layers[sh.shape_layer];
            sh.slots.resize(ring_slots);
            std::vector<int> streamed;
            {
                for (auto & s : stages_) {
                    if (s->sh.get() == shp) {
                        streamed.insert(streamed.end(), s->stream_layers.begin(), s->stream_layers.end());
                    }
                }
                std::sort(streamed.begin(), streamed.end());
                const size_t n_park = std::min(streamed.size(), sh.slots.size());
                sh.park_layers.assign(streamed.end() - n_park, streamed.end());
            }
            for (expert_slot & slot : sh.slots) {
                ggml_init_params ip = { ggml_tensor_overhead() * 6, nullptr, /*.no_alloc =*/ true };
                slot.ctx = ggml_init(ip);
                for (int i = 0; i < 6; i++) {
                    // (room for the largest of the layers that stream here: their types can differ)
                    ggml_tensor * like = *expert_tensors(shape, i);
                    for (int il : streamed) {
                        layer other = m.layers[il];
                        ggml_tensor * t = *expert_tensors(other, i);
                        if (t == nullptr || like == nullptr) continue;
                        for (int d = 0; d < GGML_MAX_DIMS; d++) {
                            if (t->ne[d] != like->ne[d]) throw std::runtime_error("gpue: the experts of the layers differ in shape");
                        }
                        if (ggml_nbytes(t) > ggml_nbytes(like)) like = t;
                    }
                    slot.t[i] = like ? ggml_dup_tensor(slot.ctx, like) : nullptr;
                }
                slot.buf = ggml_backend_alloc_ctx_tensors(slot.ctx, sh.device);
                if (slot.buf == nullptr) {
                    throw std::runtime_error("gpue: no room on the device for the expert ring");
                }
                ggml_backend_buffer_set_usage(slot.buf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
            }
            // page-locked staging areas, each as large as the largest of the six tensors, if the device
            // offers such memory
            ggml_backend_buffer_type_t host = ggml_backend_dev_host_buffer_type(ggml_backend_get_device(sh.device));
            if (host != nullptr) {
                size_t largest = 0;
                for (int i = 0; i < 6; i++) {
                    if (sh.slots[0].t[i]) largest = std::max(largest, ggml_nbytes(sh.slots[0].t[i]));
                }
                const char * asked = getenv("GPUE_RING_STAGING");
                const int n_areas = std::max(1, asked ? atoi(asked) : 3);
                for (int a = 0; a < n_areas; a++) {
                    ggml_backend_buffer_t area = ggml_backend_buft_alloc_buffer(host, largest);
                    if (area == nullptr) {
                        break;  // none at all: copy directly
                    }
                    // (the CUDA backend falls back to an ordinary CPU buffer without saying so when it
                    // cannot lock pages; the type of the buffer it returns tells the two apart)
                    const bool locked = ggml_backend_buffer_get_type(area) == host;
                    if (a > 0 && !locked) {
                        ggml_backend_buffer_free(area);  // more ordinary memory would not help
                        break;
                    }
                    sh.staging_locked = locked;
                    sh.free_staging.push_back((int) sh.staging.size());
                    sh.staging.push_back(area);
                }
            }
        }
        if (const char * asked = getenv("GPUE_PARK")) {
            park_ = atoi(asked);
        }
        // a few tokens (generation) go through one graph over all layers, kept from token to token
        small_.reset(new direct(m, n_threads, devices, op_offload, k_, v_));
        small_->x = &x_;
        for (auto & s : stages_) {
            if (s->device >= 0) {
                small_->places.at(s->device).io = &s->sh->io;  // already page-locked
            }
        }
    } catch (...) {
        release();
        throw;
    }
    for (share * sh : shares_of(stages_)) {
        if (!sh->slots.empty()) {
            sh->stager = std::thread([this, sh] { sh->stage_experts(m_, ring_times_); });
            sh->loader = std::thread([this, sh] { sh->load(ring_loads_, ring_times_); });
        }
    }
    for (size_t i = 0; i < stages_.size(); i++) {
        stages_[i]->sh->stage_ids.push_back(i);
        stages_[i]->sh->expected_job = next_id_;
    }
    for (share * sh : shares_of(stages_)) {
        const size_t first = sh->stage_ids[0];
        sh->worker = std::thread([this, first] { work(first); });
    }
    if (const char * asked = getenv("GPUE_AWAKE")) {
        int sleep_ms = 5, size = 512, only = -1, always = 0, own = 0;
        sscanf(asked, "%d,%d,%d,%d,%d", &sleep_ms, &size, &only, &always, &own);
        int index = 0;
        for (share * sh : shares_of(stages_)) {
            if (sh->device != nullptr && (only < 0 || only == index)) {
                sh->awake = std::thread([sh, sleep_ms, size, always, own] {
                    split_keep_off();  // (it works without a pause: not on a processor that computes experts)
                    sh->keep_awake(std::max(0, sleep_ms), std::max(16, size), always != 0, own != 0);
                });
            }
            index++;
        }
    }
}

void pipeline::release() {
    small_more_.clear();
    small_.reset();
    gen_.reset();
    for (share * sh : shares_of(stages_)) {
        for (expert_slot & slot : sh->slots) {
            if (slot.buf) ggml_backend_buffer_free(slot.buf);
            if (slot.ctx) ggml_free(slot.ctx);
        }
        sh->slots.clear();
        for (ggml_backend_buffer_t area : sh->staging) ggml_backend_buffer_free(area);
        sh->staging.clear();
        sh->free_staging.clear();
        sh->io.release();
        sh->masks[0].release();
        sh->masks[1].release();
        if (sh->sched) ggml_backend_sched_free(sh->sched);
        if (sh->cpu)   ggml_backend_free(sh->cpu);
        sh->sched = nullptr;
        sh->cpu = nullptr;
    }
    for (auto & s : stages_) {
        if (s->kv_buf) ggml_backend_buffer_free(s->kv_buf);
        if (s->kv_ctx) ggml_free(s->kv_ctx);
    }
    stages_.clear();
}

pipeline::~pipeline() {
    drafter_.reset();
    backs_.reset();
    states_.reset();
    if (!stages_.empty()) {
        for (share * sh : shares_of(stages_)) {
            if (sh->worker.joinable()) {
                {
                    std::lock_guard<std::mutex> lock(sh->work_mutex);
                    sh->stop = true;
                }
                sh->work_ready.notify_all();
                sh->worker.join();
            }
            if (sh->loader.joinable()) {
                {
                    std::lock_guard<std::mutex> lock(sh->ring_mutex);
                    sh->ring_stop = true;
                }
                sh->ring_changed.notify_all();
                sh->loader.join();
                if (sh->stager.joinable()) sh->stager.join();
            }
            if (sh->awake.joinable()) {
                sh->awake_stop = true;
                sh->awake.join();
            }
        }
    }
    release();
}

int pipeline::n_stages() const {
    return (int) stages_.size();
}

void pipeline::push(size_t i, job && j) {
    if (i == stages_.size()) {
        std::lock_guard<std::mutex> lock(done_mutex_);
        done_.push_back(std::move(j));
        done_ready_.notify_one();
        return;
    }
    stage & s = *stages_[i];
    if (i == 0 && !j.stop && j.error.empty()) {
        // the experts of every stage can start to load now, in the order of use on each device: a device
        // takes in the next layer's experts while another device still computes the layer before
        for (auto & later : stages_) {
            if (!streams(*later, j)) {
                continue;
            }
            share & sh = *later->sh;
            {
                std::lock_guard<std::mutex> lock(sh.ring_mutex);
                for (int il : later->stream_layers) {
                    sh.wanted.emplace_back(j.id, il);
                }
            }
            sh.ring_changed.notify_all();
        }
    }
    {
        std::lock_guard<std::mutex> lock(s.sh->work_mutex);
        s.queue.push_back(std::move(j));
    }
    s.sh->work_ready.notify_all();
}

// Whether stage s computes this job's experts on its device, from the ring.
bool pipeline::streams(const stage & s, const job & j) const {
    if (s.stream_layers.empty()) {
        return false;
    }
    return (int) j.tokens.size() >= min_batch_;  // (the tokens stay with the job through all stages)
}

// The thread of the device that stage `first` is on: takes the chunks in order through its stages,
// computes their layers and hands the results on.
computing_lock::computing_lock(share & s) : sh(s) {
    sh.stages_waiting++;
    // The keep-awake thread holds the device for well under a millisecond at a time. Sleeping on the mutex
    // until it lets go cost about a millisecond per stage on the development PC (every core was busy, so
    // the wake-up came late); trying again right away costs nothing when the device is free.
    if (sh.awake.joinable()) {
        while (!sh.compute.try_lock()) {
            std::this_thread::yield();
        }
        return;
    }
    sh.compute.lock();
}
computing_lock::~computing_lock() {
    sh.compute.unlock();
    sh.stages_waiting--;
}

void pipeline::work(size_t first) {
    share & sh = *stages_[first]->sh;
    for (;;) {
        job j;
        size_t i = 0;
        {
            // the next chunk in order for the next stage in order: a chunk goes through all stages of the
            // device before the next chunk starts on it
            std::unique_lock<std::mutex> lock(sh.work_mutex);
            sh.work_ready.wait(lock, [&] {
                if (sh.stop) return true;
                const stage & next = *stages_[sh.stage_ids[sh.at]];
                return !next.queue.empty() && next.queue.front().id == sh.expected_job;
            });
            if (sh.stop) {
                return;
            }
            i = sh.stage_ids[sh.at];
            j = std::move(stages_[i]->queue.front());
            stages_[i]->queue.pop_front();
            if (++sh.at == sh.stage_ids.size()) {
                sh.at = 0;
                sh.expected_job++;
            }
        }
        stage & s = *stages_[i];
        if (j.error.empty()) {
            try {
                kv_view kv;
                kv.k = &k_;
                kv.v = &v_;
                kv.x = &x_;
                kv.n_past = j.n_past;
                kv.flash = flash_;
                kv.seen = &seen_;
                kv.back = backs_ && j.tokens.size() >= 2 && j.tokens.size() <= 3;
                for (int il = s.r.l0; il < s.r.l1; il++) {
                    if (m_.hp.recr(il) || m_.hp.qsa_ratio > 0) continue;  // (no keys to mask, or a mask of the layer's own making)
                    ggml_tensor *& kept = m_.hp.is_swa[il] ? kv.mask_swa : kv.mask_full;
                    if (kept == nullptr) {
                        kept = s.sh->mask(m_.hp, j.n_past, (int64_t) j.tokens.size(), keys_of(m_.hp, kv, (int64_t) j.tokens.size()),
                                m_.hp.is_swa[il], flash_);
                    }
                }
                if (!streams(s, j)) {
                    computing_lock computing(*s.sh);
                    j.act = run(m_, s.sh->sched, j.tokens, j.act, kv, j.last_only, s.r, nullptr, &s.sh->io, &j.act,
                            drafter_ ? &j.hidden : nullptr);
                } else {
                    // layer by layer, so each streamed layer can take its experts from the ring
                    for (int il = s.r.l0; il < s.r.l1; il++) {
                        range one;
                        one.l0 = il;
                        one.l1 = il + 1;
                        one.embd = s.r.embd && il == s.r.l0;
                        one.head = s.r.head && il == s.r.l1 - 1;
                        if (!s.streams(il)) {
                            computing_lock computing(*s.sh);
                            j.act = run(m_, s.sh->sched, j.tokens, j.act, kv, j.last_only, one, nullptr, &s.sh->io, &j.act,
                                    drafter_ ? &j.hidden : nullptr);
                            continue;
                        }
                        lap waiting;
                        expert_slot * slot = s.sh->take(j.id, il);
                        waiting.to(run_time_totals().slot_ns);
                        layer l = m_.layers[il];
                        for (int t = 0; t < 6; t++) {
                            *expert_tensors(l, t) = slot->t[t];
                        }
                        try {
                            lap entering;
                            computing_lock computing(*s.sh);
                            entering.to(run_time_totals().device_ns);
                            j.act = run(m_, s.sh->sched, j.tokens, j.act, kv, j.last_only, one, &l, &s.sh->io, &j.act,
                                    drafter_ ? &j.hidden : nullptr);
                        } catch (...) {
                            s.sh->give_back(slot);
                            throw;
                        }
                        s.sh->give_back(slot);
                    }
                }
            } catch (const std::exception & e) {
                j.error = e.what();  // later stages pass it on untouched
                for (share * sh : shares_of(stages_)) {
                    if (!sh->slots.empty()) {
                        sh->forget(j.id);
                    }
                }
            }
        }
        push(i + 1, std::move(j));
    }
}

std::vector<float> pipeline::decode(const std::vector<int32_t> & tokens, int chunk, bool all_logits) {
    if (tokens.empty()) {
        return {};
    }
    check_tokens(m_.hp, tokens);
    const int n = (int) tokens.size();
    if (n_past_ + n > n_ctx_) {
        throw std::runtime_error("gpue: the context is full");
    }
    if (chunk <= 0) {
        chunk = n;
    }
    seen_.resize((size_t) n_past_);
    seen_.insert(seen_.end(), tokens.begin(), tokens.end());
    // A chunk too short to stream experts for (generated tokens, a short further question): nothing can
    // overlap, and the workers are idle (decode returns only when all its chunks are through), so the
    // work is done right here.
    const bool few = chunk >= n && n < min_batch_ && getenv("GPUE_NO_INLINE") == nullptr;
    const int64_t token_before = last_token_ns_;  // when the generated token before this one was through (0: none)
    last_token_ns_ = 0;
    // With the draft block, two or three tokens also leave the states before the last of them (step_back).
    const bool back = backs_ && n >= 2 && n <= 3 && chunk >= n;
    back_at_ = -1;
    if (few) {
        // (more than 64 tokens with all their logits asked for: those would not fit on a device)
        if (small_ && n <= small_max_ && (n <= 64 || !all_logits) && getenv("GPUE_SMALL_STAGED") == nullptr) {
            // all layers in one graph that is kept from token to token (see `direct`); every device is
            // held meanwhile, so the keep-awake thread stays out
            std::vector<std::unique_ptr<computing_lock>> held;
            const int64_t now = share::now_ns();
            for (share * sh : shares_of(stages_)) {
                if (!gen_) {
                    sh->awake_until = now + 500 * 1000000ll;  // (only one on its own backend runs meanwhile)
                }
                held.emplace_back(new computing_lock(*sh));
            }
            if (gen_ && n == 1 && (token_before == 0 || now - token_before > 1000 * 1000000ll)) {
                // The first token of a run on the generation device. With the attention gathered on it
                // the card keeps its clocks through a run when it enters the run with them up, and stays
                // low when it enters low (development PC: 10.2 against 7.8 tokens/s; after a short
                // further question it entered low in every turn). So a keep-awake thread on its own
                // backend (GPUE_AWAKE with own = 1) works at the start of a run only: all through the
                // run it took more from the card than it gave (7.5 tokens/s).
                static const int kick_ms = getenv("GPUE_KICK_MS") ? atoi(getenv("GPUE_KICK_MS")) : 2000;
                gen_->sh->awake_until = now + (int64_t) kick_ms * 1000000ll;
                last_kick_ns_ = now;
            } else if (gen_ && n == 1) {
                // Further into a run: an experiment (off unless GPUE_KICK_EVERY_MS is set). In a short
                // conversation the card dropped its clocks about 10 s into an answer; this sets the
                // thread to work again for GPUE_KICK_AGAIN_MS (500) every GPUE_KICK_EVERY_MS.
                static const int every_ms = getenv("GPUE_KICK_EVERY_MS") ? atoi(getenv("GPUE_KICK_EVERY_MS")) : 0;
                static const int again_ms = getenv("GPUE_KICK_AGAIN_MS") ? atoi(getenv("GPUE_KICK_AGAIN_MS")) : 500;
                if (every_ms > 0 && now - last_kick_ns_ > (int64_t) every_ms * 1000000ll) {
                    gen_->sh->awake_until = now + (int64_t) again_ms * 1000000ll;
                    last_kick_ns_ = now;
                }
            }
            try {
                // with the draft block a step reads two or three tokens: each count has a kept graph of its own
                direct & sm = n >= 2 && n - 2 < (int) small_more_.size() ? *small_more_[(size_t) n - 2] : *small_;
                if (split_on()) {
                    // the experts of a generated token have threads of their own then (split.h); ggml's would
                    // only wait beside them, on the same processors
                    ggml_backend_cpu_set_n_threads(sm.cpu, n <= SPLIT_TOKENS ? 1 : n_threads_);
                } else if (gen_threads_ > 0 && gen_threads_ < n_threads_) {
                    ggml_backend_cpu_set_n_threads(sm.cpu, n <= SPLIT_TOKENS ? gen_threads_ : n_threads_);
                }
                const int64_t t_before = share::now_ns();
                park();
                if (gen_) {
                    sync_kv(true);
                }
                const int64_t t_graph = share::now_ns(), experts_before = split_ns();
                std::vector<float> out = sm.decode(tokens, n_past_, !all_logits, flash_, seen_);
                if (drafter_) {
                    hidden_add(n_past_, tokens, sm.hidden);
                }
                if (n <= SPLIT_TOKENS) {
                    token_times_.tokens++;
                    token_times_.before_ns += t_graph - t_before;
                    token_times_.graph_ns  += share::now_ns() - t_graph;
                    token_times_.expert_ns += split_ns() - experts_before;
                }
                n_past_ += n;
                if (gen_) {
                    gen_->twin_rows = n_past_;
                }
                if (n == 1) {
                    last_token_ns_ = share::now_ns();
                }
                if (back && sm.back) {
                    back_at_ = n_past_ - 1;
                    back_n_  = std::min(n - 1, state_back_);
                }
                return out;
            } catch (const std::exception & e) {
                // (for example no room on a device for the graph's memory) the stages below still work:
                // they write the same rows of the caches again
                fprintf(stderr, "gpue: the kept graph cannot be used for %d tokens (%s); going stage by stage\n", n, e.what());
                small_max_ = n > 64 ? 64 : 0;  // (a long chunk did not fit: a few tokens still may)
            }
        }
    }
    if (small_) {
        // The stages run from here on, and they free memory on their devices (a mask of another shape, a
        // larger compute buffer). A llama.cpp rpc-server drops every graph it keeps when one of its
        // buffers is freed, and the kept graph would then ask it to compute one it no longer has: the
        // server closes the connection ("graph with uid N not found"; three cards, a second long prompt
        // of another length, experiment 74). So the kept graph is built again for the next few tokens.
        small_->forget();
        for (auto & more : small_more_) more->forget();
        if (drafter_) drafter_->forget();
    }
    if (few && n <= 64) {
        // Stage by stage (GPUE_SMALL_STAGED=1 asks for this): the stages run one after the other.
        // Handing such a job from worker thread to worker thread cost more than computing it (36
        // stages: about 60 ms per token on the development PC).
        kv_home();
        std::vector<float> act, hid;
        for (share * sh : shares_of(stages_)) {
            sh->awake_until = share::now_ns() + 500 * 1000000ll;
        }
        for (auto & stage_ptr : stages_) {
            stage & s = *stage_ptr;
            kv_view kv;
            kv.k = &k_;
            kv.v = &v_;
            kv.x = &x_;
            kv.n_past = n_past_;
            kv.flash = flash_;
            kv.seen = &seen_;
            kv.back = back;
            for (int il = s.r.l0; il < s.r.l1; il++) {
                if (m_.hp.recr(il) || m_.hp.qsa_ratio > 0) continue;
                ggml_tensor *& kept = m_.hp.is_swa[il] ? kv.mask_swa : kv.mask_full;
                if (kept == nullptr) {
                    kept = s.sh->mask(m_.hp, n_past_, n, keys_of(m_.hp, kv, n), m_.hp.is_swa[il], flash_);
                }
            }
            computing_lock computing(*s.sh);
            lap whole;
            act = run(m_, s.sh->sched, tokens, act, kv, !all_logits, s.r, nullptr, &s.sh->io, &act, drafter_ ? &hid : nullptr);
            if (s.device >= 0 && s.device < 2) {
                const int kind = 2 * s.device + (s.stream_layers.empty() ? 0 : 1);
                whole.to(run_time_totals().small_ns[kind]);
                run_time_totals().small_n[kind]++;
            }
        }
        if (drafter_) {
            hidden_add(n_past_, tokens, hid);
        }
        n_past_ += n;
        if (gen_) {
            gen_->home_rows = n_past_;
        }
        if (back) {
            back_at_ = n_past_ - 1;
            back_n_  = std::min(n - 1, state_back_);
        }
        return act;
    }
    kv_home();
    chunk = fitting_chunk(n, chunk, all_logits);
    // every chunk enters the first stage at once; each stage works through them in order, so a later
    // stage computes one chunk while the stages before it compute the next ones
    int n_chunks = 0;
    for (int from = 0; from < n; from += chunk, n_chunks++) {
        job j;
        j.tokens.assign(tokens.begin() + from, tokens.begin() + std::min(n, from + chunk));
        j.n_past = n_past_ + from;
        // without all_logits only the last chunk's last token is asked for; the chunks before it must not
        // compute logits for all their tokens either (4096 tokens x the vocabulary is gigabytes on the device)
        j.last_only = !all_logits;
        j.id = next_id_++;
        push(0, std::move(j));
    }
    std::vector<float> out;
    std::string error;
    for (int c = 0; c < n_chunks; c++) {
        job j;
        {
            std::unique_lock<std::mutex> lock(done_mutex_);
            done_ready_.wait(lock, [this] { return !done_.empty(); });
            j = std::move(done_.front());
            done_.pop_front();
        }
        if (!j.error.empty() && error.empty()) {
            error = j.error;
        }
        if (drafter_ && error.empty()) {
            // the draft block reads the chunk right away, so only one chunk's rows are held at a time
            try {
                const int end = (int) j.n_past + (int) j.tokens.size();
                hidden_add((int) j.n_past, j.tokens, j.hidden);
                draft_read(std::vector<int32_t>(seen_.begin(), seen_.begin() + end), end);
                // (the stages free memory on their devices as the next chunks pass: as for the kept graph
                // of a few tokens, a llama.cpp rpc-server then no longer has the block's graph)
                drafter_->forget();
            } catch (const std::exception & e) {
                error = e.what();
            }
        }
        if (all_logits) {
            out.insert(out.end(), j.act.begin(), j.act.end());
        } else if (c == n_chunks - 1) {
            out = std::move(j.act);
        }
    }
    if (!error.empty()) {
        throw std::runtime_error(error);
    }
    n_past_ += n;
    if (gen_) {
        gen_->home_rows = n_past_;
    }
    if (back) {
        back_at_ = n_past_ - 1;
        back_n_  = std::min(n - 1, state_back_);
    }
    return out;
}

// Whether the graphs of a chunk of `count` tokens at position `at` get their memory on every device.
// Nothing is computed, and the memory stays with each device's scheduler.
bool pipeline::fits(int count, int64_t at, bool last_only) {
    job j;
    j.tokens.assign((size_t) count, 0);
    j.n_past = at;
    std::vector<float> none, hid;
    for (auto & stage_ptr : stages_) {
        stage & s = *stage_ptr;
        kv_view kv;
        kv.k = &k_;
        kv.v = &v_;
        kv.x = &x_;
        kv.n_past = at;
        kv.flash = flash_;
        kv.seen = &seen_;
        kv.back = backs_ && count >= 2 && count <= 3;
        for (int il = s.r.l0; il < s.r.l1; il++) {
            if (m_.hp.recr(il) || m_.hp.qsa_ratio > 0) continue;
            ggml_tensor *& kept = m_.hp.is_swa[il] ? kv.mask_swa : kv.mask_full;
            if (kept == nullptr) {
                kept = s.sh->mask(m_.hp, at, count, keys_of(m_.hp, kv, count), m_.hp.is_swa[il], flash_);
            }
        }
        if (!streams(s, j)) {
            try {
                computing_lock computing(*s.sh);
                run(m_, s.sh->sched, j.tokens, none, kv, last_only, s.r, nullptr, &s.sh->io, nullptr, drafter_ ? &hid : nullptr, count);
            } catch (const no_room &) {
                return false;
            }
            continue;
        }
        // Layer by layer, as the stage's thread computes such a chunk. The ring's slots have their memory
        // since the ring was made, but the graph of each layer takes its own with the chunk and the keys,
        // like any other: a 4251-token prompt in one chunk at context 32768 asked a card for 1251 MiB
        // that it did not have, and the request ended there (two 8 GB cards, 43 layers' experts in RAM,
        // experiment 141). The experts of a streamed layer stand in a slot for the probe: tensors of the
        // layer's own type over a slot's memory, which is not read or written (the loader may be filling
        // that slot meanwhile, and gives the slot's own tensors the type of what it loads).
        ggml_init_params ip = { ggml_tensor_overhead() * 6, nullptr, /*.no_alloc =*/ true };
        for (int il = s.r.l0; il < s.r.l1; il++) {
            range one;
            one.l0 = il;
            one.l1 = il + 1;
            one.embd = s.r.embd && il == s.r.l0;
            one.head = s.r.head && il == s.r.l1 - 1;
            layer l = m_.layers[il];
            ggml_context * stand_ins = nullptr;
            if (s.streams(il) && !s.sh->slots.empty()) {
                stand_ins = ggml_init(ip);
                for (int t = 0; t < 6; t++) {
                    ggml_tensor ** own = expert_tensors(l, t);
                    const ggml_tensor * in_slot = s.sh->slots[0].t[t];
                    if (*own == nullptr || in_slot == nullptr) {
                        continue;
                    }
                    ggml_tensor * stand_in = ggml_dup_tensor(stand_ins, *own);
                    stand_in->buffer = in_slot->buffer;
                    stand_in->data = in_slot->data;
                    *own = stand_in;
                }
            }
            bool room = true;
            try {
                computing_lock computing(*s.sh);
                run(m_, s.sh->sched, j.tokens, none, kv, last_only, one, stand_ins ? &l : nullptr, &s.sh->io, nullptr,
                        drafter_ ? &hid : nullptr, count);
            } catch (const no_room &) {
                room = false;
            } catch (...) {
                if (stand_ins) ggml_free(stand_ins);
                throw;
            }
            if (stand_ins) ggml_free(stand_ins);
            if (!room) {
                return false;
            }
        }
    }
    return true;
}

// The chunk to read n tokens in from here: `chunk`, or the largest half, quarter, ... of it whose graphs
// get their memory on every device.
//
// A chunk's graph takes memory on its device with the chunk's size and with the keys it attends over,
// so the last chunk of a long prompt takes the most, and a device that had room for the first chunks may
// have none for it. Found out in the middle of the prompt, that ended the request: the layers before
// had moved their states on by then (two 8 GB cards, a 12000-token prompt in chunks of 1024 at context
// 16384, experiment 114; llama.cpp read it). So the last chunk's graphs are given their memory first, on
// every device, before anything is computed; the chunks before it need no more and find it there. When a
// device has no room, the prompt is read in smaller chunks: slower (under --min-batch the experts in RAM
// are computed by the CPU), but read. GPUE_NO_CHUNK_FIT=1 turns this off.
int pipeline::fitting_chunk(int n, int chunk, bool all_logits) {
    if (getenv("GPUE_NO_CHUNK_FIT") != nullptr) {
        return chunk;
    }
    static const int least = 32;
    for (int c = std::min(chunk, n);; c /= 2) {
        // as many tokens as a whole chunk, ending where the prompt ends: no chunk has more tokens or more keys
        if (fits(c, (int64_t) n_past_ + n - c, !all_logits)) {
            if (c < std::min(chunk, n)) {
                fprintf(stderr, "gpue: a chunk of %d tokens at position %d does not fit on a device; reading %d at a time\n",
                        std::min(chunk, n), n_past_ + n - std::min(chunk, n), c);
                return c;
            }
            return chunk;
        }
        if (c / 2 < least) {
            throw no_room("gpue: cannot allocate the graph");
        }
    }
}

int pipeline::can_rewind(int n_past) const {
    return rewind_to(m_.hp, n_past_, kept_at_, n_past);
}

void pipeline::remember() {
    if (m_.hp.recurrent()) {
        // The copies are a graph on each state's device: the keep-awake thread must not synchronize that
        // device while CUDA records it (gpue-server with Qwen3.5-9B on one card and GPUE_AWAKE ended on
        // "operation not permitted when stream is capturing" in the warm-up, the E5, 2026-12-04).
        std::vector<std::unique_ptr<computing_lock>> held;
        for (share * sh : shares_of(stages_)) {
            held.emplace_back(new computing_lock(*sh));
        }
        states_->run(true);
        kept_at_ = n_past_;
    }
    if (drafter_ && m_.hp.recurrent() && n_past_ > 0) {
        // The block reads up to here now, so that its cache holds this position too. It otherwise reads a
        // prompt of a few tokens only when the first guess is asked for, and a request that asks for no
        // guess (one token: a warm-up) left it behind: every later answer that went on from this position
        // was then made without guesses, since the rows the block had not read were gone (seen through
        // `up`, whose warm-up reads the start of the chat template; experiment 110).
        draft_read(std::vector<int32_t>(seen_.begin(), seen_.begin() + n_past_), n_past_);
        kept_h_ = hidden_row(n_past_ - 1);
    }
}

// ---- the draft block in the pipeline ----
//
// The pipeline keeps the rows the block has yet to read (h_rows_: the hidden rows of positions h_base_ on,
// each with the token of its position; position -1 is a row of zeros) and the tokens of the positions the
// block's cache holds (draft_seen_). A position of the cache is good for a sequence of tokens when the
// tokens up to it are the same, so going back needs no bookkeeping: draft_read writes the positions from
// the first that differs.

void pipeline::enable_draft() {
    if (!m_.has_draft()) {
        throw std::runtime_error("gpue: the model has no draft block");
    }
    if (gen_) {
        throw std::runtime_error("gpue: the draft block is not used together with generation on one device");
    }
    if (drafter_) {
        return;
    }
    if (n_past_ != 0) {
        throw std::runtime_error("gpue: enable the draft block before the first token is read");
    }
    if (backs_) {
        throw std::runtime_error("gpue: enable the draft block before the steps alone");
    }
    drafter_.reset(new drafter(m_, n_ctx_, n_threads_, devices_, draft_f16_));
    if (getenv("GPUE_DRAFT_STEP") != nullptr) {
        draft_step_ = std::max(4, atoi(getenv("GPUE_DRAFT_STEP")));
    }
    enable_steps();
    hidden_zero();
}

void pipeline::enable_steps() {
    if (backs_) {
        return;
    }
    if (gen_) {
        throw std::runtime_error("gpue: steps of several tokens are not used together with generation on one device");
    }
    if (n_past_ != 0) {
        throw std::runtime_error("gpue: enable the steps before the first token is read");
    }
    // for step_back: the recurrent states' second rows become the states
    backs_.reset(new state_backs);
    for (auto & s : stages_) {
        std::vector<int> layers;
        for (int il = s->r.l0; il < s->r.l1; il++) {
            layers.push_back(il);
        }
        if (!layers.empty()) {
            backs_->add(m_.hp, layers, s->sh->device ? s->sh->device : s->sh->cpu, k_, v_);
        }
    }
    const bool rows = drafter_ != nullptr;  // (the rows the block reads: only with it)
    small_->want_h = rows;
    small_->forget();
    const auto all = [this] {
        small_->forget();
        for (auto & more : small_more_) more->forget();
        if (drafter_) drafter_->forget();
    };
    small_->before_rebuild = all;
    if (drafter_) drafter_->before_rebuild = all;
    for (int i = 0; i < 2; i++) {
        small_more_.emplace_back(new direct(m_, n_threads_, devices_, op_offload_, k_, v_));
        direct & d = *small_more_.back();
        d.before_rebuild = all;
        d.x = &x_;
        d.want_h = rows;
        d.back = true;
        for (auto & s : stages_) {
            if (s->device >= 0) {
                d.places.at((size_t) s->device).io = &s->sh->io;
            }
        }
    }
}

void pipeline::hidden_zero() {
    h_base_ = -1;
    h_tok_.assign(1, 0);
    h_rows_.assign((size_t) m_.hp.n_act(), 0.0f);
    h_lost_ = false;
}

// the rows of `tokens` read at position `at`: whatever the window held from there on is replaced
void pipeline::hidden_add(int at, const std::vector<int32_t> & tokens, const std::vector<float> & rows) {
    const size_t n_act = (size_t) m_.hp.n_act();
    const int keep = at - h_base_;
    if (h_lost_ || keep < 1 || keep > (int) h_tok_.size() || rows.size() != tokens.size() * n_act) {
        h_lost_ = true;  // (the row before `at` is not there: the block cannot go on from here)
        return;
    }
    h_tok_.resize((size_t) keep);
    h_rows_.resize((size_t) keep * n_act);
    h_tok_.insert(h_tok_.end(), tokens.begin(), tokens.end());
    h_rows_.insert(h_rows_.end(), rows.begin(), rows.end());
    if (h_tok_.size() > 8192 + tokens.size()) {
        // (nobody asks the block: the rows are not kept for ever)
        h_lost_ = true;
        h_tok_.clear();
        h_rows_.clear();
        h_rows_.shrink_to_fit();
    }
}

std::vector<float> pipeline::hidden_row(int at) const {
    const size_t n_act = (size_t) m_.hp.n_act();
    const int i = at - h_base_;
    if (h_lost_ || i < 0 || i >= (int) h_tok_.size()) {
        return {};
    }
    return std::vector<float>(h_rows_.begin() + (ptrdiff_t) ((size_t) i * n_act), h_rows_.begin() + (ptrdiff_t) ((size_t) (i + 1) * n_act));
}

// Makes the block's cache hold the positions of `all` (every token from position 0) and returns the logits
// of its last position: of the token after the one that follows `all`. Empty when a row it needs is not
// there. `read`: how many of the tokens the model itself is sure to keep (rows before them are let go).
std::vector<float> pipeline::draft_read(const std::vector<int32_t> & all, int read, bool more) {
    const size_t n_act = (size_t) m_.hp.n_act();
    const int n = (int) all.size();
    chain_at_ = -1;
    if (h_lost_ || n == 0) {
        return {};
    }
    int from = 0;
    while (from < n - 1 && from < (int) draft_seen_.size() && draft_seen_[(size_t) from] == all[(size_t) from]) {
        from++;
    }
    // position p reads the row of position p - 1: rows from - 1 .. n - 2, each made from these very tokens
    if (from - 1 < h_base_ || n - 2 - h_base_ >= (int) h_tok_.size()) {
        return {};
    }
    for (int p = std::max(h_base_, 0); p <= n - 2; p++) {
        if (h_tok_[(size_t) (p - h_base_)] != all[(size_t) p]) {
            return {};
        }
    }
    std::vector<float> out;
    {
        std::vector<std::unique_ptr<computing_lock>> held;
        for (share * sh : shares_of(stages_)) {
            held.emplace_back(new computing_lock(*sh));
        }
        drafter_->gen_threads = gen_threads_;
        for (int at = from; at < n;) {
            const int count = std::min(draft_step_, n - at);
            const std::vector<int32_t> part(all.begin() + at, all.begin() + at + count);
            const float * first = h_rows_.data() + (size_t) (at - 1 - h_base_) * n_act;
            try {
                out = drafter_->decode(part, std::vector<float>(first, first + (size_t) count * n_act), at, true, flash_,
                        more && at + count == n ? &chain_h_ : nullptr);
                at += count;
            } catch (const no_room &) {
                // The block's device has no room for the graph of that many positions (the block keeps no
                // state but its keys and values, and nothing was computed): fewer at a time from now on.
                // With no room for a few positions either, the model goes on without guesses.
                if (count <= 4) {
                    fprintf(stderr, "gpue: the draft block's graph does not fit on its device; going on without guesses\n");
                    h_lost_ = true;
                    return {};
                }
                draft_step_ = std::max(4, count / 2);
                fprintf(stderr, "gpue: the draft block's graph for %d positions does not fit on its device; reading %d at a time\n",
                        count, draft_step_);
            }
        }
    }
    draft_seen_.resize((size_t) from);
    draft_seen_.insert(draft_seen_.end(), all.begin() + from, all.end());
    // rows no one reads again: before the last one the block and the model are both past
    const int need = std::min(read, n) - 1;
    const int drop = need - h_base_;
    if (drop > 0 && drop < (int) h_tok_.size()) {
        h_tok_.erase(h_tok_.begin(), h_tok_.begin() + drop);
        h_rows_.erase(h_rows_.begin(), h_rows_.begin() + (ptrdiff_t) ((size_t) drop * n_act));
        h_base_ += drop;
    }
    if (more && !out.empty()) {
        chain_at_ = n;
    }
    return out;
}

std::vector<float> pipeline::draft_more(int32_t guess) {
    if (!drafter_ || chain_at_ < 0 || chain_at_ >= n_ctx_ || chain_h_.size() != (size_t) m_.hp.n_act()) {
        return {};
    }
    check_tokens(m_.hp, { guess });
    std::vector<std::unique_ptr<computing_lock>> held;
    for (share * sh : shares_of(stages_)) {
        held.emplace_back(new computing_lock(*sh));
    }
    drafter_->gen_threads = gen_threads_;
    // (the position is not added to draft_seen_: the row the block read there is its own, not the model's,
    // so draft_read writes the position again)
    try {
        std::vector<float> h;
        std::vector<float> out = drafter_->decode({ guess }, chain_h_, chain_at_, true, flash_, &h);
        chain_h_ = std::move(h);
        chain_at_++;
        return out;
    } catch (const no_room &) {
        chain_at_ = -1;
        return {};
    }
}

std::vector<float> pipeline::draft(const std::vector<int32_t> & pending, bool more) {
    if (!drafter_) {
        throw std::runtime_error("gpue: enable_draft was not called");
    }
    if (pending.empty() || n_past_ + (int) pending.size() > n_ctx_) {
        return {};
    }
    check_tokens(m_.hp, pending);
    std::vector<int32_t> all(seen_.begin(), seen_.begin() + n_past_);
    all.insert(all.end(), pending.begin(), pending.end());
    return draft_read(all, n_past_, more);
}

void pipeline::draft_times(int64_t & in_ns, int64_t & run_ns, int64_t & n_read) const {
    in_ns  = drafter_ ? drafter_->in_ns : 0;
    run_ns = drafter_ ? drafter_->run_ns : 0;
    n_read = drafter_ ? drafter_->n_read : 0;
}

// ---- the state of a conversation as a file ----
//
// What a later request needs to go on from a position without reading the tokens before it again: the
// tokens, the keys and values of their positions, the recurrent layers' states, and with the draft block
// its cache and the row it reads next. The position is the remembered one for a model with recurrent
// layers (the only one it can go back to) and the current one otherwise.

namespace {

struct state_head {
    char     magic[8];
    uint64_t tag;
    int32_t  n_layer, n_act, kv_type, kv_dim, n_tokens, has_draft;
};
const char STATE_MAGIC[8] = { 'G', 'P', 'U', 'E', 'K', 'V', '0', '1' };

bool put_bytes(FILE * f, const void * p, size_t n) { return n == 0 || fwrite(p, 1, n, f) == n; }
bool get_bytes(FILE * f, void * p, size_t n) { return n == 0 || fread(p, 1, n, f) == n; }

// the first n rows of a tensor, as they are on its device
bool put_rows(FILE * f, ggml_tensor * t, int64_t n, std::vector<char> & buf) {
    const uint64_t size = t == nullptr ? 0 : (uint64_t) n * ggml_row_size(t->type, t->ne[0]);
    buf.resize((size_t) size);
    if (size > 0) ggml_backend_tensor_get(t, buf.data(), 0, (size_t) size);
    return put_bytes(f, &size, sizeof(size)) && put_bytes(f, buf.data(), (size_t) size);
}

// reads what put_rows wrote; into the tensor when `to` is set (the sizes must agree)
bool get_rows(FILE * f, ggml_tensor * t, int64_t n, std::vector<char> & buf, bool to) {
    uint64_t size = 0;
    if (!get_bytes(f, &size, sizeof(size))) return false;
    const uint64_t want = t == nullptr ? 0 : (uint64_t) n * ggml_row_size(t->type, t->ne[0]);
    if (size > ((uint64_t) 1 << 40) || (to && size != want)) return false;
    buf.resize((size_t) size);
    if (!get_bytes(f, buf.data(), (size_t) size)) return false;
    if (to && size > 0) ggml_backend_tensor_set(t, buf.data(), 0, (size_t) size);
    return true;
}

ggml_tensor * first_kv(const hparams & hp, const std::vector<ggml_tensor *> & k) {
    for (int il = 0; il < hp.n_layer; il++) {
        if (!hp.recr(il) && k[(size_t) il] != nullptr) return k[(size_t) il];
    }
    return nullptr;
}

} // namespace

int pipeline::state_position() const {
    return m_.hp.recurrent() ? kept_at_ : n_past_;
}

bool pipeline::save_state(const std::string & path, uint64_t tag, int at) {
    const hparams & hp = m_.hp;
    if (at < 0) {
        at = state_position();
    }
    if (at <= 0 || at > n_past_ || (int) seen_.size() < at || (hp.recurrent() && at != kept_at_)) {
        return false;
    }
    kv_home();  // (rows written on the generation device go where the layers are first)
    std::vector<std::unique_ptr<computing_lock>> held;
    for (share * sh : shares_of(stages_)) {
        held.emplace_back(new computing_lock(*sh));
    }
    // the block's part: its cache up to the position and the row it reads there
    const std::vector<float> h = !drafter_ ? std::vector<float>() : hp.recurrent() ? kept_h_ : hidden_row(at - 1);
    const bool with_draft = drafter_ && h.size() == (size_t) hp.n_act() && (int) draft_seen_.size() >= at &&
                            std::equal(seen_.begin(), seen_.begin() + at, draft_seen_.begin());
    const std::string part = path + ".part";
    FILE * f = fopen(part.c_str(), "wb");
    if (f == nullptr) {
        return false;
    }
    const ggml_tensor * kv = first_kv(hp, k_);
    state_head head = {};
    memcpy(head.magic, STATE_MAGIC, sizeof(head.magic));
    head.tag = tag;
    head.n_layer = hp.n_layer;
    head.n_act = (int32_t) hp.n_act();
    head.kv_type = kv ? (int32_t) kv->type : -1;
    head.kv_dim = kv ? (int32_t) kv->ne[0] : 0;
    head.n_tokens = at;
    head.has_draft = with_draft ? 1 : 0;
    std::vector<char> buf;
    bool ok = put_bytes(f, &head, sizeof(head)) && put_bytes(f, seen_.data(), (size_t) at * sizeof(int32_t));
    for (int il = 0; ok && il < hp.n_layer; il++) {
        if (hp.recr(il)) {
            for (ggml_tensor * t : { k_[(size_t) il], v_[(size_t) il] }) {
                const uint64_t size = ggml_row_size(t->type, t->ne[0]);
                ok = ok && states_ && states_->read_copy(t, buf) && buf.size() == size && put_bytes(f, &size, sizeof(size)) &&
                     put_bytes(f, buf.data(), buf.size());
            }
            continue;
        }
        ok = put_rows(f, k_[(size_t) il], at, buf) && put_rows(f, v_[(size_t) il], at, buf) && put_rows(f, x_[(size_t) il], at, buf);
    }
    if (ok && with_draft) {
        const size_t il = (size_t) hp.n_layer;
        ok = put_rows(f, drafter_->k[il], at, buf) && put_rows(f, drafter_->v[il], at, buf) && put_rows(f, drafter_->x[il], at, buf) &&
             put_bytes(f, h.data(), h.size() * sizeof(float));
    }
    ok = (fclose(f) == 0) && ok;
    if (ok) {
        remove(path.c_str());
        ok = rename(part.c_str(), path.c_str()) == 0;
    }
    if (!ok) {
        remove(part.c_str());
    }
    return ok;
}

std::vector<int32_t> state_file_tokens(const std::string & path, uint64_t tag) {
    std::vector<int32_t> tokens;
    FILE * f = fopen(path.c_str(), "rb");
    if (f == nullptr) {
        return tokens;
    }
    state_head head = {};
    if (get_bytes(f, &head, sizeof(head)) && memcmp(head.magic, STATE_MAGIC, sizeof(head.magic)) == 0 && head.tag == tag &&
        head.n_tokens > 0 && head.n_tokens < (1 << 24)) {
        tokens.resize((size_t) head.n_tokens);
        if (!get_bytes(f, tokens.data(), tokens.size() * sizeof(int32_t))) {
            tokens.clear();
        }
    }
    fclose(f);
    return tokens;
}

int pipeline::load_state(const std::string & path, uint64_t tag, const std::vector<int32_t> & prompt) {
    const hparams & hp = m_.hp;
    FILE * f = fopen(path.c_str(), "rb");
    if (f == nullptr) {
        return -1;
    }
    state_head head = {};
    const ggml_tensor * kv = first_kv(hp, k_);
    std::vector<int32_t> tokens;
    bool fits = get_bytes(f, &head, sizeof(head)) && memcmp(head.magic, STATE_MAGIC, sizeof(head.magic)) == 0 && head.tag == tag &&
                head.n_layer == hp.n_layer && head.n_act == (int32_t) hp.n_act() && head.kv_type == (kv ? (int32_t) kv->type : -1) &&
                head.kv_dim == (kv ? (int32_t) kv->ne[0] : 0) && head.n_tokens > 0 && head.n_tokens <= n_ctx_ &&
                head.n_tokens < (int) prompt.size();
    if (fits) {
        tokens.resize((size_t) head.n_tokens);
        fits = get_bytes(f, tokens.data(), tokens.size() * sizeof(int32_t)) && std::equal(tokens.begin(), tokens.end(), prompt.begin());
    }
    // (saved without the block's part: the block could not go on from there and the answers after it would be
    // made without guesses, so the tokens are read again instead)
    fits = fits && !(drafter_ && !head.has_draft);
    if (!fits) {
        fclose(f);
        return -1;  // (another model or another text: nothing was touched)
    }
    const int at = head.n_tokens;
    std::vector<std::unique_ptr<computing_lock>> held;
    for (share * sh : shares_of(stages_)) {
        held.emplace_back(new computing_lock(*sh));
    }
    std::vector<char> buf;
    bool ok = true;
    for (int il = 0; ok && il < hp.n_layer; il++) {
        if (hp.recr(il)) {
            ok = get_rows(f, k_[(size_t) il], 1, buf, true) && get_rows(f, v_[(size_t) il], 1, buf, true);
            continue;
        }
        ok = get_rows(f, k_[(size_t) il], at, buf, true) && get_rows(f, v_[(size_t) il], at, buf, true) &&
             get_rows(f, x_[(size_t) il], at, buf, true);
    }
    std::vector<float> h;
    if (ok && head.has_draft) {
        const size_t il = (size_t) hp.n_layer;
        const bool to = drafter_ != nullptr;
        ok = get_rows(f, to ? drafter_->k[il] : nullptr, at, buf, to) && get_rows(f, to ? drafter_->v[il] : nullptr, at, buf, to) &&
             get_rows(f, to ? drafter_->x[il] : nullptr, at, buf, to);
        h.resize((size_t) hp.n_act());
        ok = ok && get_bytes(f, h.data(), h.size() * sizeof(float));
    }
    fclose(f);
    n_past_ = at;
    seen_ = tokens;
    back_at_ = -1;
    last_token_ns_ = 0;
    kept_at_ = -1;
    kept_h_.clear();
    if (gen_) {
        gen_->twin_rows = 0;  // (all of it is where the layers are; the generation device takes its copy when used next)
        gen_->home_rows = at;
    }
    if (!ok) {
        // a file cut short: some rows and states are from it and some are not, so nothing counts as read
        held.clear();
        rewind(0);
        return 0;
    }
    if (hp.recurrent()) {
        states_->run(true);
        kept_at_ = at;
    }
    if (drafter_) {
        draft_seen_ = tokens;
        h_base_ = at - 1;
        h_tok_.assign(1, tokens[(size_t) at - 1]);
        h_rows_ = h;
        kept_h_ = h;
        h_lost_ = false;
    }
    return at;
}

std::vector<float> pipeline::state_now(int il) {
    if (il < 0 || il >= m_.hp.n_layer || !m_.hp.recr(il) || k_[(size_t) il] == nullptr) {
        return {};
    }
    std::vector<std::unique_ptr<computing_lock>> held;
    for (share * sh : shares_of(stages_)) {
        held.emplace_back(new computing_lock(*sh));
    }
    const size_t conv = (size_t) m_.hp.conv_state_size(il), net = (size_t) m_.hp.net_state_size();
    std::vector<float> out(conv + net);
    ggml_backend_tensor_get(k_[(size_t) il], out.data(), 0, conv * sizeof(float));
    ggml_backend_tensor_get(v_[(size_t) il], out.data() + conv, 0, net * sizeof(float));
    return out;
}

bool pipeline::can_step_back(int n) const {
    return backs_ && back_at_ >= 0 && back_at_ == n_past_ - 1 && n >= 1 && n <= back_n_;
}

void pipeline::step_back(int n) {
    if (!can_step_back(n)) {
        throw std::runtime_error("gpue: the state that many tokens back was not kept");
    }
    if (m_.hp.recurrent()) {
        std::vector<std::unique_ptr<computing_lock>> held;  // (as in remember)
        for (share * sh : shares_of(stages_)) {
            held.emplace_back(new computing_lock(*sh));
        }
        backs_->run(n);
    }
    n_past_ -= n;
    back_at_ = -1;
    last_token_ns_ = 0;
}

void pipeline::rewind(int n_past) {
    if (n_past < 0 || n_past > n_past_ || can_rewind(n_past) != n_past) {
        throw std::runtime_error("gpue: cannot rewind to a position that was not read (or, with recurrent layers, not remembered)");
    }
    // (back to the start also when nothing counts as read: a chunk that failed part way, one device without
    // the memory for its graph, has moved the states of the layers before it, and what is read next would
    // start from them. Seen as another answer to the same question after a long prompt was refused.)
    if (m_.hp.recurrent() && (n_past < n_past_ || n_past == 0)) {
        std::vector<std::unique_ptr<computing_lock>> held;  // (as in remember)
        for (share * sh : shares_of(stages_)) {
            held.emplace_back(new computing_lock(*sh));
        }
        if (n_past == 0) {
            states_->zero();
        } else {
            states_->run(false);
        }
    }
    if (drafter_ && (n_past < n_past_ || n_past == 0)) {
        // the row before the position gone back to: zeros at the start, the one remember() kept, or one the window still has
        if (n_past == 0) {
            hidden_zero();
        } else if (n_past == kept_at_ && !kept_h_.empty()) {
            h_base_ = n_past - 1;
            h_tok_.assign(1, seen_[(size_t) n_past - 1]);
            h_rows_ = kept_h_;
            h_lost_ = false;
        } else if (hidden_row(n_past - 1).empty()) {
            h_lost_ = true;
        }
    }
    back_at_ = -1;
    if (kept_at_ > n_past) {
        kept_at_ = -1;
        kept_h_.clear();
    }
    n_past_ = n_past;
    last_token_ns_ = 0;  // what comes next is a new run
    if (gen_) {
        gen_->twin_rows = std::min<int64_t>(gen_->twin_rows, n_past);
        gen_->home_rows = std::min<int64_t>(gen_->home_rows, n_past);
    }
}

void pipeline::keep_awake(bool on) {
    for (share * sh : shares_of(stages_)) {
        sh->awake_on = on;
    }
}

int pipeline::generation_device() const {
    return gen_ ? gen_->device : -1;
}

bool pipeline::generate_on(int device) {
    if (stages_.empty() || !small_ || m_.hp.recurrent()) {
        return false;  // (recurrent layers: their states would have to follow; not done)
    }
    const int n_layer = m_.hp.n_layer;
    last_token_ns_ = 0;
    // every device is held: the workers are idle between decodes, the keep-awake thread stays out
    std::vector<std::unique_ptr<computing_lock>> held;
    for (share * sh : shares_of(stages_)) {
        held.emplace_back(new computing_lock(*sh));
    }
    if (gen_) {
        sync_kv(false);  // what was generated goes back to where the layers are
        small_->arrange(placed_where(m_), nullptr, k_, v_);
        gen_.reset();
    }
    parked_.clear();
    small_->park(nullptr);
    for (auto & more : small_more_) more->park(nullptr);
    if (device < 0) {
        return true;
    }
    std::unique_ptr<gen_plan> g(new gen_plan());
    g->device = device;
    g->twin.assign(n_layer, small_set{});
    g->k = k_;
    g->v = v_;
    g->where = placed_where(m_);
    for (auto & s : stages_) {
        if (s->device == device && s->sh->device != nullptr) {
            g->sh = s->sh.get();
            break;
        }
    }
    if (g->sh == nullptr) {
        return false;
    }
    // A layer moves when it is on another device and all its experts are in RAM: its attention is then
    // computed here, between two expert computations on the CPU, as for the layers that were here all
    // along. A layer whose experts are on its own device stays whole (it would cross to that device
    // for them anyway), and so does the output.
    for (int il = 0; il < n_layer; il++) {
        const ggml_tensor * e = m_.layers[il].ffn_up_exps;
        const bool in_ram = e->buffer == nullptr || ggml_backend_buffer_is_host(e->buffer);
        // (a layer whose experts are parked in a ring slot of its own device stays whole there too)
        bool parked = false;
        for (auto & s : stages_) {
            parked = parked || (park_ == 1 && s->device == g->where[il] && s->sh->parks(il));
        }
        if (g->where[il] >= 0 && g->where[il] != device && in_ram && !parked) {
            g->moved.push_back(il);
            g->where[il] = device;
        }
    }
    if (g->moved.empty()) {
        return false;
    }
    // copies of the small weights and room for the keys and values, on the device
    {
        ggml_init_params ip = { ggml_tensor_overhead() * 15 * g->moved.size(), nullptr, /*.no_alloc =*/ true };
        g->w_ctx = ggml_init(ip);
        ggml_init_params kp = { ggml_tensor_overhead() * 2 * g->moved.size(), nullptr, /*.no_alloc =*/ true };
        g->kv_ctx = ggml_init(kp);
    }
    for (int il : g->moved) {
        layer from = m_.layers[il];
        const auto src = small_weights(from);
        for (size_t t = 0; t < src.size(); t++) {
            g->twin[il][t] = *src[t] ? ggml_dup_tensor(g->w_ctx, *src[t]) : nullptr;
        }
        g->k[il] = ggml_dup_tensor(g->kv_ctx, k_[il]);
        g->v[il] = ggml_dup_tensor(g->kv_ctx, v_[il]);
    }
    g->w_buf = ggml_backend_alloc_ctx_tensors(g->w_ctx, g->sh->device);
    g->kv_buf = g->w_buf ? ggml_backend_alloc_ctx_tensors(g->kv_ctx, g->sh->device) : nullptr;
    if (g->w_buf == nullptr || g->kv_buf == nullptr) {
        return false;  // no room: the placement stays as it was
    }
    ggml_backend_buffer_set_usage(g->w_buf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    ggml_backend_buffer_clear(g->kv_buf, 0);
    std::vector<char> plain;
    for (int il : g->moved) {
        layer from = m_.layers[il];
        const auto src = small_weights(from);
        for (size_t t = 0; t < src.size(); t++) {
            if (*src[t] == nullptr) {
                continue;
            }
            const size_t size = ggml_nbytes(*src[t]);
            char * through = g->sh->io.room(size);
            if (through == nullptr) {
                if (plain.size() < size) plain.resize(size);
                through = plain.data();
            }
            ggml_backend_tensor_get(*src[t], through, 0, size);
            ggml_backend_tensor_set(g->twin[il][t], through, 0, size);
        }
    }
    g->home_rows = n_past_;
    g->twin_rows = 0;
    gen_ = std::move(g);
    small_->arrange(gen_->where, &gen_->twin, gen_->k, gen_->v);
    return true;
}

// An experiment (GPUE_PARK=1, or 2: on the generation device only). While tokens are generated the ring
// slots are idle, and each still holds the experts of the last layer it streamed for the prompt. The
// kept graph then computes those layers' experts on the card, from the slot, not on the CPU from RAM:
// per slot one layer fewer hands its activations to the CPU and back for every token. A slot that
// holds something else (no long chunk yet, or a failed one) is loaded through the ring first. The slots
// are free again for the next long chunk as they are: nothing is kept from it.
void pipeline::park() {
    if (park_ <= 0 || !small_) {
        return;
    }
    std::vector<expert_set> now(m_.hp.n_layer, expert_set{});
    bool any = false;
    int loaded = 0;
    for (share * sh : shares_of(stages_)) {
        if (sh->park_layers.empty() || (park_ != 1 && !(gen_ && gen_->sh == sh))) {
            continue;
        }
        for (int il : sh->park_layers) {
            for (int attempt = 0; attempt < 2; attempt++) {
                {
                    std::lock_guard<std::mutex> lock(sh->ring_mutex);
                    for (expert_slot & s : sh->slots) {
                        if (s.state == expert_slot::FREE && s.holds == il) {
                            std::copy(s.t, s.t + 6, now[il].begin());
                        }
                    }
                }
                if (now[il][0] != nullptr || attempt == 1) {
                    break;
                }
                loaded++;
                const int64_t id = park_id_--;
                {
                    std::lock_guard<std::mutex> lock(sh->ring_mutex);
                    sh->wanted.emplace_back(id, il);
                }
                sh->ring_changed.notify_all();
                sh->give_back(sh->take(id, il));
            }
            any = any || now[il][0] != nullptr;
        }
    }
    if (!any) {
        now.clear();
    }
    if (now != parked_) {
        std::string which;
        for (size_t il = 0; il < now.size(); il++) {
            if (now[il][0] != nullptr) which += (which.empty() ? "" : ", ") + std::to_string(il);
        }
        fprintf(stderr, "gpue: generated tokens take the experts of layer(s) %s from the ring slots (%d loaded for it)\n",
                which.empty() ? "-" : which.c_str(), loaded);
        parked_ = std::move(now);
        small_->park(parked_.empty() ? nullptr : &parked_);
        for (auto & more : small_more_) more->park(parked_.empty() ? nullptr : &parked_);
    }
}

// Brings the moved layers' keys and values up to date on the side that is used next: the twins on the
// generation device (to_gen) or the ones where the layers were placed. Only the rows the side lacks
// travel. The caller holds every device.
void pipeline::sync_kv(bool to_gen) {
    gen_plan & g = *gen_;
    int64_t & have = to_gen ? g.twin_rows : g.home_rows;
    if (have < n_past_) {
        std::vector<char> plain;
        for (int il : g.moved) {
            for (int which = 0; which < 2; which++) {
                ggml_tensor * home  = (which ? v_ : k_)[il];
                ggml_tensor * there = (which ? g.v : g.k)[il];
                const size_t row = ggml_row_size(home->type, home->ne[0]);
                const size_t offset = (size_t) have * row, size = (size_t) (n_past_ - have) * row;
                char * through = g.sh->io.room(size);
                if (through == nullptr) {
                    if (plain.size() < size) plain.resize(size);
                    through = plain.data();
                }
                ggml_backend_tensor_get(to_gen ? home : there, through, offset, size);
                ggml_backend_tensor_set(to_gen ? there : home, through, offset, size);
            }
        }
    }
    const bool copied = have < n_past_;
    have = n_past_;
    if (copied && getenv("GPUE_CHECK_SYNC") != nullptr) {
        // a check for measurements: the rows that both sides hold are read back and compared
        const int64_t both = std::min(g.twin_rows, g.home_rows);
        std::vector<char> a, b;
        int bad_layer = -1, bad_which = 0;
        int64_t bad_row = -1;
        for (int il : g.moved) {
            for (int which = 0; which < 2 && bad_layer < 0; which++) {
                ggml_tensor * home  = (which ? v_ : k_)[il];
                ggml_tensor * there = (which ? g.v : g.k)[il];
                const size_t row = ggml_row_size(home->type, home->ne[0]);
                a.resize((size_t) both * row);
                b.resize((size_t) both * row);
                ggml_backend_tensor_get(home,  a.data(), 0, a.size());
                ggml_backend_tensor_get(there, b.data(), 0, b.size());
                for (int64_t r = 0; r < both; r++) {
                    if (memcmp(a.data() + r * row, b.data() + r * row, row) != 0) {
                        bad_layer = il;
                        bad_which = which;
                        bad_row = r;
                        break;
                    }
                }
            }
        }
        if (bad_layer < 0) {
            fprintf(stderr, "gpue: keys and values of %d layers, %lld rows, on device %d and where the layers are placed: equal\n",
                    (int) g.moved.size(), (long long) both, g.device);
        } else {
            fprintf(stderr, "gpue: keys and values on device %d and where the layers are placed DIFFER: layer %d, %s, row %lld of %lld\n",
                    g.device, bad_layer, bad_which ? "values" : "keys", (long long) bad_row, (long long) both);
        }
    }
}

// Before the stages run (a long chunk, or generated tokens when the kept graph cannot be used): what
// was generated on the generation device goes back to where the layers are.
void pipeline::kv_home() {
    if (!gen_ || gen_->home_rows >= n_past_) {
        return;
    }
    std::vector<std::unique_ptr<computing_lock>> held;
    for (share * sh : shares_of(stages_)) {
        held.emplace_back(new computing_lock(*sh));
    }
    sync_kv(false);
}

static int64_t spec_now() {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

// a run of this many tokens is looked up by its hash; copy_min below it counts as this
static const int COPY_KEY = 3;

static uint64_t run_hash(const int32_t * last) {
    uint64_t h = 0x9E3779B97F4A7C15ull;
    for (int i = 1 - COPY_KEY; i <= 0; i++) {
        h = (h ^ (uint64_t) (uint32_t) last[i]) * 0x100000001B3ull;
        h ^= h >> 29;
    }
    return h;
}

void speculation::text_add(int32_t token) {
    // (the run that ends before this token gets its place first: a run is only ever found at an earlier place)
    const int n = (int) text_.size();
    if (n >= COPY_KEY) {
        ends_[run_hash(text_.data() + n - 1)] = n - 1;
    }
    text_.push_back(token);
}

// the token that followed the latest earlier place of the text's last tokens, or -1; copy_guess2_ takes the
// one after it (were the first the next token: a run that reaches the end of the text goes on with it)
int32_t speculation::copy_find() {
    const int n = (int) text_.size(), need = std::max(copy_min, COPY_KEY);
    copy_guess2_ = -1;
    if (copy_min <= 0 || n < need + 1) {
        return -1;
    }
    const auto found = ends_.find(run_hash(text_.data() + n - 1));
    if (found == ends_.end()) {
        return -1;
    }
    const int at = found->second;  // the earlier run ends here; the guess is the token after it
    int same = 0;
    while (same < need && at - same >= 0 && text_[(size_t) (at - same)] == text_[(size_t) (n - 1 - same)]) {
        same++;
    }
    if (same < need) {
        return -1;
    }
    copy_guess2_ = at + 2 < n ? text_[(size_t) at + 2] : text_[(size_t) at + 1];
    return text_[(size_t) at + 1];
}

void speculation::start(std::vector<float> logits) {
    cur_ = std::move(logits);
    pending_.clear();
    state_ = HAVE;
    guess_ = -1;
    guess2_ = -1;
    second_ = false;
    copy_two_ = false;
    copy_guess_ = -1;
    copy_guess2_ = -1;
    copy_read_ = false;
    text_.clear();
    ends_.clear();
    if (copy_min > 0) {
        const std::vector<int32_t> & read = p_.tokens();
        const int n = std::min((int) read.size(), p_.n_past());
        text_.reserve((size_t) n + 1024);
        for (int i = 0; i < n; i++) {
            text_add(read[(size_t) i]);
        }
        copy_guess_ = copy_find();
    }
}

// the share of the most likely token (at `top`) among n logits
static float top_share(const float * l, int n, int top) {
    const float most = l[top];
    double sum = 0;
    for (int i = 0; i < n; i++) {
        if (l[i] > most - 20.0f) {
            sum += exp((double) (l[i] - most));
        }
    }
    return (float) (1.0 / sum);
}

void speculation::accept(int32_t token) {
    const int32_t guessed = guess_;
    guess_ = -1;
    if (guessed >= 0 && seen) {
        seen(guess_p_, token == guessed, state_ == WAIT);
    }
    if (copy_min > 0) {
        if (copy_guess_ >= 0) {
            // every copied guess is scored, read or not: whether to read the next ones follows from it
            const bool right = token == copy_guess_;
            copy_found++;
            copy_found_right += right ? 1 : 0;
            copy_share += ((right ? 1.0f : 0.0f) - copy_share) / 8.0f;
        }
        if (copy_read_ && state_ == WAIT) {
            copied_right += token == guessed ? 1 : 0;
        }
        text_add(token);
        copy_guess_ = copy_find();
        copy_read_ = false;
    }
    if (state_ == WAIT) {
        pending_.clear();  // (the model has read them)
        if (token == guessed) {
            // and the guess with them
            accepted++;
            two_right += second_ ? 1 : 0;
            second_ = false;
            cur_ = std::move(next_);
            if (guess2_ >= 0) {
                // the model has read a second guess behind it: that one stands for the next token now
                guess_ = guess2_;
                guess_p_ = guess2_p_;
                guess2_ = -1;
                next_ = std::move(next2_);
                second_ = true;
                copy_read_ = copy_two_;
                return;
            }
            state_ = HAVE;
            return;
        }
        // the guess was read for nothing (and a second one behind it): the model goes back to before it
        const int back = guess2_ >= 0 ? 2 : 1;
        guess2_ = -1;
        second_ = false;
        const int64_t t0 = spec_now();
        p_.step_back(back);
        back_ns += spec_now() - t0;
    }
    pending_.push_back(token);
    state_ = NEED;
}

const std::vector<float> & speculation::logits() {
    if (state_ != NEED) {
        return cur_;
    }
    // (two tokens and the guess are the most a step reads: pipeline::step_back)
    const bool room = p_.has_steps() && pending_.size() <= 2 && p_.n_past() + (int) pending_.size() + 1 <= p_.n_ctx();
    // a second guess behind the first: one pending token, so that the step reads three, and a pipeline
    // that keeps its states two tokens back
    const bool room2 = room && two_min > 0 && pending_.size() == 1 && p_.state_back() >= 2 &&
                       p_.n_past() + 3 <= p_.n_ctx();
    std::vector<int32_t> read = pending_;
    guess_ = -1;
    guess2_ = -1;
    second_ = false;
    copy_two_ = false;
    asked = 0;
    // a guess copied from the text, while such guesses are right often enough: the block is not asked
    bool copy = room && copy_guess_ >= 0 && copy_share >= copy_need;
    std::vector<float> d;
    if (room && !copy && p_.has_draft()) {
        const int64_t t0 = spec_now();
        d = p_.draft(pending_, room2);
        draft_ns += spec_now() - t0;
    }
    if (!d.empty()) {
        const float * l = d.data() + (d.size() - (size_t) n_vocab_);
        guess_ = (int32_t) (std::max_element(l, l + n_vocab_) - l);
        if (p_min > 0 || seen || room2) {
            guess_p_ = top_share(l, n_vocab_, guess_);
        }
        if (guess) {
            guess_ = guess(pending_, guess_);
        }
        if (p_min > 0 && guess_p_ < p_min) {
            // the block is not sure enough: the model reads the pending tokens alone (the guess is kept
            // to tell `seen` whether it would have been right)
            skipped++;
            d.clear();
        } else {
            read.push_back(guess_);
            if (room2 && guess_p_ >= two_min) {
                // the block is sure of its guess: it is asked for the token after it as well, and that
                // one is read too when the block is as sure of it
                const int64_t t0 = spec_now();
                const std::vector<float> d2 = p_.draft_more(guess_);
                draft_ns += spec_now() - t0;
                if (!d2.empty()) {
                    const float * l2 = d2.data() + (d2.size() - (size_t) n_vocab_);
                    int32_t g2 = (int32_t) (std::max_element(l2, l2 + n_vocab_) - l2);
                    guess2_p_ = top_share(l2, n_vocab_, g2);
                    if (guess) {
                        asked = 1;
                        g2 = guess(pending_, g2);
                        asked = 0;
                    }
                    if (guess2_p_ >= two_min) {
                        guess2_ = g2;
                        read.push_back(g2);
                    }
                }
            }
        }
    } else if (copy) {
        guess_ = copy_guess_;
        guess_p_ = copy_share;
        read.push_back(guess_);
        copy_read_ = true;
        copied++;
        if (room2 && copy_share >= two_min && copy_guess2_ >= 0) {
            guess2_ = copy_guess2_;
            guess2_p_ = copy_share;
            read.push_back(guess2_);
            copy_two_ = true;
            copied++;
        }
    } else if (room && guess && !p_.has_draft()) {
        // (for tests of a model without the block: the hook alone may give a guess)
        const int32_t g = guess(pending_, -1);
        if (g >= 0) {
            guess_ = g;
            guess_p_ = 0;
            read.push_back(g);
            copy = true;
        }
    }
    const bool guessed = !d.empty() || copy;
    const int64_t t0 = spec_now();
    // (two or three tokens: with all logits, also without a guess, so that their kept graph serves)
    std::vector<float> out = p_.decode(read, 0, read.size() >= 2);
    decode_ns += spec_now() - t0;
    steps++;
    step_tokens += (int64_t) read.size();
    if (guessed && !p_.can_step_back(guess2_ >= 0 ? 2 : 1)) {
        // (every way the pipeline reads two or three tokens keeps the state before the last one, or two)
        throw std::runtime_error("gpue: a step with a guess left no way back");
    }
    if (!guessed) {
        cur_.assign(out.end() - n_vocab_, out.end());
        pending_.clear();
        state_ = HAVE;
        return cur_;
    }
    const size_t at = (pending_.size() - 1) * (size_t) n_vocab_;
    cur_.assign(out.begin() + (ptrdiff_t) at, out.begin() + (ptrdiff_t) (at + (size_t) n_vocab_));
    next_.assign(out.begin() + (ptrdiff_t) (at + (size_t) n_vocab_), out.begin() + (ptrdiff_t) (at + 2 * (size_t) n_vocab_));
    drafted++;
    if (guess2_ >= 0) {
        next2_.assign(out.begin() + (ptrdiff_t) (at + 2 * (size_t) n_vocab_), out.begin() + (ptrdiff_t) (at + 3 * (size_t) n_vocab_));
        drafted++;
        two++;
    }
    state_ = WAIT;
    return cur_;
}

void speculation::finish() {
    if (state_ == WAIT) {
        // the guess was read and no token came for it: the model has read the pending tokens, not the guess
        // (nor a second one behind it)
        p_.step_back(guess2_ >= 0 ? 2 : 1);
        guess2_ = -1;
        second_ = false;
        pending_.clear();
        state_ = HAVE;
    }
}

} // namespace gpue
