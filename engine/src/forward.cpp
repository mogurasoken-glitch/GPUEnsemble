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

namespace {

struct graph_inputs {
    ggml_tensor * tokens    = nullptr;  // I32 [n_tokens]
    ggml_tensor * pos       = nullptr;  // I32 [n_tokens]
    ggml_tensor * mask_full = nullptr;  // F32 [n_keys, n_tokens]: 0 where a token may look, -inf elsewhere
    ggml_tensor * mask_swa  = nullptr;  // the same for sliding-window layers
    ggml_tensor * act       = nullptr;  // F32 [n_embd, n_tokens]: what the stage before computed
};

// The keys and values of the tokens read so far (null for the reference path, which has none).
struct kv_view {
    const std::vector<ggml_tensor *> * k = nullptr;  // per layer, [n_rot * n_head_kv, n_ctx rounded up]
    const std::vector<ggml_tensor *> * v = nullptr;
    int64_t n_past = 0;
    bool    flash  = false;  // flash attention (no n_keys x n_tokens matrix), as llama.cpp's -fa 1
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
int64_t keys_of(const kv_view & kv, int64_t n_tokens) {
    const int64_t used = kv.n_past + n_tokens;
    if (kv.k == nullptr) {
        return used;
    }
    for (const ggml_tensor * t : *kv.k) {
        if (t != nullptr) {
            return std::max(used, std::min<int64_t>(t->ne[1], pad_keys(used)));
        }
    }
    return used;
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
    return ggml_rope_ext(ctx, cur, pos, nullptr, hp.n_rot, GGML_ROPE_TYPE_NEOX, hp.n_ctx_orig_yarn,
            hp.rope_freq_base, hp.rope_freq_scale, hp.yarn_ext_factor, hp.yarn_attn_factor, hp.yarn_beta_fast, hp.yarn_beta_slow);
}

ggml_tensor * attention(ggml_context * ctx, ggml_cgraph * gf, const hparams & hp, const layer & l,
        ggml_tensor * cur, ggml_tensor * pos, ggml_tensor * mask, ggml_tensor * cache_k, ggml_tensor * cache_v, int64_t n_past,
        int64_t n_keys, bool flash, ggml_tensor * rows = nullptr) {
    const int64_t n_tokens = cur->ne[1];

    ggml_tensor * q = ggml_reshape_3d(ctx, linear(ctx, l.wq, l.wq_b, cur), hp.n_rot, hp.n_head,    n_tokens);
    ggml_tensor * k = ggml_reshape_3d(ctx, linear(ctx, l.wk, l.wk_b, cur), hp.n_rot, hp.n_head_kv, n_tokens);
    ggml_tensor * v = ggml_reshape_3d(ctx, linear(ctx, l.wv, l.wv_b, cur), hp.n_rot, hp.n_head_kv, n_tokens);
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
        ggml_flash_attn_ext_add_sinks(cur, l.attn_sinks);
        ggml_prec_set_acc(cur, GGML_PREC_F32);
        cur = ggml_reshape_2d(ctx, cur, cur->ne[0] * cur->ne[1], cur->ne[2] * cur->ne[3]);
        ggml_build_forward_expand(gf, cur);
        return linear(ctx, l.wo, l.wo_b, cur);
    }

    if (k->type != GGML_TYPE_F32) k = ggml_cast(ctx, k, GGML_TYPE_F32);
    if (v->type != GGML_TYPE_F32) v = ggml_cast(ctx, v, GGML_TYPE_F32);
    ggml_tensor * kq = ggml_mul_mat(ctx, k, q);  // [n_keys, n_tokens (queries), n_head]
    kq = ggml_soft_max_ext(ctx, kq, mask, 1.0f / sqrtf((float) hp.n_rot), 0.0f);
    ggml_soft_max_add_sinks(kq, l.attn_sinks);

    v = ggml_cont(ctx, ggml_transpose(ctx, v));
    ggml_tensor * kqv = ggml_mul_mat(ctx, v, kq);  // [n_rot, n_tokens, n_head]
    cur = ggml_permute(ctx, kqv, 0, 2, 1, 3);
    cur = ggml_cont_2d(ctx, cur, cur->ne[0] * cur->ne[1], cur->ne[2] * cur->ne[3]);
    ggml_build_forward_expand(gf, cur);

    return linear(ctx, l.wo, l.wo_b, cur);
}

// The mixture of experts: the router picks n_expert_used experts for each token, their outputs are
// weighted by the softmax of the picked router scores and summed.
ggml_tensor * moe(ggml_context * ctx, ggml_cgraph * gf, const hparams & hp, const layer & l, ggml_tensor * cur) {
    const int64_t n_embd = cur->ne[0], n_tokens = cur->ne[1];
    const int64_t n_used = hp.n_expert_used;

    ggml_tensor * logits = ggml_add(ctx, ggml_mul_mat(ctx, l.ffn_gate_inp, cur), l.ffn_gate_inp_b);  // [n_expert, n_tokens]
    ggml_tensor * selected = ggml_argsort_top_k(ctx, logits, (int) n_used);                          // [n_used, n_tokens]
    ggml_tensor * weights = ggml_get_rows(ctx, ggml_reshape_3d(ctx, logits, 1, hp.n_expert, n_tokens), selected);
    weights = ggml_soft_max(ctx, ggml_reshape_2d(ctx, weights, n_used, n_tokens));
    weights = ggml_reshape_3d(ctx, weights, 1, n_used, n_tokens);
    if (hp.expert_weights_scale != 0.0f && hp.expert_weights_scale != 1.0f) {
        weights = ggml_scale(ctx, weights, hp.expert_weights_scale);
    }
    ggml_build_forward_expand(gf, weights);
    ggml_build_forward_expand(gf, cur);

    cur = ggml_reshape_3d(ctx, cur, n_embd, 1, n_tokens);
    // A generated token whose experts are in RAM: on a PC with two processors each computes the rows that
    // lie in its own memory, when asked to (GPUE_SPLIT, see split.h). The numbers are the same.
    const bool split = n_tokens == 1 && split_on() && l.ffn_up_exps->data != nullptr && l.ffn_up_exps->buffer != nullptr &&
                       ggml_backend_buffer_is_host(l.ffn_up_exps->buffer);
    auto mul_mat_id = [&](ggml_tensor * as, ggml_tensor * b) {
        return split ? split_mul_mat_id(ctx, as, b, selected) : ggml_mul_mat_id(ctx, as, b, selected);
    };
    ggml_tensor * up   = ggml_add_id(ctx, mul_mat_id(l.ffn_up_exps,   cur), l.ffn_up_exps_b,   selected);
    ggml_tensor * gate = ggml_add_id(ctx, mul_mat_id(l.ffn_gate_exps, cur), l.ffn_gate_exps_b, selected);
    cur = ggml_swiglu_oai(ctx, gate, up, 1.702f, 7.0f);
    ggml_tensor * experts = mul_mat_id(l.ffn_down_exps, cur);  // [n_embd, n_used, n_tokens]
    experts = ggml_add_id(ctx, experts, l.ffn_down_exps_b, selected);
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
    return n_used == 1 ? ggml_cont(ctx, out) : out;
}

// Builds layers [l0, l1) of the model. With `embd` the range starts from the token ids, otherwise from
// the activations of the layer before (in.act); with `head` it ends with the output norm and matrix,
// otherwise with the activations of its last layer.
// With last_only, the model's last layer keeps the last token alone: the other tokens skip its experts
// and the output matrix, as in llama.cpp when only the last token's logits are asked for.
ggml_tensor * build_range(ggml_context * ctx, ggml_cgraph * gf, const model & m, int64_t n_tokens, graph_inputs & in,
        const kv_view & kv, bool last_only, int l0, int l1, bool embd, bool head, const layer * swapped = nullptr) {
    const hparams & hp = m.hp;
    const int64_t n_keys = kv.kept ? kv.kept->n_keys : keys_of(kv, n_tokens);

    ggml_tensor * inpL = nullptr;
    if (embd) {
        in.tokens = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, n_tokens);
        ggml_set_input(in.tokens);
        inpL = ggml_get_rows(ctx, m.tok_embd, in.tokens);
    } else {
        in.act = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, hp.n_embd, n_tokens);
        ggml_set_input(in.act);
        inpL = in.act;
    }
    if (l1 > l0 && kv.kept == nullptr) {
        in.pos       = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, n_tokens);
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

    ggml_tensor * mask16_full = nullptr, * mask16_swa = nullptr;
    for (int il = l0; il < l1; il++) {
        // swapped: the layers from l0 on with some of their weights elsewhere (one layer, or the whole range)
        const layer & l = swapped ? swapped[il - l0] : m.layers[il];

        ggml_tensor * cur = rms_norm(ctx, inpL, l.attn_norm, hp.norm_rms_eps);
        if (kv.kept != nullptr) {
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
        if (last_only && il == hp.n_layer - 1 && n_tokens > 1) {
            cur  = ggml_view_2d(ctx, cur,  hp.n_embd, 1, cur->nb[1],  (n_tokens - 1) * cur->nb[1]);
            inpL = ggml_view_2d(ctx, inpL, hp.n_embd, 1, inpL->nb[1], (n_tokens - 1) * inpL->nb[1]);
        }
        ggml_tensor * ffn_inp = ggml_add(ctx, cur, inpL);

        cur = rms_norm(ctx, ffn_inp, l.attn_post_norm, hp.norm_rms_eps);
        cur = moe(ctx, gf, hp, l, cur);
        inpL = ggml_add(ctx, cur, ffn_inp);
    }

    ggml_tensor * cur = inpL;
    if (head) {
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
    return 1024 + (size_t) hp.n_layer * (80 + 4 * (size_t) hp.n_expert_used);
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
std::map<std::string, std::pair<int64_t, int64_t>> profile;  // name -> (ns, runs)
thread_local int64_t profile_t0 = 0;
bool op_profile_on() { return profiling.load(); }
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

// Runs one piece of work. `recycle`: a vector whose memory the result may take; it may be `act` itself,
// which has gone to the device by then. The activations of a 4096-token chunk are 47 MB, and a new
// vector for the result of every stage means that many pages asked of the system and given back, stage
// after stage.
std::vector<float> run(const model & m, ggml_backend_sched_t sched, const std::vector<int32_t> & tokens,
        const std::vector<float> & act, const kv_view & kv, bool last_only, const range & r, const layer * swapped = nullptr,
        pinned_io * io = nullptr, std::vector<float> * recycle = nullptr) {
    pinned_io direct;
    if (io == nullptr) {
        io = &direct;
    }
    const hparams & hp = m.hp;
    const int64_t n_tokens = r.embd ? (int64_t) tokens.size() : (int64_t) (act.size() / hp.n_embd);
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
        ggml_tensor * result = build_range(ctx, gf, m, n_tokens, in, kv, last_only, r.l0, r.l1, r.embd, r.head, swapped);

        clock.to(run_time_totals().build_ns);
        ggml_backend_sched_reset(sched);
        if (!ggml_backend_sched_alloc_graph(sched, gf)) {
            throw std::runtime_error("gpue: cannot allocate the graph");
        }
        clock.to(run_time_totals().alloc_ns);
        if (in.tokens) {
            ggml_backend_tensor_set(in.tokens, tokens.data(), 0, ggml_nbytes(in.tokens));
        }
        if (in.act) {
            io->set(in.act, act.data());
        }
        clock.to(run_time_totals().input_ns);
        if (in.pos) {
            std::vector<int32_t> pos(n_tokens);
            for (int64_t i = 0; i < n_tokens; i++) {
                pos[i] = (int32_t) (kv.n_past + i);
            }
            ggml_backend_tensor_set(in.pos, pos.data(), 0, ggml_nbytes(in.pos));
            clock.to(run_time_totals().pos_ns);
            // a stage whose layers are all of one kind uses one of the masks only; the other has no memory
            const int64_t n_keys = keys_of(kv, n_tokens);
            if (kv.mask_full == nullptr && in.mask_full->buffer) {
                io->set(in.mask_full, attention_mask(hp, kv.n_past, n_tokens, n_keys, false)->data());
            }
            if (kv.mask_swa == nullptr && in.mask_swa->buffer) {
                io->set(in.mask_swa, attention_mask(hp, kv.n_past, n_tokens, n_keys, true)->data());
            }
        }

        clock.to(run_time_totals().mask_ns);
        ggml_backend_sched_set_eval_callback(sched, op_profile_on() ? op_profile_node : nullptr, nullptr);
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
        std::vector<ggml_tensor *> & k, std::vector<ggml_tensor *> & v, ggml_context ** ctx_out, bool f16 = false) {
    const ggml_type type = f16 ? GGML_TYPE_F16 : GGML_TYPE_F32;
    ggml_init_params ip = { ggml_tensor_overhead() * 2 * layers.size(), nullptr, /*.no_alloc =*/ true };
    ggml_context * ctx = ggml_init(ip);
    for (int il : layers) {
        k[il] = ggml_new_tensor_2d(ctx, type, (int64_t) hp.n_rot * hp.n_head_kv, pad_keys(n_ctx));
        v[il] = ggml_new_tensor_2d(ctx, type, (int64_t) hp.n_rot * hp.n_head_kv, pad_keys(n_ctx));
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
    if (t->op == GGML_OP_MUL_MAT || t->op == GGML_OP_MUL_MAT_ID) {
        name += std::string(" ") + ggml_type_name(t->src[0]->type);
    }
    std::lock_guard<std::mutex> lock(profile_mutex);
    auto & e = profile[name];
    e.first += ns;
    e.second++;
    return true;
}

void op_profile_print(const char * title) {
    std::lock_guard<std::mutex> lock(profile_mutex);
    std::vector<std::pair<std::string, std::pair<int64_t, int64_t>>> rows(profile.begin(), profile.end());
    std::sort(rows.begin(), rows.end(), [](const auto & a, const auto & b) { return a.second.first > b.second.first; });
    int64_t total = 0;
    for (const auto & r : rows) total += r.second.first;
    printf("%s: operations, %.2f s in all\n", title, total / 1e9);
    for (const auto & r : rows) {
        printf("  %-28s %8lld runs %8.3f s %7.1f us each\n", r.first.c_str(), (long long) r.second.second,
                r.second.first / 1e9, r.second.first / 1e3 / (double) r.second.second);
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
using small_set = std::array<ggml_tensor *, 13>;
static std::array<ggml_tensor **, 13> small_weights(layer & l) {
    return {&l.attn_norm, &l.attn_post_norm, &l.wq, &l.wq_b, &l.wk, &l.wk_b, &l.wv, &l.wv_b,
            &l.wo, &l.wo_b, &l.attn_sinks, &l.ffn_gate_inp, &l.ffn_gate_inp_b};
}

// The six expert tensors of a layer (gate, gate bias, up, up bias, down, down bias).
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
            pl.kind[m.hp.is_swa[il] ? 1 : 0] = true;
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
        for (const ggml_tensor * t : *k) {
            if (t != nullptr) return t->ne[1];
        }
        return 0;
    }

    void forget() {
        if (ctx != nullptr) {
            ggml_backend_sched_reset(sched);
            ggml_free(ctx);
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
            pl.pos  = ggml_new_tensor_1d(pl.ctx, GGML_TYPE_I32, n);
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
        kv.flash = fl;
        kv.kept = &kept;
        in = graph_inputs();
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
        if (!ggml_backend_sched_alloc_graph(sched, gf)) {
            forget();
            throw std::runtime_error("gpue: cannot allocate the graph");
        }
        n_tokens = n;
        last_only = last;
        flash = fl;
    }

    // Reads `tokens` at position n_past: the logits of the last one (last) or of all.
    std::vector<float> decode(const std::vector<int32_t> & tokens, int64_t n_past, bool last, bool fl) {
        const hparams & hp = m.hp;
        const int64_t n = (int64_t) tokens.size();
        const int64_t used = n_past + n;
        const int64_t n_keys = std::max(used, std::min(cache_rows(), pad_keys(used)));
        lap clock;
        if (gf == nullptr || n != n_tokens || n_keys != kept.n_keys || last != last_only || fl != flash) {
            build(n, n_keys, last, fl);
            clock.to(run_time_totals().build_ns);
        }
        ggml_backend_tensor_set(in.tokens, tokens.data(), 0, ggml_nbytes(in.tokens));
        clock.to(run_time_totals().input_ns);
        std::vector<int32_t> pos(n);
        std::vector<int64_t> rows(n);
        for (int64_t i = 0; i < n; i++) {
            pos[i]  = (int32_t) (n_past + i);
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
        ggml_backend_sched_set_eval_callback(sched, op_profile_on() ? op_profile_node : nullptr, nullptr);
        if (ggml_backend_sched_graph_compute(sched, gf) != GGML_STATUS_SUCCESS) {
            throw std::runtime_error("gpue: the graph did not compute");
        }
        clock.to(run_time_totals().compute_ns);
        std::vector<float> out(ggml_nelements(result));
        places[place_of(hp.n_layer)].io->get(result, out.data(), out.size() * sizeof(float));
        clock.to(run_time_totals().output_ns);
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
    v_.assign(hp.n_layer, nullptr);
    direct_.reset(new direct(m, n_threads, devices, op_offload, k_, v_));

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
            buf = alloc_kv(hp, n_ctx, mine, direct_->places[p].backend, k_, v_, &ctx, kv_f16);
        } catch (...) {
            for (ggml_backend_buffer_t b : kv_buffers_) ggml_backend_buffer_free(b);
            for (ggml_context * c : kv_ctx_) ggml_free(c);
            throw;
        }
        kv_ctx_.push_back(ctx);
        kv_buffers_.push_back(buf);
    }
}

session::~session() {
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
    std::vector<float> out = direct_->decode(tokens, n_past_, !all_logits, flash_);
    n_past_ += (int) tokens.size();
    return out;
}

void session::rewind(int n_past) {
    if (n_past < 0 || n_past > n_past_) {
        throw std::runtime_error("gpue: cannot rewind to a position that was not read");
    }
    n_past_ = n_past;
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
                const size_t size = ggml_nbytes(src);
                staged_tensor st = { job, il, i, (const char *) src->data, size, -1 };
                times.bytes += (int64_t) size;
                if (!staging.empty()) {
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
                ggml_backend_tensor_set(slot->t[st.i], st.data, 0, st.size);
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
        int ring_slots, int min_batch, bool kv_f16)
        : m_(m), n_ctx_(n_ctx), ring_slots_(ring_slots), min_batch_(min_batch), n_threads_(n_threads > 0 ? n_threads : 1) {
    if (n_ctx <= 0) {
        throw std::runtime_error("gpue: the context size must be positive");
    }
    const hparams & hp = m.hp;
    k_.assign(hp.n_layer, nullptr);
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
                    s->sh->io.room(std::max<size_t>(4u << 20, (size_t) n_ctx * (size_t) hp.n_embd * sizeof(float)));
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
                s->kv_buf = alloc_kv(hp, n_ctx, layers, sh.device ? sh.device : sh.cpu, k_, v_, &s->kv_ctx, kv_f16);
            }
            // the expert ring: for layers of a device stage whose experts stayed in the file mapping
            if (ring_slots > 0 && s->device >= 0) {
                for (int il : layers) {
                    if (m.layers[il].ffn_up_exps->buffer == m.buffer) {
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
            {
                std::vector<int> streamed;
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
                    slot.t[i] = ggml_dup_tensor(slot.ctx, *expert_tensors(shape, i));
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
                    largest = std::max(largest, ggml_nbytes(sh.slots[0].t[i]));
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
                    sh->keep_awake(std::max(0, sleep_ms), std::max(16, size), always != 0, own != 0);
                });
            }
            index++;
        }
    }
}

void pipeline::release() {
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
                kv.n_past = j.n_past;
                kv.flash = flash_;
                for (int il = s.r.l0; il < s.r.l1; il++) {
                    ggml_tensor *& kept = m_.hp.is_swa[il] ? kv.mask_swa : kv.mask_full;
                    if (kept == nullptr) {
                        kept = s.sh->mask(m_.hp, j.n_past, (int64_t) j.tokens.size(), keys_of(kv, (int64_t) j.tokens.size()),
                                m_.hp.is_swa[il], flash_);
                    }
                }
                if (!streams(s, j)) {
                    computing_lock computing(*s.sh);
                    j.act = run(m_, s.sh->sched, j.tokens, j.act, kv, j.last_only, s.r, nullptr, &s.sh->io, &j.act);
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
                            j.act = run(m_, s.sh->sched, j.tokens, j.act, kv, j.last_only, one, nullptr, &s.sh->io, &j.act);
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
                            j.act = run(m_, s.sh->sched, j.tokens, j.act, kv, j.last_only, one, &l, &s.sh->io, &j.act);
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
    // A chunk too short to stream experts for (generated tokens, a short further question): nothing can
    // overlap, and the workers are idle (decode returns only when all its chunks are through), so the
    // work is done right here.
    const bool few = chunk >= n && n < min_batch_ && getenv("GPUE_NO_INLINE") == nullptr;
    const int64_t token_before = last_token_ns_;  // when the generated token before this one was through (0: none)
    last_token_ns_ = 0;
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
                if (split_on()) {
                    // the experts of a generated token have threads of their own then (split.h); ggml's would
                    // only wait beside them, on the same processors
                    ggml_backend_cpu_set_n_threads(small_->cpu, n == 1 ? 1 : n_threads_);
                } else if (gen_threads_ > 0 && gen_threads_ < n_threads_) {
                    ggml_backend_cpu_set_n_threads(small_->cpu, n == 1 ? gen_threads_ : n_threads_);
                }
                const int64_t t_before = share::now_ns();
                park();
                if (gen_) {
                    sync_kv(true);
                }
                const int64_t t_graph = share::now_ns(), experts_before = split_ns();
                std::vector<float> out = small_->decode(tokens, n_past_, !all_logits, flash_);
                if (n == 1) {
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
                return out;
            } catch (const std::exception & e) {
                // (for example no room on a device for the graph's memory) the stages below still work:
                // they write the same rows of the caches again
                fprintf(stderr, "gpue: the kept graph cannot be used for %d tokens (%s); going stage by stage\n", n, e.what());
                small_max_ = n > 64 ? 64 : 0;  // (a long chunk did not fit: a few tokens still may)
            }
        }
    }
    if (few && n <= 64) {
        // Stage by stage (GPUE_SMALL_STAGED=1 asks for this): the stages run one after the other.
        // Handing such a job from worker thread to worker thread cost more than computing it (36
        // stages: about 60 ms per token on the development PC).
        kv_home();
        std::vector<float> act;
        for (share * sh : shares_of(stages_)) {
            sh->awake_until = share::now_ns() + 500 * 1000000ll;
        }
        for (auto & stage_ptr : stages_) {
            stage & s = *stage_ptr;
            kv_view kv;
            kv.k = &k_;
            kv.v = &v_;
            kv.n_past = n_past_;
            kv.flash = flash_;
            for (int il = s.r.l0; il < s.r.l1; il++) {
                ggml_tensor *& kept = m_.hp.is_swa[il] ? kv.mask_swa : kv.mask_full;
                if (kept == nullptr) {
                    kept = s.sh->mask(m_.hp, n_past_, n, keys_of(kv, n), m_.hp.is_swa[il], flash_);
                }
            }
            computing_lock computing(*s.sh);
            lap whole;
            act = run(m_, s.sh->sched, tokens, act, kv, !all_logits, s.r, nullptr, &s.sh->io, &act);
            if (s.device >= 0 && s.device < 2) {
                const int kind = 2 * s.device + (s.stream_layers.empty() ? 0 : 1);
                whole.to(run_time_totals().small_ns[kind]);
                run_time_totals().small_n[kind]++;
            }
        }
        n_past_ += n;
        if (gen_) {
            gen_->home_rows = n_past_;
        }
        return act;
    }
    kv_home();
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
    return out;
}

void pipeline::rewind(int n_past) {
    if (n_past < 0 || n_past > n_past_) {
        throw std::runtime_error("gpue: cannot rewind to a position that was not read");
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
    if (stages_.empty() || !small_) {
        return false;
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
        ggml_init_params ip = { ggml_tensor_overhead() * 13 * g->moved.size(), nullptr, /*.no_alloc =*/ true };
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

} // namespace gpue
