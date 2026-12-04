// GPUEnsemble engine: its own executor on top of ggml (see engine/README.md).
#pragma once

#include "ggml.h"
#include "ggml-backend.h"
#include "gguf.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

namespace gpue {

// What the architectures the engine reads need from the GGUF metadata: gpt-oss, Qwen3 with experts
// (qwen3moe) or without (qwen3), and Qwen3.5's without experts (qwen35) or with (qwen35moe): most of its
// layers have linear attention with a state in place of keys and values. The differences are the fields
// under `arch`.
struct hparams {
    std::string arch;                // general.architecture
    bool    qk_norm       = false;   // queries and keys pass an RMS norm before the rotation (Qwen3)
    bool    gate_all      = false;   // the router's softmax is over all experts and the picked ones are scaled to sum 1
                                     // (Qwen3); else the softmax is over the picked ones (gpt-oss)
    bool    swiglu_oai    = true;    // gpt-oss's activation of the experts; else silu(gate) * up

    int32_t n_layer       = 0;
    int32_t n_embd        = 0;
    int32_t n_head        = 0;
    int32_t n_head_kv     = 0;
    int32_t n_rot         = 0;   // dimensions of one attention head
    int32_t n_rope        = 0;   // of those, the ones the position rotates (all of them outside Qwen3.5)
    int32_t n_expert      = 0;   // 0: no experts, each layer has one feed-forward block (see layer)
    int32_t n_expert_used = 0;
    int32_t n_vocab       = 0;
    int32_t n_ctx_train   = 0;
    int32_t n_swa         = 0;   // tokens a sliding-window layer looks back at
    float   norm_rms_eps  = 1e-5f;
    float   expert_weights_scale = 0.0f;

    // RoPE, as llama.cpp derives it from the file (llama_context's constructor)
    float   rope_freq_base  = 10000.0f;
    float   rope_freq_scale = 1.0f;
    int32_t n_ctx_orig_yarn = 0;
    float   yarn_ext_factor  = 0.0f;
    float   yarn_attn_factor = 1.0f;
    float   yarn_beta_fast   = 32.0f;
    float   yarn_beta_slow   = 1.0f;

    std::vector<bool> is_swa;    // per layer: sliding window (true) or the whole context

    // Qwen3.5. A layer with linear attention (a gated delta net, is_recr) keeps no keys and values: it
    // carries a state from token to token (see state_sizes). The other layers' query matrix also gives a
    // gate for the attention's output (gated_attn), and positions rotate the heads in interleaved
    // sections (rope_sections, four position numbers per token: n_pos).
    std::vector<bool> is_recr;
    bool    gated_attn  = false;
    int32_t n_pos       = 1;
    std::array<int32_t, 4> rope_sections = {0, 0, 0, 0};
    int32_t ssm_d_conv  = 0;   // taps of the convolution over the last tokens
    int32_t ssm_d_inner = 0;   // value heads x dimensions of one
    int32_t ssm_d_state = 0;   // dimensions of a key head and of a value head
    int32_t ssm_dt_rank = 0;   // value heads
    int32_t ssm_n_group = 0;   // key heads

    // qwen4exp (Qwen3.8-Flash-Next). In place of one residual and layer norms the model carries n_hc
    // residual streams ([n_embd, n_hc] for each token): a small mixer reads them into one input before
    // each block and says how much of the block's output each stream takes (hyper-connections).
    // n_act is what one token hands from layer to layer. Its linear attention gates the output with a
    // sigmoid (gdn_sigmoid), Qwen3.5's with silu.
    int32_t n_hc        = 0;
    int32_t hc_low_rank = 0;
    bool    gdn_sigmoid = false;
    int64_t n_act() const { return n_hc > 0 ? (int64_t) n_embd * n_hc : n_embd; }
    // qwen4exp's embedding of hashed token n-grams (PLE), in one layer (ple_layer, -1: none): each token
    // gathers ple_heads rows of a table, picked by hashes of the token with the one, two, ... tokens
    // before it (see ple_rows in forward.cpp), and a short convolution over the last tokens follows,
    // dilated by the n-gram size. The layer keeps that convolution's last inputs behind its own state.
    int32_t ple_layer = -1;
    int32_t ple_ngram = 0, ple_per_ngram = 0, ple_heads = 0, ple_head_dim = 0, ple_kernel = 0;
    int32_t ple_eos = 0;
    std::vector<uint64_t> ple_multipliers, ple_offsets, ple_vocab;
    // qwen4exp's attention over selected blocks of the context (QSA; qsa_ratio 0: the usual attention). The
    // tokens are grouped into blocks of qsa_ratio in the order read. An indexer gives each block that ends
    // at or before a token a score for that token (indexer keys and queries of idx_dim numbers, idx_heads
    // query heads), and the token looks at the qsa_top_k / qsa_ratio best blocks and at the tokens after
    // its last whole block.
    int32_t qsa_ratio = 0, qsa_top_k = 0, idx_dim = 0, idx_heads = 0;
    int64_t ple_history() const { return (int64_t) (ple_kernel - 1) * ple_ngram; }  // tokens the convolution looks back

    bool    recurrent() const { return std::find(is_recr.begin(), is_recr.end(), true) != is_recr.end(); }
    bool    recr(int il) const { return il < (int) is_recr.size() && is_recr[il]; }
    // a recurrent layer's state: the last ssm_d_conv - 1 inputs of the convolution, and the delta net's memory
    int64_t conv_state_size() const { return (int64_t) (ssm_d_conv - 1) * (ssm_d_inner + 2 * ssm_n_group * ssm_d_state); }
    // (the layer with the n-gram embedding keeps that convolution's history after its own)
    int64_t conv_state_size(int il) const { return conv_state_size() + (il == ple_layer ? ple_history() * n_act() : 0); }
    int64_t net_state_size() const { return (int64_t) ssm_d_state * ssm_d_inner; }
};

// Tensors an architecture does not have are null (the biases and sinks outside gpt-oss, the norms of
// queries and keys outside Qwen3). A model without experts keeps its feed-forward block's three matrices
// in ffn_gate_exps, ffn_up_exps and ffn_down_exps, so that everything said of "the experts" of a layer
// (kept in RAM, streamed through the ring, parked) holds for its feed-forward block.
struct layer {
    ggml_tensor * attn_norm      = nullptr;
    ggml_tensor * attn_post_norm = nullptr;  // the norm before the feed-forward part (ffn_norm in Qwen3's files)
    ggml_tensor * attn_q_norm    = nullptr, * attn_k_norm = nullptr;
    ggml_tensor * wq = nullptr, * wq_b = nullptr;
    ggml_tensor * wk = nullptr, * wk_b = nullptr;
    ggml_tensor * wv = nullptr, * wv_b = nullptr;
    ggml_tensor * wo = nullptr, * wo_b = nullptr;
    ggml_tensor * attn_sinks     = nullptr;
    ggml_tensor * ffn_gate_inp   = nullptr, * ffn_gate_inp_b  = nullptr;
    ggml_tensor * ffn_gate_exps  = nullptr, * ffn_gate_exps_b = nullptr;
    ggml_tensor * ffn_up_exps    = nullptr, * ffn_up_exps_b   = nullptr;
    ggml_tensor * ffn_down_exps  = nullptr, * ffn_down_exps_b = nullptr;
    // linear attention (Qwen3.5). The matrices that read the same input come as two tensors or as one
    // (wqkv_z: queries, keys, values, then the output gate; ssm_beta_alpha: beta, then alpha).
    ggml_tensor * wqkv = nullptr, * wqkv_gate = nullptr, * wqkv_z = nullptr;
    ggml_tensor * ssm_beta = nullptr, * ssm_alpha = nullptr, * ssm_beta_alpha = nullptr;
    ggml_tensor * ssm_conv1d = nullptr, * ssm_dt = nullptr, * ssm_a = nullptr;
    ggml_tensor * ssm_norm = nullptr, * ssm_out = nullptr;
    // qwen4exp: the mixers before the attention and before the experts (see hparams::n_hc). down and
    // inject read the same input and come as two tensors or as one (down, then inject).
    ggml_tensor * hc_attn_norm = nullptr, * hc_attn_up = nullptr;
    ggml_tensor * hc_attn_down = nullptr, * hc_attn_inject = nullptr, * hc_attn_down_inject = nullptr;
    ggml_tensor * hc_ffn_norm = nullptr, * hc_ffn_up = nullptr;
    ggml_tensor * hc_ffn_down = nullptr, * hc_ffn_inject = nullptr, * hc_ffn_down_inject = nullptr;
    // qwen4exp, the layer with the n-gram embedding: the table, what reads a token's rows of it, and the convolution
    ggml_tensor * ple_table = nullptr, * ple_key = nullptr, * ple_value = nullptr;
    ggml_tensor * ple_norm_key = nullptr, * ple_norm_query = nullptr, * ple_norm_conv = nullptr, * ple_conv1d = nullptr;
    // qwen4exp, a layer whose attention looks at selected blocks: the indexer's projections and norms
    ggml_tensor * idx_q = nullptr, * idx_k = nullptr, * idx_q_norm = nullptr, * idx_k_norm = nullptr;
    // qwen35moe: one more feed-forward block that every token passes, beside the picked experts, with a gate of its own
    ggml_tensor * ffn_gate_inp_shexp = nullptr;
    ggml_tensor * ffn_gate_shexp = nullptr, * ffn_up_shexp = nullptr, * ffn_down_shexp = nullptr;
};

// Every weight of a layer but its experts (or feed-forward block), as the addresses of the pointers.
inline std::vector<ggml_tensor **> small_tensors(layer & l) {
    return {&l.attn_norm, &l.attn_post_norm, &l.wq, &l.wq_b, &l.wk, &l.wk_b, &l.wv, &l.wv_b, &l.wo, &l.wo_b,
            &l.attn_sinks, &l.ffn_gate_inp, &l.ffn_gate_inp_b, &l.attn_q_norm, &l.attn_k_norm,
            &l.wqkv, &l.wqkv_gate, &l.wqkv_z, &l.ssm_beta, &l.ssm_alpha, &l.ssm_beta_alpha,
            &l.ssm_conv1d, &l.ssm_dt, &l.ssm_a, &l.ssm_norm, &l.ssm_out,
            &l.ffn_gate_inp_shexp, &l.ffn_gate_shexp, &l.ffn_up_shexp, &l.ffn_down_shexp,
            &l.hc_attn_norm, &l.hc_attn_up, &l.hc_attn_down, &l.hc_attn_inject, &l.hc_attn_down_inject,
            &l.hc_ffn_norm, &l.hc_ffn_up, &l.hc_ffn_down, &l.hc_ffn_inject, &l.hc_ffn_down_inject,
            &l.idx_q, &l.idx_k, &l.idx_q_norm, &l.idx_k_norm,
            &l.ple_table, &l.ple_key, &l.ple_value, &l.ple_norm_key, &l.ple_norm_query, &l.ple_norm_conv, &l.ple_conv1d};
}

// A model file mapped into memory: the tensors point into the mapping (nothing is copied).
struct model {
    hparams              hp;
    ggml_tensor *        tok_embd    = nullptr;
    ggml_tensor *        output_norm = nullptr;
    ggml_tensor *        output      = nullptr;
    ggml_tensor *        hc_head_norm = nullptr, * hc_head_down = nullptr, * hc_head_up = nullptr;  // qwen4exp: in place of output_norm
    std::vector<layer>   layers;

    gguf_context *        gguf   = nullptr;
    ggml_context *        ctx    = nullptr;  // tensor headers
    ggml_backend_buffer_t buffer = nullptr;  // the mapping, as a host buffer
    void *                map    = nullptr;
    std::string           path;               // the file, for load_into_ram
    size_t                map_size = 0;

    // Set by place_model. layer_device[il] is the index (into the device list given to place_model) of
    // the device that holds layer il, or -1 for the host; entry n_layer is the output norm and matrix.
    std::vector<int>                   layer_device;
    std::vector<ggml_context *>        placed_ctx;      // headers of the copies on the devices
    std::vector<ggml_backend_buffer_t> placed_buffers;  // and their memory

    model() = default;
    model(const model &) = delete;
    model & operator=(const model &) = delete;
    ~model();
};

// Loads a GGUF of an architecture the engine reads. Throws std::runtime_error with a message that names what is missing.
void load_model(const std::string & path, model & m);

// Where the weights go. Layers the lists do not cover stay on the host (in the file mapping).
struct placement {
    std::vector<int>  layer_device;     // per layer and one more entry for the output: device index or -1
    std::vector<bool> experts_on_host;  // per layer: keep the expert matrices and biases in RAM
};

// Copies the weights of the placed layers to their devices. Call once, before any session is made.
// The devices must outlive the model.
void place_model(model & m, const std::vector<ggml_backend_t> & devices, const placement & p);

// Reads the weights that are still in the file mapping (after place_model: the ones left on the host)
// into memory of the process and lets go of the file. Copies to a device are much faster from such
// memory than from a mapped file when RAM is tight, and the file's pages no longer compete for it.
void load_into_ram(model & m);

// Logits of every token of `tokens`, read as one sequence from position 0 with nothing cached:
// n_vocab values for each token, in order. The reference path: one graph on the CPU.
std::vector<float> forward_reference(const model & m, const std::vector<int32_t> & tokens, int n_threads);

struct direct;  // one graph over all layers, kept from call to call (forward.cpp)

// One conversation: remembers the keys and values of the tokens read so far, so that each call computes
// only the new tokens. Reading a prompt in chunks, then generating token by token, is a series of decode calls.
struct kept_states;

class session {
public:
    // `devices` is the list given to place_model (empty when the model stays on the host). The keys and
    // values of a layer live on that layer's device. With op_offload, ggml may run large operations whose
    // weights are in RAM on a device, as llama.cpp does by default. kv_f16: the keys and values are kept
    // in 16-bit, as llama.cpp keeps them (see pipeline).
    session(const model & m, int n_ctx, int n_threads, const std::vector<ggml_backend_t> & devices = {},
            bool op_offload = false, bool kv_f16 = false);
    ~session();
    session(const session &) = delete;
    session & operator=(const session &) = delete;

    // Reads `tokens` after what was read before. Returns n_vocab logits for each of them (all_logits)
    // or for the last one only.
    std::vector<float> decode(const std::vector<int32_t> & tokens, bool all_logits = false);

    int  n_past() const { return n_past_; }
    // Flash attention (as llama.cpp's -fa 1): no n_keys x n_tokens matrix, so long chunks fit. Keys and values pass through 16-bit.
    void set_flash(bool on) { flash_ = on; }
    // Forgets everything after the first n_past tokens (to reuse the start of an earlier prompt).
    // A model with recurrent layers (Qwen3.5) can only go back to where it is, to 0 or to the position
    // remember() was called at: can_rewind tells the nearest of those that is not after n_past.
    void rewind(int n_past);
    int  can_rewind(int n_past) const;
    void remember();  // keeps the recurrent state of this position (nothing to do for other models)

private:
    const model &              m_;
    int                        n_ctx_  = 0;
    int                        n_past_ = 0;
    bool                       flash_  = false;
    int                        kept_at_ = -1;          // the position remember() kept (-1: none)
    std::shared_ptr<struct kept_states> states_;     // remember(): copies of the recurrent states, where they are
    std::vector<int32_t>       seen_;                // the tokens read so far (a model that hashes token n-grams reads them)
    // per layer, [n_rot * n_head_kv, n_ctx rounded up to 256]; for a recurrent layer its two states instead
    std::vector<ggml_tensor *> k_, v_;
    std::vector<ggml_tensor *> x_;                   // per layer whose attention picks blocks: the indexer's keys, [idx_dim, rows as k_]
    std::vector<ggml_context *>        kv_ctx_;      // per device (the host last): headers of the keys and values
    std::vector<ggml_backend_buffer_t> kv_buffers_;
    std::unique_ptr<direct>    direct_;              // the graph over all layers and its scheduler
};

// Where the time of the runs went since the start (summed over all threads): for measurements.
struct run_times {
    std::atomic<int64_t> build_ns{0};    // making the graph
    std::atomic<int64_t> alloc_ns{0};    // giving it memory
    std::atomic<int64_t> input_ns{0};    // tokens or activations in
    std::atomic<int64_t> pos_ns{0};      // positions in
    std::atomic<int64_t> mask_ns{0};     // attention masks in (or made on the device)
    std::atomic<int64_t> compute_ns{0};  // the graph itself
    std::atomic<int64_t> output_ns{0};   // activations or logits out (on a GPU this also waits for the kernels)
    std::atomic<int64_t> slot_ns{0};     // a stage waiting for its experts to arrive in the ring
    std::atomic<int64_t> device_ns{0};   // a stage waiting for another stage to leave the device
    // stages of a few tokens (generation), whole runs: [2 * device + (1 if the stage's experts are in RAM)]
    // for the first two devices; small_n counts them
    std::atomic<int64_t> small_ns[4] = {};
    std::atomic<int64_t> small_n[4] = {};
};
run_times & run_time_totals();

// Per-operation times, for finding where a token's time goes (gpue-compare --profile). While on, graphs
// compute one node at a time and wait for the device after each, so the whole is slower than usual;
// compare the shares, not the totals. op_profile_node is the scheduler's eval callback (user_data unused).
void op_profile(bool on);
bool op_profile_node(struct ggml_tensor * t, bool ask, void * user_data);
void op_profile_print(const char * title);  // prints and clears

// The staged executor: the layers are cut into stages where the device changes, and each stage has its
// own thread. Between stages only the activations travel. A prompt read in chunks overlaps: while a later
// stage computes one chunk, the stages before it compute the next ones. The numbers are those of a session
// reading the same chunks.
class pipeline {
public:
    // ring_slots > 0 turns on expert streaming: a device whose layers keep their experts in RAM gets that
    // many slots, each as large as one layer's experts. A loader thread of the device copies the experts of
    // the coming layers into free slots, in the order the chunks will use them, so chunks of at least
    // min_batch tokens compute their experts on the device (shorter ones stay on the CPU).
    // The stages on one device share its scheduler, ring and one worker thread. With the layers placed on
    // two devices in turn, one device computes a layer while the other takes in the next layer's experts.
    pipeline(const model & m, int n_ctx, int n_threads, const std::vector<ggml_backend_t> & devices = {},
             bool op_offload = false, int ring_slots = 0, int min_batch = 600, bool kv_f16 = false);
    // kv_f16: the keys and values are kept in 16-bit, as llama.cpp keeps them. Flash attention reads
    // them in 16-bit anyway, so with it the results are the same, the memory is half, and nothing is
    // converted again for every token.
    ~pipeline();
    pipeline(const pipeline &) = delete;
    pipeline & operator=(const pipeline &) = delete;

    // Reads `tokens` after what was read before, `chunk` tokens at a time (0: all at once). Returns the
    // logits of every token (all_logits) or of the last one.
    std::vector<float> decode(const std::vector<int32_t> & tokens, int chunk = 0, bool all_logits = false);

    int  n_past() const { return n_past_; }
    int  n_stages() const;
    void set_flash(bool on) { flash_ = on; }  // before the first decode
    // how many times a layer's experts were copied to a device so far (0 without the ring)
    int64_t ring_loads() const { return ring_loads_.load(); }
    // Where the ring's loader threads spent their time (summed over the devices).
    struct ring_times {
        std::atomic<int64_t> bytes{0};         // sent to the devices
        std::atomic<int64_t> staged_bytes{0};  // of those, through page-locked memory
        std::atomic<int64_t> stage_ns{0};      // copying into the page-locked memory
        std::atomic<int64_t> upload_ns{0};     // host to device
    };
    const ring_times & ring_time() const { return ring_times_; }
    // Where the time of single generated tokens went so far (the kept graph of a few tokens).
    struct token_times {
        int64_t tokens = 0;
        int64_t graph_ns = 0;    // the whole graph of a token: devices, experts in RAM, copies between them
        int64_t expert_ns = 0;   // of graph_ns: the experts in RAM, when groups of processors compute them (GPUE_SPLIT; else 0)
        int64_t before_ns = 0;   // before the graph: experts parked to the ring, keys and values brought to the generation device
    };
    const token_times & token_time() const { return token_times_; }
    void rewind(int n_past);          // as session's
    bool recurrent() const { return m_.hp.recurrent(); }
    int  can_rewind(int n_past) const;
    void remember();

    // Generation on one device. With the layers placed on two devices in turn, a generated token makes
    // each device work a few milliseconds at a time with pauses while the other has its turn, and a card
    // may clock down in those pauses (the card with the display did on the development PC). After this
    // call the kept graph of a few tokens computes the attention of every layer whose experts are in RAM
    // on `device`: the device gets a copy of those layers' small weights (everything but the experts)
    // and of their keys and values. Rows written on one side are copied to the other when it is used
    // next, so long chunks keep the placement the model was given. device < 0: back to that placement
    // for generation too. Returns false, changing nothing, when the device has no room or nothing would
    // move. Call between decodes.
    bool generate_on(int device);
    int  generation_device() const;  // -1: none
    // CPU threads for a single generated token (0: as many as for everything else). On the development
    // PC (two processors of 8 cores) 8 threads generated faster than 16, while prompts want them all.
    void set_gen_threads(int n) { gen_threads_ = n; }
    // The keep-awake threads (the experiment GPUE_AWAKE, when it is set) work or rest.
    void keep_awake(bool on);

private:
    struct stage;
    struct job {
        std::vector<int32_t> tokens;   // for the first stage
        std::vector<float>   act;      // for the others; the last stage leaves its result here
        int64_t              n_past = 0;
        bool                 last_only = false;
        bool                 stop = false;
        std::string          error;
        int64_t              id = 0;   // order of entry, names the job to the expert ring
    };
    void work(size_t i);
    void push(size_t i, job && j);
    void release();
    bool streams(const stage & s, const job & j) const;
    struct gen_plan;
    void sync_kv(bool to_gen);
    void kv_home();
    void park();

    const model &                       m_;
    int                                 n_ctx_  = 0;
    int                                 n_past_ = 0;
    std::vector<ggml_tensor *>          k_, v_;
    std::vector<ggml_tensor *>          x_;            // per layer whose attention picks blocks: the indexer's keys
    std::vector<std::unique_ptr<stage>> stages_;
    std::mutex                          done_mutex_;
    std::condition_variable             done_ready_;
    std::deque<job>                     done_;
    int                                 ring_slots_ = 0;
    int                                 min_batch_  = 600;
    int64_t                             next_id_    = 1;
    bool                                flash_      = false;
    std::unique_ptr<direct>             small_;        // for a few tokens: one graph over all layers
    int                                 small_max_ = 1 << 30;  // the most tokens it is tried for (0: it failed)
    std::unique_ptr<gen_plan>           gen_;          // generation on one device (generate_on)
    int64_t                             last_token_ns_ = 0;  // when the last generated token was through (0: another chunk since)
    int64_t                             last_kick_ns_ = 0;   // when the keep-awake thread was last set to work in a run
    int                                 n_threads_ = 1, gen_threads_ = 0;
    int                                 park_ = 0;     // GPUE_PARK: 1 every device with a ring, 2 the generation device only
    int64_t                             park_id_ = -1; // names what is loaded to be parked to the ring (the chunks count up from 1)
    std::vector<std::array<ggml_tensor *, 6>> parked_; // per layer: its experts in a ring slot (null: not parked); empty: none
    std::atomic<int64_t>                ring_loads_{0};
    ring_times                          ring_times_;
    token_times                         token_times_;
    int                                 kept_at_ = -1;  // remember(): position and copies of the recurrent states
    std::shared_ptr<struct kept_states> states_;
    std::vector<int32_t>                seen_;          // the tokens read so far (a model that hashes token n-grams reads them)
};

} // namespace gpue
