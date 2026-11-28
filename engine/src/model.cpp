#define _CRT_SECURE_NO_WARNINGS  // fopen in load_into_ram (MSVC)

#include "gpue.h"
#include "split.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <thread>
#include <vector>

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace gpue {

namespace {

[[noreturn]] void fail(const std::string & what) {
    throw std::runtime_error("gpue: " + what);
}

void * map_file(const std::string & path, size_t & size) {
#ifdef _WIN32
    HANDLE file = CreateFileA(path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (file == INVALID_HANDLE_VALUE) {
        fail("cannot open " + path);
    }
    LARGE_INTEGER n;
    GetFileSizeEx(file, &n);
    size = (size_t) n.QuadPart;
    HANDLE mapping = CreateFileMappingA(file, nullptr, PAGE_READONLY, 0, 0, nullptr);
    CloseHandle(file);
    if (mapping == nullptr) {
        fail("cannot map " + path);
    }
    void * p = MapViewOfFile(mapping, FILE_MAP_READ, 0, 0, 0);
    CloseHandle(mapping);
    if (p == nullptr) {
        fail("cannot map " + path);
    }
    return p;
#else
    const int fd = open(path.c_str(), O_RDONLY);
    if (fd < 0) {
        fail("cannot open " + path);
    }
    struct stat st;
    fstat(fd, &st);
    size = (size_t) st.st_size;
    void * p = mmap(nullptr, size, PROT_READ, MAP_SHARED, fd, 0);
    close(fd);
    if (p == MAP_FAILED) {
        fail("cannot map " + path);
    }
    return p;
#endif
}

void unmap_file(void * p, size_t size) {
#ifdef _WIN32
    (void) size;
    UnmapViewOfFile(p);
#else
    munmap(p, size);
#endif
}

// A read-only view of the bytes [first, end) of the file, for load_into_ram's GPUE_RAM_MAP. Returns the
// address of byte `first`; `view` and `view_size` are what unmap_file takes.
char * map_range(const std::string & path, uint64_t first, uint64_t end, void *& view, size_t & view_size) {
    const uint64_t grain = 64 * 1024;  // Windows maps at multiples of this; a multiple of the page size elsewhere
    const uint64_t start = first & ~(grain - 1);
    view_size = (size_t) (end - start);
#ifdef _WIN32
    HANDLE file = CreateFileA(path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (file == INVALID_HANDLE_VALUE) {
        fail("cannot open " + path);
    }
    HANDLE mapping = CreateFileMappingA(file, nullptr, PAGE_READONLY, 0, 0, nullptr);
    CloseHandle(file);
    if (mapping == nullptr) {
        fail("cannot map " + path);
    }
    view = MapViewOfFile(mapping, FILE_MAP_READ, (DWORD) (start >> 32), (DWORD) (start & 0xffffffffu), view_size);
    CloseHandle(mapping);
    if (view == nullptr) {
        fail("cannot map " + path);
    }
#else
    const int fd = open(path.c_str(), O_RDONLY);
    if (fd < 0) {
        fail("cannot open " + path);
    }
    view = mmap(nullptr, view_size, PROT_READ, MAP_SHARED, fd, (off_t) start);
    close(fd);
    if (view == MAP_FAILED) {
        fail("cannot map " + path);
    }
#endif
    return (char *) view + (first - start);
}

struct reader {
    const gguf_context * g;
    std::string          arch;

    int64_t find(const std::string & key, bool required) const {
        const std::string full = key.rfind("general.", 0) == 0 || key.rfind("tokenizer.", 0) == 0 ? key : arch + "." + key;
        const int64_t id = gguf_find_key(g, full.c_str());
        if (id < 0 && required) {
            fail("the file has no " + full);
        }
        return id;
    }

    // integers are stored as u32 by the converters, but accept any integer type
    bool get_int(const std::string & key, int32_t & out, bool required = true) const {
        const int64_t id = find(key, required);
        if (id < 0) {
            return false;
        }
        switch (gguf_get_kv_type(g, id)) {
            case GGUF_TYPE_UINT32: out = (int32_t) gguf_get_val_u32(g, id); break;
            case GGUF_TYPE_INT32:  out = gguf_get_val_i32(g, id); break;
            case GGUF_TYPE_UINT64: out = (int32_t) gguf_get_val_u64(g, id); break;
            case GGUF_TYPE_INT64:  out = (int32_t) gguf_get_val_i64(g, id); break;
            case GGUF_TYPE_UINT16: out = gguf_get_val_u16(g, id); break;
            case GGUF_TYPE_UINT8:  out = gguf_get_val_u8(g, id); break;
            default: fail(std::string(gguf_get_key(g, id)) + " is not an integer");
        }
        return true;
    }

    bool get_float(const std::string & key, float & out, bool required = true) const {
        const int64_t id = find(key, required);
        if (id < 0) {
            return false;
        }
        switch (gguf_get_kv_type(g, id)) {
            case GGUF_TYPE_FLOAT32: out = gguf_get_val_f32(g, id); break;
            case GGUF_TYPE_FLOAT64: out = (float) gguf_get_val_f64(g, id); break;
            default: fail(std::string(gguf_get_key(g, id)) + " is not a number");
        }
        return true;
    }

    bool get_str(const std::string & key, std::string & out, bool required = true) const {
        const int64_t id = find(key, required);
        if (id < 0) {
            return false;
        }
        if (gguf_get_kv_type(g, id) != GGUF_TYPE_STRING) {
            fail(std::string(gguf_get_key(g, id)) + " is not text");
        }
        out = gguf_get_val_str(g, id);
        return true;
    }
};

void read_hparams(const gguf_context * g, hparams & hp) {
    reader r{g, ""};
    r.get_str("general.architecture", r.arch);
    if (r.arch != "gpt-oss") {
        fail("this engine reads the gpt-oss architecture so far, not " + r.arch);
    }
    r.get_int("block_count", hp.n_layer);
    r.get_int("embedding_length", hp.n_embd);
    r.get_int("context_length", hp.n_ctx_train);
    r.get_int("attention.head_count", hp.n_head);
    hp.n_head_kv = hp.n_head;
    r.get_int("attention.head_count_kv", hp.n_head_kv, false);
    hp.n_rot = hp.n_embd / hp.n_head;
    r.get_int("attention.key_length", hp.n_rot, false);
    r.get_int("rope.dimension_count", hp.n_rot, false);
    r.get_int("expert_count", hp.n_expert);
    r.get_int("expert_used_count", hp.n_expert_used);
    r.get_float("attention.layer_norm_rms_epsilon", hp.norm_rms_eps);
    r.get_int("attention.sliding_window", hp.n_swa);
    r.get_float("expert_weights_scale", hp.expert_weights_scale, false);

    const int64_t tokens = gguf_find_key(g, "tokenizer.ggml.tokens");
    if (tokens < 0) {
        fail("the file has no tokenizer.ggml.tokens");
    }
    hp.n_vocab = (int32_t) gguf_get_arr_n(g, tokens);

    // every other layer looks back at a window, starting with the first (llama.cpp: load_swa_pattern(ml, 2))
    int32_t n_pattern = 2;
    const int64_t pat = gguf_find_key(g, "gpt-oss.attention.sliding_window_pattern");
    if (pat >= 0 && gguf_get_kv_type(g, pat) == GGUF_TYPE_ARRAY) {
        fail("a per-layer sliding window pattern is not read yet");
    }
    r.get_int("attention.sliding_window_pattern", n_pattern, false);
    hp.is_swa.resize(hp.n_layer);
    for (int il = 0; il < hp.n_layer; il++) {
        hp.is_swa[il] = n_pattern == 0 || (il % n_pattern < (n_pattern - 1));
    }

    // RoPE: the same values llama.cpp ends up with for a context created with default parameters
    r.get_float("rope.freq_base", hp.rope_freq_base, false);
    std::string scaling = "linear";
    r.get_str("rope.scaling.type", scaling, false);
    float factor = 0.0f;
    if (!r.get_float("rope.scaling.factor", factor, false)) {
        r.get_float("rope.scale_linear", factor, false);
    }
    hp.rope_freq_scale = factor == 0.0f ? 1.0f : 1.0f / factor;
    if (scaling == "none") {
        hp.rope_freq_scale = 1.0f;
    }
    hp.n_ctx_orig_yarn = hp.n_ctx_train;
    r.get_int("rope.scaling.original_context_length", hp.n_ctx_orig_yarn, false);
    float attn_factor_file = 1.0f;
    r.get_float("rope.scaling.attn_factor", attn_factor_file, false);
    float yarn_log_mul = 0.0f;
    r.get_float("rope.scaling.yarn_log_multiplier", yarn_log_mul, false);
    hp.yarn_ext_factor = scaling == "yarn" ? 1.0f : 0.0f;
    hp.yarn_attn_factor = 1.0f;
    if (hp.yarn_ext_factor != 0.0f) {
        const auto mscale = [](float scale, float m) { return scale <= 1.0f ? 1.0f : (0.1f * m * logf(scale) + 1.0f); };
        const float f = 1.0f / hp.rope_freq_scale;
        hp.yarn_attn_factor = yarn_log_mul != 0.0f ? mscale(f, 1.0f) / mscale(f, yarn_log_mul) : mscale(f, 1.0f);
        hp.yarn_attn_factor *= 1.0f / (1.0f + 0.1f * logf(f));
    }
    hp.yarn_attn_factor *= attn_factor_file;
}

} // namespace

model::~model() {
    for (ggml_backend_buffer_t b : placed_buffers) {
        ggml_backend_buffer_free(b);
    }
    for (ggml_context * c : placed_ctx) {
        ggml_free(c);
    }
    if (buffer) {
        ggml_backend_buffer_free(buffer);
    }
    if (ctx) {
        ggml_free(ctx);
    }
    if (gguf) {
        gguf_free(gguf);
    }
    if (map) {
        unmap_file(map, map_size);
    }
}

void load_model(const std::string & path, model & m) {
    gguf_init_params params = { /*.no_alloc =*/ true, /*.ctx =*/ &m.ctx };
    m.gguf = gguf_init_from_file(path.c_str(), params);
    if (m.gguf == nullptr || m.ctx == nullptr) {
        fail("cannot read " + path + " as GGUF");
    }
    read_hparams(m.gguf, m.hp);

    m.path = path;
    m.map = map_file(path, m.map_size);
    // The tensors stay where the file is mapped. ggml takes a writable pointer; nothing writes through it.
    m.buffer = ggml_backend_cpu_buffer_from_ptr(m.map, m.map_size);
    // Marked as weights, so the scheduler runs operations on them where they are (or offloads them with
    // op_offload) instead of copying them to the device of the neighbouring operations, as llama.cpp does.
    ggml_backend_buffer_set_usage(m.buffer, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    const size_t data_offset = gguf_get_data_offset(m.gguf);
    const int64_t n_tensors = gguf_get_n_tensors(m.gguf);
    for (int64_t i = 0; i < n_tensors; i++) {
        const char * name = gguf_get_tensor_name(m.gguf, i);
        ggml_tensor * t = ggml_get_tensor(m.ctx, name);
        if (t == nullptr) {
            fail(std::string("tensor ") + name + " is in the file's list but not in its context");
        }
        const size_t offset = data_offset + gguf_get_tensor_offset(m.gguf, i);
        if (offset + ggml_nbytes(t) > m.map_size) {
            fail(std::string("tensor ") + name + " runs past the end of the file");
        }
        if (ggml_backend_tensor_alloc(m.buffer, t, (uint8_t *) m.map + offset) != GGML_STATUS_SUCCESS) {
            fail(std::string("cannot place tensor ") + name);
        }
    }

    const hparams & hp = m.hp;
    const auto get = [&](const std::string & name, std::vector<int64_t> shape, bool required = true) -> ggml_tensor * {
        ggml_tensor * t = ggml_get_tensor(m.ctx, name.c_str());
        if (t == nullptr) {
            if (required) {
                fail("the file has no tensor " + name);
            }
            return nullptr;
        }
        for (size_t d = 0; d < GGML_MAX_DIMS; d++) {
            const int64_t want = d < shape.size() ? shape[d] : 1;
            if (t->ne[d] != want) {
                fail("tensor " + name + " has an unexpected shape");
            }
        }
        return t;
    };

    const int64_t n_embd = hp.n_embd, n_q = (int64_t) hp.n_head * hp.n_rot, n_kv = (int64_t) hp.n_head_kv * hp.n_rot;
    m.tok_embd    = get("token_embd.weight", {n_embd, hp.n_vocab});
    m.output_norm = get("output_norm.weight", {n_embd});
    m.output      = get("output.weight", {n_embd, hp.n_vocab});
    m.layers.resize(hp.n_layer);
    for (int il = 0; il < hp.n_layer; il++) {
        const std::string b = "blk." + std::to_string(il) + ".";
        layer & l = m.layers[il];
        l.attn_norm      = get(b + "attn_norm.weight", {n_embd});
        l.attn_post_norm = get(b + "post_attention_norm.weight", {n_embd});
        l.wq   = get(b + "attn_q.weight", {n_embd, n_q});
        l.wk   = get(b + "attn_k.weight", {n_embd, n_kv});
        l.wv   = get(b + "attn_v.weight", {n_embd, n_kv});
        l.wq_b = get(b + "attn_q.bias", {n_q}, false);
        l.wk_b = get(b + "attn_k.bias", {n_kv}, false);
        l.wv_b = get(b + "attn_v.bias", {n_kv}, false);
        l.wo   = get(b + "attn_output.weight", {n_q, n_embd});
        l.wo_b = get(b + "attn_output.bias", {n_embd});
        l.attn_sinks = get(b + "attn_sinks.weight", {hp.n_head});

        ggml_tensor * gate = ggml_get_tensor(m.ctx, (b + "ffn_gate_exps.weight").c_str());
        if (gate == nullptr) {
            fail("the file has no tensor " + b + "ffn_gate_exps.weight");
        }
        const int64_t n_ff = gate->ne[1];
        l.ffn_gate_inp    = get(b + "ffn_gate_inp.weight", {n_embd, hp.n_expert});
        l.ffn_gate_inp_b  = get(b + "ffn_gate_inp.bias", {hp.n_expert});
        l.ffn_gate_exps   = get(b + "ffn_gate_exps.weight", {n_embd, n_ff, hp.n_expert});
        l.ffn_gate_exps_b = get(b + "ffn_gate_exps.bias", {n_ff, hp.n_expert});
        l.ffn_up_exps     = get(b + "ffn_up_exps.weight", {n_embd, n_ff, hp.n_expert});
        l.ffn_up_exps_b   = get(b + "ffn_up_exps.bias", {n_ff, hp.n_expert});
        l.ffn_down_exps   = get(b + "ffn_down_exps.weight", {n_ff, n_embd, hp.n_expert});
        l.ffn_down_exps_b = get(b + "ffn_down_exps.bias", {n_embd, hp.n_expert});
    }
}

void place_model(model & m, const std::vector<ggml_backend_t> & devices, const placement & p) {
    const int n_layer = m.hp.n_layer;
    if (!m.layer_device.empty()) {
        fail("the model is already placed");
    }
    m.layer_device.assign(n_layer + 1, -1);
    for (size_t i = 0; i < p.layer_device.size() && i < m.layer_device.size(); i++) {
        if (p.layer_device[i] >= (int) devices.size()) {
            fail("the placement names a device that was not given");
        }
        m.layer_device[i] = p.layer_device[i] < 0 ? -1 : p.layer_device[i];
    }

    for (int d = 0; d < (int) devices.size(); d++) {
        // every weight that moves to device d, as the address of the pointer the graph builder reads
        std::vector<ggml_tensor **> moved;
        for (int il = 0; il < n_layer; il++) {
            if (m.layer_device[il] != d) {
                continue;
            }
            layer & l = m.layers[il];
            for (ggml_tensor ** t : {&l.attn_norm, &l.attn_post_norm, &l.wq, &l.wq_b, &l.wk, &l.wk_b, &l.wv, &l.wv_b,
                                     &l.wo, &l.wo_b, &l.attn_sinks, &l.ffn_gate_inp, &l.ffn_gate_inp_b}) {
                moved.push_back(t);
            }
            const bool on_host = il < (int) p.experts_on_host.size() && p.experts_on_host[il];
            if (!on_host) {
                for (ggml_tensor ** t : {&l.ffn_gate_exps, &l.ffn_gate_exps_b, &l.ffn_up_exps, &l.ffn_up_exps_b,
                                         &l.ffn_down_exps, &l.ffn_down_exps_b}) {
                    moved.push_back(t);
                }
            }
        }
        if (m.layer_device[n_layer] == d) {
            moved.push_back(&m.output_norm);
            moved.push_back(&m.output);
        }
        if (moved.empty()) {
            continue;
        }

        ggml_init_params ip = { ggml_tensor_overhead() * moved.size(), nullptr, /*.no_alloc =*/ true };
        ggml_context * ctx = ggml_init(ip);
        std::vector<ggml_tensor *> copies;
        for (ggml_tensor ** t : moved) {
            ggml_tensor * c = ggml_dup_tensor(ctx, *t);
            ggml_set_name(c, ggml_get_name(*t));
            copies.push_back(c);
        }
        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, devices[d]);
        if (buf == nullptr) {
            ggml_free(ctx);
            fail("device " + std::to_string(d) + " has no room for its share of the weights");
        }
        ggml_backend_buffer_set_usage(buf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        m.placed_ctx.push_back(ctx);
        m.placed_buffers.push_back(buf);
        for (size_t i = 0; i < moved.size(); i++) {
            ggml_backend_tensor_set(copies[i], (*moved[i])->data, 0, ggml_nbytes(copies[i]));
            *moved[i] = copies[i];
        }
    }
}

#ifdef _WIN32
// The processors of each NUMA node (a PC with two CPU sockets has two), when the weights are to be
// spread over the nodes: an experiment, GPUE_NUMA=1. Empty: one node, or not asked for.
static std::vector<GROUP_AFFINITY> numa_nodes() {
    std::vector<GROUP_AFFINITY> nodes;
    ULONG highest = 0;
    if (getenv("GPUE_NUMA") == nullptr || !GetNumaHighestNodeNumber(&highest)) {
        return nodes;
    }
    for (ULONG n = 0; n <= highest; n++) {
        GROUP_AFFINITY of_node = {};
        if (GetNumaNodeProcessorMaskEx((USHORT) n, &of_node) && of_node.Mask != 0) {
            nodes.push_back(of_node);
        }
    }
    if (nodes.size() < 2) {
        nodes.clear();
    }
    return nodes;
}

// Copies n bytes into memory nothing has written to yet, so that its pages come from the nodes in
// turn: Windows takes a page from the node of the thread that first writes to it, so one thread per
// node writes every other 64 KB stripe (counted by address). Weights read by a single thread land on
// one node until it is full; every thread that computes with them then reads through that node's
// memory channels alone.
static void spread_copy(char * dst, const char * src, size_t n, const std::vector<GROUP_AFFINITY> & nodes) {
    if (nodes.size() < 2) {
        memcpy(dst, src, n);
        return;
    }
    const uintptr_t stripe = 64 * 1024;
    std::vector<std::thread> writers;
    for (size_t k = 0; k < nodes.size(); k++) {
        writers.emplace_back([dst, src, n, k, stripe, &nodes] {
            SetThreadGroupAffinity(GetCurrentThread(), &nodes[k], nullptr);
            const uintptr_t begin = (uintptr_t) dst, end = begin + n;
            uintptr_t a = begin;
            while (a < end) {
                const uintptr_t next = std::min<uintptr_t>(end, (a / stripe + 1) * stripe);
                if ((a / stripe) % nodes.size() == k) {
                    memcpy((char *) a, src + (a - begin), (size_t) (next - a));
                }
                a = next;
            }
        });
    }
    for (std::thread & w : writers) {
        w.join();
    }
}
#endif

void load_into_ram(model & m) {
    if (m.map == nullptr) {
        return;
    }
    std::vector<ggml_tensor **> kept;
    for (ggml_tensor ** t : {&m.tok_embd, &m.output_norm, &m.output}) {
        kept.push_back(t);
    }
    for (layer & l : m.layers) {
        for (ggml_tensor ** t : {&l.attn_norm, &l.attn_post_norm, &l.wq, &l.wq_b, &l.wk, &l.wk_b, &l.wv, &l.wv_b,
                                 &l.wo, &l.wo_b, &l.attn_sinks, &l.ffn_gate_inp, &l.ffn_gate_inp_b,
                                 &l.ffn_gate_exps, &l.ffn_gate_exps_b, &l.ffn_up_exps, &l.ffn_up_exps_b,
                                 &l.ffn_down_exps, &l.ffn_down_exps_b}) {
            kept.push_back(t);
        }
    }
    std::vector<ggml_tensor **> mapped;
    for (ggml_tensor ** t : kept) {
        if (*t != nullptr && (*t)->buffer == m.buffer) {
            mapped.push_back(t);
        }
    }

    // Where each of them is in the file. They are read with ordinary file reads after the mapping is let
    // go: copying out of the mapping would need the file's pages and the copies in RAM at the same time,
    // and on the dev rig (64 GB, 45 GiB to read) Windows then spent minutes trading one for the other.
    std::vector<size_t> offsets;
    for (ggml_tensor ** t : mapped) {
        offsets.push_back((size_t) ((const char *) (*t)->data - (const char *) m.map));
    }

    // GPUE_RAM_MAP=1 (an experiment): the weights stay pages of the file instead of becoming memory of
    // the process. Windows counts such pages against no commit limit (RAM + page file), which 49.6 GiB of
    // copies ran into on the development PC while 42 GiB of RAM were free. Only the span of the file that
    // holds what stays on the host is mapped: with the whole file mapped, the pages of the weights already
    // on the cards competed for RAM (README: 272 s for 4096 tokens). Each tensor is then read once, so the
    // first prompt does not wait for the disk.
    const auto stay_mapped = [&] {
        uint64_t first = UINT64_MAX, end = 0, total = 0;
        for (size_t i = 0; i < mapped.size(); i++) {
            first = std::min<uint64_t>(first, offsets[i]);
            end = std::max<uint64_t>(end, offsets[i] + ggml_nbytes(*mapped[i]));
            total += ggml_nbytes(*mapped[i]);
        }
        void * view = nullptr;
        size_t view_size = 0;
        char * base = map_range(m.path, first, end, view, view_size);
        ggml_backend_buffer_t wrapped = ggml_backend_cpu_buffer_from_ptr(view, view_size);
        ggml_backend_buffer_set_usage(wrapped, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        for (size_t i = 0; i < mapped.size(); i++) {
            (*mapped[i])->data = base + (offsets[i] - first);
            (*mapped[i])->buffer = wrapped;
        }
        ggml_backend_buffer_free(m.buffer);
        unmap_file(m.map, m.map_size);
        m.buffer = wrapped;
        m.map = view;
        m.map_size = view_size;
        // read them in: a few threads, each touching every page of its share of the tensors in file order
        std::vector<size_t> order(mapped.size());
        for (size_t i = 0; i < order.size(); i++) order[i] = i;
        std::sort(order.begin(), order.end(), [&](size_t a, size_t b) { return offsets[a] < offsets[b]; });
        const int n_readers = getenv("GPUE_RAM_MAP_READERS") ? std::max(1, atoi(getenv("GPUE_RAM_MAP_READERS"))) : 4;
        std::atomic<size_t> next{0};
        std::atomic<uint64_t> sum{0};
        std::vector<std::thread> readers;
        for (int r = 0; r < n_readers; r++) {
            readers.emplace_back([&] {
                uint64_t mine = 0;
                for (size_t k = next.fetch_add(1); k < order.size(); k = next.fetch_add(1)) {
                    const ggml_tensor * t = *mapped[order[k]];
                    const volatile unsigned char * p = (const volatile unsigned char *) t->data;
                    const size_t n = ggml_nbytes(t);
#ifdef _WIN32
                    WIN32_MEMORY_RANGE_ENTRY range = { (void *) t->data, n };
                    PrefetchVirtualMemory(GetCurrentProcess(), 1, &range, 0);
#else
                    const uintptr_t page = (uintptr_t) sysconf(_SC_PAGESIZE);
                    const uintptr_t from = (uintptr_t) t->data & ~(page - 1);
                    madvise((void *) from, (uintptr_t) t->data + n - from, MADV_WILLNEED);
#endif
                    for (size_t at = 0; at < n; at += 4096) {
                        mine += p[at];
                    }
                    if (n > 0) {
                        mine += p[n - 1];
                    }
                }
                sum += mine;
            });
        }
        for (std::thread & r : readers) {
            r.join();
        }
        printf("gpue: %.2f GiB of weights stay mapped from the file (GPUE_RAM_MAP; a view of %.2f GiB)\n",
               total / 1073741824.0, view_size / 1073741824.0);
    };
    if (getenv("GPUE_RAM_MAP") != nullptr && !mapped.empty()) {
        stay_mapped();
        return;
    }

    ggml_backend_buffer_t ram = nullptr;
    std::vector<ggml_tensor *> copies;
    if (!mapped.empty()) {
        ggml_init_params ip = { ggml_tensor_overhead() * mapped.size(), nullptr, /*.no_alloc =*/ true };
        ggml_context * ctx = ggml_init(ip);
        for (ggml_tensor ** t : mapped) {
            ggml_tensor * c = ggml_dup_tensor(ctx, *t);
            ggml_set_name(c, ggml_get_name(*t));
            copies.push_back(c);
        }
        ram = ggml_backend_alloc_ctx_tensors_from_buft(ctx, ggml_backend_cpu_buffer_type());
        if (ram == nullptr || getenv("GPUE_RAM_FAIL") != nullptr) {  // (GPUE_RAM_FAIL: to test this path)
            // On Windows this is mostly the commit limit, with RAM still free (the development PC: 49.6 GiB
            // refused while 42 GiB were free, because other programs had 24 GiB committed). The mapped
            // form needs none, so the engine starts all the same.
            if (ram != nullptr) {
                ggml_backend_buffer_free(ram);
            }
            ggml_free(ctx);
            fprintf(stderr, "gpue: no memory for a copy of the weights (on Windows: RAM + page file, less what other "
                            "programs hold); they stay mapped from the file instead\n");
            stay_mapped();
            return;
        }
        ggml_backend_buffer_set_usage(ram, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        m.placed_ctx.push_back(ctx);
        for (size_t i = 0; i < mapped.size(); i++) {
            *mapped[i] = copies[i];
        }
    }
    // the old host buffer only wrapped the mapping; the new one takes its place (model::~model frees it)
    ggml_backend_buffer_free(m.buffer);
    m.buffer = ram;
    unmap_file(m.map, m.map_size);
    m.map = nullptr;
    m.map_size = 0;

    if (copies.empty()) {
        return;
    }
    if (split_on()) {
        // Before anything is read into them: each processor takes the pages of its rows of the experts.
        // Only now that the file is no longer mapped: the pages of the file that went to the cards were
        // still in memory before, there was no room for the experts beside them (development PC, a card
        // of another PC holding 11 layers: 56 GiB in use for half a minute, nothing free), and Windows
        // then takes the pages from whichever processor has any left (experiment 62).
        for (ggml_tensor * c : copies) {
            if (ggml_n_dims(c) == 3 && strstr(ggml_get_name(c), "_exps.weight") != nullptr) {
                split_touch(c);
            }
        }
    }
#ifdef _WIN32
    // Past the file cache: an ordinary read leaves a second copy of every page in the cache, and once RAM
    // ran low on the development PC (64 GB, 48 GiB to read) Windows spent minutes trading the cached
    // pages for ours. GPUE_BUFFERED_READ=1 reads the ordinary way, to compare.
    if (getenv("GPUE_BUFFERED_READ") == nullptr) {
        HANDLE h = CreateFileA(m.path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING,
                               FILE_FLAG_NO_BUFFERING, nullptr);
        const size_t cap = (size_t) 32 << 20;
        char * bounce = h != INVALID_HANDLE_VALUE
            ? (char *) VirtualAlloc(nullptr, cap, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE) : nullptr;
        if (bounce != nullptr) {
            // such reads start and end on sector boundaries, in memory aligned the same way
            const uint64_t align = 4096;
            bool ok = true;
            const std::vector<GROUP_AFFINITY> nodes = numa_nodes();
            if (!nodes.empty()) {
                printf("gpue: the weights are spread over %d NUMA nodes\n", (int) nodes.size());
            }
            for (size_t i = 0; ok && i < copies.size(); i++) {
                const uint64_t first = offsets[i], end = first + ggml_nbytes(copies[i]);
                char * out = (char *) copies[i]->data;
                uint64_t pos = first & ~(align - 1);
                while (ok && pos < end) {
                    const uint64_t want = std::min<uint64_t>(cap, (end - pos + align - 1) & ~(align - 1));
                    OVERLAPPED at = {};
                    at.Offset = (DWORD) (pos & 0xffffffffu);
                    at.OffsetHigh = (DWORD) (pos >> 32);
                    DWORD got = 0;
                    if (!ReadFile(h, bounce, (DWORD) want, &got, &at) || got == 0) {
                        ok = false;
                        break;
                    }
                    const uint64_t from = std::max(pos, first), to = std::min<uint64_t>(pos + got, end);
                    if (to <= from) {
                        ok = false;
                        break;
                    }
                    spread_copy(out + (from - first), bounce + (from - pos), (size_t) (to - from), nodes);
                    pos += got;
                    if (got % align != 0 && pos < end) {
                        ok = false;  // the file ended early
                    }
                }
            }
            VirtualFree(bounce, 0, MEM_RELEASE);
            CloseHandle(h);
            if (!ok) {
                fail("cannot read " + m.path);
            }
            return;
        }
        if (h != INVALID_HANDLE_VALUE) {
            CloseHandle(h);
        }
        // (no such handle or memory: the ordinary way below)
    }
#endif
    FILE * f = fopen(m.path.c_str(), "rb");
    if (f == nullptr) {
        fail("cannot open " + m.path);
    }
    setvbuf(f, nullptr, _IONBF, 0);  // large reads straight into the tensors
    for (size_t i = 0; i < copies.size(); i++) {
#ifdef _WIN32
        const bool sought = _fseeki64(f, (long long) offsets[i], SEEK_SET) == 0;
#else
        const bool sought = fseeko(f, (off_t) offsets[i], SEEK_SET) == 0;
#endif
        const size_t size = ggml_nbytes(copies[i]);
        size_t done = 0;
        while (sought && done < size) {
            const size_t want = std::min<size_t>(size - done, (size_t) 64 << 20);
            const size_t got = fread((char *) copies[i]->data + done, 1, want, f);
            if (got == 0) {
                break;
            }
            done += got;
        }
        if (done != size) {
            fclose(f);
            fail("cannot read " + m.path);
        }
    }
    fclose(f);
}

} // namespace gpue
