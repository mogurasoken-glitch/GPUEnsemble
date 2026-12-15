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
    if (r.arch != "gpt-oss" && r.arch != "qwen3moe" && r.arch != "qwen3" && r.arch != "qwen35" && r.arch != "qwen35moe" &&
            r.arch != "qwen4exp") {
        fail("this engine reads the gpt-oss, qwen3moe, qwen3, qwen35, qwen35moe and qwen4exp architectures so far, not " + r.arch);
    }
    const bool q4 = r.arch == "qwen4exp";
    const bool oai = r.arch == "gpt-oss", q35 = r.arch == "qwen35" || r.arch == "qwen35moe" || q4;
    hp.arch       = r.arch;
    hp.qk_norm    = !oai;  // (Qwen3.5: in its layers with the usual attention)
    hp.gate_all   = !oai;
    hp.swiglu_oai = oai;
    r.get_int("block_count", hp.n_layer);
    int32_t n_nextn = 0;  // blocks after the model's own that predict further tokens (llama.cpp's MTP)
    r.get_int("nextn_predict_layers", n_nextn, false);
    n_nextn = std::min(std::max(n_nextn, 0), hp.n_layer);
    hp.n_layer -= n_nextn;
    hp.n_draft = r.arch == "qwen4exp" && n_nextn == 1 ? 1 : 0;  // (other architectures' are not read)
    r.get_int("embedding_length", hp.n_embd);
    r.get_int("context_length", hp.n_ctx_train);
    r.get_int("attention.head_count", hp.n_head);
    hp.n_head_kv = hp.n_head;
    r.get_int("attention.head_count_kv", hp.n_head_kv, false);
    hp.n_rot = hp.n_embd / hp.n_head;
    r.get_int("attention.key_length", hp.n_rot, false);
    hp.n_rope = hp.n_rot;
    r.get_int("rope.dimension_count", hp.n_rope, false);
    if (!q35) {
        hp.n_rot = hp.n_rope;  // (as before: these files give the head's size here)
    }
    if (hp.n_rope > hp.n_rot) {
        fail("the file rotates more dimensions than a head has");
    }
    if (r.arch != "qwen3" && r.arch != "qwen35") {
        r.get_int("expert_count", hp.n_expert);
        r.get_int("expert_used_count", hp.n_expert_used);
    }
    r.get_float("attention.layer_norm_rms_epsilon", hp.norm_rms_eps);
    r.get_int("attention.sliding_window", hp.n_swa, oai);
    r.get_float("expert_weights_scale", hp.expert_weights_scale, false);

    const int64_t tokens = gguf_find_key(g, "tokenizer.ggml.tokens");
    if (tokens < 0) {
        fail("the file has no tokenizer.ggml.tokens");
    }
    hp.n_vocab = (int32_t) gguf_get_arr_n(g, tokens);

    // gpt-oss: every other layer looks back at a window, starting with the first (llama.cpp:
    // load_swa_pattern(ml, 2)). The others: every layer sees the whole context.
    hp.is_swa.assign(hp.n_layer, false);
    if (oai) {
        int32_t n_pattern = 2;
        const int64_t pat = gguf_find_key(g, "gpt-oss.attention.sliding_window_pattern");
        if (pat >= 0 && gguf_get_kv_type(g, pat) == GGUF_TYPE_ARRAY) {
            fail("a per-layer sliding window pattern is not read yet");
        }
        r.get_int("attention.sliding_window_pattern", n_pattern, false);
        for (int il = 0; il < hp.n_layer; il++) {
            hp.is_swa[il] = n_pattern == 0 || (il % n_pattern < (n_pattern - 1));
        }
    }

    hp.is_recr.assign(hp.n_layer, false);
    if (q35) {
        hp.gated_attn = true;
        hp.n_pos = 4;
        r.get_int("ssm.conv_kernel", hp.ssm_d_conv);
        r.get_int("ssm.inner_size", hp.ssm_d_inner);
        r.get_int("ssm.state_size", hp.ssm_d_state);
        r.get_int("ssm.time_step_rank", hp.ssm_dt_rank);
        r.get_int("ssm.group_count", hp.ssm_n_group);
        if (hp.ssm_d_conv < 2 || hp.ssm_d_state <= 0 || hp.ssm_dt_rank <= 0 || hp.ssm_n_group <= 0 ||
                hp.ssm_d_inner != hp.ssm_d_state * hp.ssm_dt_rank || hp.ssm_dt_rank % hp.ssm_n_group != 0) {
            fail("the sizes of the linear attention are not ones this engine reads");
        }
        const int64_t sections = r.find("rope.dimension_sections", true);
        if (gguf_get_kv_type(g, sections) != GGUF_TYPE_ARRAY || gguf_get_arr_n(g, sections) < 3 ||
                (gguf_get_arr_type(g, sections) != GGUF_TYPE_INT32 && gguf_get_arr_type(g, sections) != GGUF_TYPE_UINT32)) {
            fail("rope.dimension_sections is not a list of three or four integers");
        }
        for (size_t i = 0; i < std::min<size_t>(4, gguf_get_arr_n(g, sections)); i++) {
            hp.rope_sections[i] = ((const int32_t *) gguf_get_arr_data(g, sections))[i];
        }
        // which layers are recurrent: listed, or all but every full_attention_interval-th (llama.cpp does the same)
        const int64_t listed = r.find("attention.recurrent_layers", false);
        if (listed >= 0) {
            if (gguf_get_kv_type(g, listed) != GGUF_TYPE_ARRAY || gguf_get_arr_type(g, listed) != GGUF_TYPE_BOOL ||
                    (int64_t) gguf_get_arr_n(g, listed) < hp.n_layer) {
                fail("attention.recurrent_layers is not a list of one true or false for each layer");
            }
            for (int il = 0; il < hp.n_layer; il++) {
                hp.is_recr[il] = ((const int8_t *) gguf_get_arr_data(g, listed))[il] != 0;
            }
        } else {
            int32_t interval = 4;
            r.get_int("full_attention_interval", interval, false);
            for (int il = 0; il < hp.n_layer; il++) {
                hp.is_recr[il] = interval <= 0 || (il + 1) % interval != 0;
            }
        }
        if (std::find(hp.is_recr.begin(), hp.is_recr.end(), false) == hp.is_recr.end()) {
            fail("a model whose layers are all recurrent is not read yet");
        }
    }

    if (q4) {
        hp.gdn_sigmoid = true;
        r.get_int("hyper_connection.count", hp.n_hc);
        r.get_int("hyper_connection.low_rank", hp.hc_low_rank);
        if (hp.n_hc < 2 || hp.hc_low_rank <= 0) {
            fail("the sizes of the hyper-connections are not ones this engine reads");
        }
        // Parts of the architecture that are not read yet: the embedding of hashed token n-grams (PLE) and
        // the attention over selected blocks of the context (QSA, layers with a compress ratio).
        const auto ints = [&](const std::string & key, size_t at_least) {
            const int64_t id = r.find(key, true);
            std::vector<uint64_t> out;
            if (gguf_get_kv_type(g, id) == GGUF_TYPE_ARRAY) {
                const void * data = gguf_get_arr_data(g, id);
                for (size_t i = 0; i < gguf_get_arr_n(g, id); i++) {
                    switch (gguf_get_arr_type(g, id)) {
                        case GGUF_TYPE_UINT64: out.push_back(((const uint64_t *) data)[i]); break;
                        case GGUF_TYPE_INT64:  out.push_back((uint64_t) ((const int64_t *) data)[i]); break;
                        case GGUF_TYPE_UINT32: out.push_back(((const uint32_t *) data)[i]); break;
                        case GGUF_TYPE_INT32:  out.push_back((uint64_t) ((const int32_t *) data)[i]); break;
                        default: fail(std::string(gguf_get_key(g, id)) + " is not a list of integers");
                    }
                }
            }
            if (out.size() < at_least) {
                fail(std::string(gguf_get_key(g, id)) + " is shorter than the model needs");
            }
            return out;
        };
        const int64_t ple = r.find("ple.layers", false);
        if (ple >= 0 && gguf_get_kv_type(g, ple) == GGUF_TYPE_ARRAY && gguf_get_arr_n(g, ple) > 0) {
            const std::vector<uint64_t> layers = ints("ple.layers", 1);
            if (layers.size() != 1 || layers[0] >= (uint64_t) hp.n_layer || !hp.is_recr[layers[0]]) {
                fail("the n-gram embedding (ple.layers) must be in one layer, one with linear attention");
            }
            hp.ple_layer = (int32_t) layers[0];
            r.get_int("ple.ngram_size", hp.ple_ngram);
            r.get_int("ple.heads_per_ngram", hp.ple_per_ngram);
            r.get_int("ple.conv_kernel", hp.ple_kernel);
            r.get_int("ple.eos_token_id", hp.ple_eos);
            r.get_int("embedding_length_per_layer_input", hp.ple_head_dim);
            hp.ple_heads = (hp.ple_ngram - 1) * hp.ple_per_ngram;
            if (hp.ple_ngram < 2 || hp.ple_ngram > 8 || hp.ple_heads <= 0 || hp.ple_heads > 64 || hp.ple_kernel <= 0 ||
                    hp.ple_head_dim <= 0) {
                fail("the sizes of the n-gram embedding are not ones this engine reads");
            }
            hp.ple_multipliers = ints("ple.layer_multipliers", (size_t) hp.ple_ngram);
            hp.ple_offsets     = ints("ple.head_offsets", (size_t) hp.ple_heads);
            hp.ple_vocab       = ints("ple.head_vocab_sizes", (size_t) hp.ple_heads);
            for (int h = 0; h < hp.ple_heads; h++) {
                if (hp.ple_vocab[h] == 0 || hp.ple_offsets[h] + hp.ple_vocab[h] > INT32_MAX) {
                    fail("a head of the n-gram embedding has a range that is not a row number");
                }
            }
        }
        // The layers with the usual attention look at selected blocks of the context (QSA): the tokens are
        // grouped into blocks of `ratio`, an indexer scores the blocks that end at or before a token, and
        // the token looks at the indexer.top_k / ratio best blocks and at the tokens after its last whole
        // block. While the context has no more blocks than that, this is the usual attention over all
        // tokens before.
        const int64_t ratios = r.find("attention.compress_ratios", false);
        int32_t ratio = 0;
        if (ratios >= 0 && gguf_get_kv_type(g, ratios) == GGUF_TYPE_ARRAY) {
            const std::vector<uint64_t> all = ints("attention.compress_ratios", 0);
            for (uint64_t v : all) {
                if (v != 0 && ratio != 0 && (int32_t) v != ratio) {
                    fail("the layers' compress ratios differ, which is not read");
                }
                ratio = v != 0 ? (int32_t) v : ratio;
            }
            hp.draft_qsa = hp.n_draft > 0 && all.size() > (size_t) hp.n_layer && all[(size_t) hp.n_layer] != 0;
        } else if (ratios >= 0) {
            r.get_int("attention.compress_ratios", ratio, false);
            hp.draft_qsa = hp.n_draft > 0 && ratio != 0;
        }
        if (ratio != 0) {
            int32_t top_k = 0;
            r.get_int("attention.indexer.top_k", top_k);
            if (ratio < 2 || top_k <= 0 || top_k % ratio != 0) {
                fail("the compress ratio and indexer.top_k are not ones this engine reads");
            }
            hp.qsa_ratio = ratio;
            hp.qsa_top_k = top_k;
            r.get_int("attention.indexer.head_count", hp.idx_heads);
            r.get_int("attention.indexer.key_length", hp.idx_dim);
            if (hp.idx_heads <= 0 || hp.idx_dim <= 0 || hp.idx_dim < hp.n_rope) {
                fail("the sizes of the indexer are not ones this engine reads");
            }
        }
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
    for (file_part & p : parts) {
        if (p.buffer) ggml_backend_buffer_free(p.buffer);
        if (p.ctx)    ggml_free(p.ctx);
        if (p.gguf)   gguf_free(p.gguf);
        if (p.map)    unmap_file(p.map, p.map_size);
    }
    if (table_buffer) {
        ggml_backend_buffer_free(table_buffer);
    }
    if (table_map) {
        unmap_file(table_map, table_map_size);
    }
}

namespace {

// Maps one file of a model and points its tensors into the mapping.
void map_tensors(const std::string & path, gguf_context *& gguf, ggml_context *& ctx, ggml_backend_buffer_t & buffer,
                 void *& map, size_t & map_size) {
    gguf_init_params params = { /*.no_alloc =*/ true, /*.ctx =*/ &ctx };
    gguf = gguf_init_from_file(path.c_str(), params);
    if (gguf == nullptr || ctx == nullptr) {
        fail("cannot read " + path + " as GGUF");
    }
    map = map_file(path, map_size);
    // The tensors stay where the file is mapped. ggml takes a writable pointer; nothing writes through it.
    buffer = ggml_backend_cpu_buffer_from_ptr(map, map_size);
    // Marked as weights, so the scheduler runs operations on them where they are (or offloads them with
    // op_offload) instead of copying them to the device of the neighbouring operations, as llama.cpp does.
    ggml_backend_buffer_set_usage(buffer, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    const size_t data_offset = gguf_get_data_offset(gguf);
    const int64_t n_tensors = gguf_get_n_tensors(gguf);
    for (int64_t i = 0; i < n_tensors; i++) {
        const char * name = gguf_get_tensor_name(gguf, i);
        ggml_tensor * t = ggml_get_tensor(ctx, name);
        if (t == nullptr) {
            fail(std::string("tensor ") + name + " is in the file's list but not in its context");
        }
        const size_t offset = data_offset + gguf_get_tensor_offset(gguf, i);
        if (offset + ggml_nbytes(t) > map_size) {
            fail(std::string("tensor ") + name + " runs past the end of " + path);
        }
        if (ggml_backend_tensor_alloc(buffer, t, (uint8_t *) map + offset) != GGML_STATUS_SUCCESS) {
            fail(std::string("cannot place tensor ") + name);
        }
    }
}

// The names of the other files of a model whose first file is `path` and says it is one of `count`
// (llama.cpp's gguf-split: name-00001-of-00003.gguf, name-00002-of-00003.gguf ...).
std::vector<std::string> other_files(const std::string & path, int count) {
    char want[32];
    snprintf(want, sizeof(want), "-00001-of-%05d.gguf", count);
    const size_t n = strlen(want);
    if (path.size() < n || path.compare(path.size() - n, n, want) != 0) {
        fail(path + " is the first of " + std::to_string(count) + " files, but its name does not end in " + want +
             ", so the others cannot be found");
    }
    std::vector<std::string> others;
    for (int i = 2; i <= count; i++) {
        char tail[32];
        snprintf(tail, sizeof(tail), "-%05d-of-%05d.gguf", i, count);
        others.push_back(path.substr(0, path.size() - n) + tail);
    }
    return others;
}

} // namespace

void load_model(const std::string & path, model & m) {
    m.path = path;
    map_tensors(path, m.gguf, m.ctx, m.buffer, m.map, m.map_size);
    read_hparams(m.gguf, m.hp);

    // a model in several files: the first has the metadata, each has some of the tensors
    const int64_t split_count = gguf_find_key(m.gguf, "split.count");
    int32_t n_files = 1;
    if (split_count >= 0) {
        switch (gguf_get_kv_type(m.gguf, split_count)) {
            case GGUF_TYPE_UINT16: n_files = gguf_get_val_u16(m.gguf, split_count); break;
            case GGUF_TYPE_UINT32: n_files = (int32_t) gguf_get_val_u32(m.gguf, split_count); break;
            case GGUF_TYPE_INT32:  n_files = gguf_get_val_i32(m.gguf, split_count); break;
            default: fail("split.count is not an integer");
        }
    }
    if (n_files > 1) {
        const int64_t split_no = gguf_find_key(m.gguf, "split.no");
        if (split_no >= 0 && gguf_get_kv_type(m.gguf, split_no) == GGUF_TYPE_UINT16 && gguf_get_val_u16(m.gguf, split_no) != 0) {
            fail(path + " is not the first file of its model");
        }
        const std::vector<std::string> others = other_files(path, n_files);
        m.parts.resize(others.size());
        for (size_t i = 0; i < others.size(); i++) {
            m.parts[i].path = others[i];
            map_tensors(others[i], m.parts[i].gguf, m.parts[i].ctx, m.parts[i].buffer, m.parts[i].map, m.parts[i].map_size);
        }
    }
    // a tensor by its name, whichever file has it
    const auto find = [&](const std::string & name) -> ggml_tensor * {
        ggml_tensor * t = ggml_get_tensor(m.ctx, name.c_str());
        for (size_t i = 0; t == nullptr && i < m.parts.size(); i++) {
            t = ggml_get_tensor(m.parts[i].ctx, name.c_str());
        }
        return t;
    };

    const hparams & hp = m.hp;
    const auto get = [&](const std::string & name, std::vector<int64_t> shape, bool required = true) -> ggml_tensor * {
        ggml_tensor * t = find(name);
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

    // a norm over the streams: [n_embd, streams], which converted files keep as one row
    const auto get_norm = [&](const std::string & name, int64_t rows, int64_t streams) -> ggml_tensor * {
        ggml_tensor * t = find(name);
        if (t != nullptr && streams > 1 && t->ne[0] == rows * streams && t->ne[1] == 1 && t->ne[2] == 1 && t->ne[3] == 1) {
            t->ne[0] = rows;
            t->ne[1] = streams;
            t->nb[1] = t->nb[0] * rows;
            t->nb[2] = t->nb[3] = t->nb[1] * streams;
        }
        return get(name, {rows, streams});
    };

    const int64_t n_embd = hp.n_embd, n_q = (int64_t) hp.n_head * hp.n_rot, n_kv = (int64_t) hp.n_head_kv * hp.n_rot;
    m.tok_embd    = get("token_embd.weight", {n_embd, hp.n_vocab});
    const bool q4 = hp.arch == "qwen4exp";
    const int64_t hc = hp.n_hc, hc_dim = hp.n_act(), hc_lr = hp.hc_low_rank;
    // a mixer's down and inject matrices: as one tensor (down, then inject) or as two
    const auto down_inject = [&](const std::string & name, ggml_tensor *& both, ggml_tensor *& down, ggml_tensor *& inject) {
        both = get(name + "_down_inject.weight", {hc_dim, hc_lr + hc}, false);
        if (both == nullptr) {
            down   = get(name + "_down.weight", {hc_dim, hc_lr});
            inject = get(name + "_inject.weight", {hc_dim, hc});
        }
    };
    if (q4) {
        m.hc_head_norm = get_norm("output_hc_norm.weight", n_embd, hc);
        m.hc_head_down = get("output_hc_down.weight", {hc_dim, hc_lr});
        m.hc_head_up   = get("output_hc_up.weight", {hc_lr, hc_dim});
    } else {
        m.output_norm = get("output_norm.weight", {n_embd});
    }
    m.output      = get("output.weight", {n_embd, hp.n_vocab}, false);
    if (m.output == nullptr) {
        m.output = m.tok_embd;  // a file without it uses the token embeddings (llama.cpp does the same)
    }
    const bool oai = hp.arch == "gpt-oss", q35 = hp.arch == "qwen35" || hp.arch == "qwen35moe" || q4;
    // (a file may say it has a draft block and come without its tensors: then there is none)
    if (hp.n_draft > 0 && find("blk." + std::to_string(hp.n_layer) + ".nextn.eh_proj.weight") == nullptr) {
        m.hp.n_draft = 0;
        m.hp.draft_qsa = false;
    }
    m.layers.resize(hp.n_layer + hp.n_draft);
    for (int il = 0; il < hp.n_layer + hp.n_draft; il++) {
        const std::string b = "blk." + std::to_string(il) + ".";
        layer & l = m.layers[il];
        const bool draft = il == hp.n_layer;
        if (draft) {
            m.nextn_eh_proj   = get(b + "nextn.eh_proj.weight", {2 * n_embd, n_embd});
            m.nextn_enorm     = get(b + "nextn.enorm.weight", {n_embd});
            m.nextn_hnorm     = get_norm(b + "nextn.hnorm.weight", n_embd, hc);
            m.nextn_head_norm = get_norm(b + "nextn.hc_head_norm.weight", n_embd, hc);
            m.nextn_head_down = get(b + "nextn.hc_head_down.weight", {hc_dim, hc_lr});
            m.nextn_head_up   = get(b + "nextn.hc_head_up.weight", {hc_lr, hc_dim});
        }
        if (q4) {
            l.hc_attn_norm = get_norm(b + "hc_attn_norm.weight", n_embd, hc);
            l.hc_attn_up   = get(b + "hc_attn_up.weight", {hc_lr, hc_dim});
            down_inject(b + "hc_attn", l.hc_attn_down_inject, l.hc_attn_down, l.hc_attn_inject);
            l.hc_ffn_norm  = get_norm(b + "hc_ffn_norm.weight", n_embd, hc);
            l.hc_ffn_up    = get(b + "hc_ffn_up.weight", {hc_lr, hc_dim});
            down_inject(b + "hc_ffn", l.hc_ffn_down_inject, l.hc_ffn_down, l.hc_ffn_inject);
        } else {
            l.attn_norm      = get(b + "attn_norm.weight", {n_embd});
            l.attn_post_norm = get(b + (oai || q35 ? "post_attention_norm.weight" : "ffn_norm.weight"), {n_embd});
        }
        if (hp.recr(il)) {
            // linear attention: no queries, keys and values of the usual kind
            const int64_t key = (int64_t) hp.ssm_d_state * hp.ssm_n_group, value = hp.ssm_d_inner, heads = hp.ssm_dt_rank;
            l.wqkv_z = get(b + "attn_qkv_gate.weight", {n_embd, 2 * key + 2 * value}, false);
            if (l.wqkv_z == nullptr) {
                l.wqkv      = get(b + "attn_qkv.weight", {n_embd, 2 * key + value});
                l.wqkv_gate = get(b + "attn_gate.weight", {n_embd, value});
            }
            l.ssm_beta_alpha = get(b + "ssm_beta_alpha.weight", {n_embd, 2 * heads}, false);
            if (l.ssm_beta_alpha == nullptr) {
                l.ssm_beta  = get(b + "ssm_beta.weight", {n_embd, heads});
                l.ssm_alpha = get(b + "ssm_alpha.weight", {n_embd, heads});
            }
            l.ssm_conv1d = get(b + "ssm_conv1d.weight", {hp.ssm_d_conv, 2 * key + value});
            l.ssm_dt     = get(b + "ssm_dt.bias", {heads});
            l.ssm_a      = get(b + "ssm_a", {heads});
            l.ssm_norm   = get(b + "ssm_norm.weight", {hp.ssm_d_state});
            l.ssm_out    = get(b + "ssm_out.weight", {value, n_embd});
        } else {
        if (hp.qk_norm) {
            l.attn_q_norm = get(b + "attn_q_norm.weight", {hp.n_rot});
            l.attn_k_norm = get(b + "attn_k_norm.weight", {hp.n_rot});
        }
        if (q35 && find(b + "attn_q.weight") == nullptr &&
                find(b + "attn_qkv.weight") != nullptr) {
            fail("this file keeps the query, key and value matrices of a layer as one (--fuse-qkv), which is not read yet");
        }
        if (hp.qsa_ratio > 0 && (!draft || hp.draft_qsa)) {
            l.idx_q      = get(b + "indexer.q_proj.weight", {n_embd, (int64_t) hp.idx_heads * hp.idx_dim});
            l.idx_k      = get(b + "indexer.k_proj.weight", {n_embd, hp.idx_dim});
            l.idx_q_norm = get(b + "indexer.q_norm.weight", {hp.idx_dim});
            l.idx_k_norm = get(b + "indexer.k_norm.weight", {hp.idx_dim});
        }
        l.wq   = get(b + "attn_q.weight", {n_embd, hp.gated_attn ? 2 * n_q : n_q});
        l.wk   = get(b + "attn_k.weight", {n_embd, n_kv});
        l.wv   = get(b + "attn_v.weight", {n_embd, n_kv});
        l.wq_b = get(b + "attn_q.bias", {n_q}, false);
        l.wk_b = get(b + "attn_k.bias", {n_kv}, false);
        l.wv_b = get(b + "attn_v.bias", {n_kv}, false);
        l.wo   = get(b + "attn_output.weight", {n_q, n_embd});
        l.wo_b = get(b + "attn_output.bias", {n_embd}, oai);
        if (oai) {
            l.attn_sinks = get(b + "attn_sinks.weight", {hp.n_head});
        }
        }

        if (il == hp.ple_layer) {
            const int64_t n_in = (int64_t) hp.ple_head_dim * hp.ple_heads;
            l.ple_table = find("per_layer_token_embd.weight");
            int64_t rows = 0;
            for (int h = 0; h < hp.ple_heads; h++) {
                rows = std::max<int64_t>(rows, (int64_t) (hp.ple_offsets[h] + hp.ple_vocab[h]));
            }
            if (l.ple_table == nullptr || l.ple_table->ne[0] != hp.ple_head_dim || l.ple_table->ne[1] < rows) {
                fail("the file has no per_layer_token_embd.weight of the size its n-gram embedding needs");
            }
            l.ple_key        = get(b + "ple_key.weight", {n_in, hc_dim});
            l.ple_value      = get(b + "ple_value.weight", {n_in, n_embd});
            l.ple_norm_key   = get_norm(b + "ple_norm_key.weight", n_embd, hc);
            l.ple_norm_query = get_norm(b + "ple_norm_query.weight", n_embd, hc);
            l.ple_norm_conv  = get_norm(b + "ple_norm_conv.weight", n_embd, hc);
            l.ple_conv1d     = get(b + "ple_conv1d.weight", {hp.ple_kernel, hc_dim});
        }

        // the feed-forward part: experts, or one block (kept in the experts' fields, see layer)
        const std::string exps = hp.n_expert > 0 ? "_exps" : "";
        ggml_tensor * gate = find(b + "ffn_gate" + exps + ".weight");
        if (gate == nullptr && find(b + "ffn_gate_up_exps.weight") != nullptr) {
            fail("this file keeps the experts' gate and up matrices as one (ffn_gate_up_exps), which is not read yet");
        }
        if (gate == nullptr) {
            fail("the file has no tensor " + b + "ffn_gate" + exps + ".weight");
        }
        const int64_t n_ff = gate->ne[1];
        const auto shape = [&](int64_t a, int64_t c) {
            return hp.n_expert > 0 ? std::vector<int64_t>{a, c, hp.n_expert} : std::vector<int64_t>{a, c};
        };
        if (hp.n_expert > 0) {
            l.ffn_gate_inp   = get(b + "ffn_gate_inp.weight", {n_embd, hp.n_expert});
            l.ffn_gate_inp_b = get(b + "ffn_gate_inp.bias", {hp.n_expert}, oai);
        }
        l.ffn_gate_exps = get(b + "ffn_gate" + exps + ".weight", shape(n_embd, n_ff));
        l.ffn_up_exps   = get(b + "ffn_up" + exps + ".weight", shape(n_embd, n_ff));
        l.ffn_down_exps = get(b + "ffn_down" + exps + ".weight", shape(n_ff, n_embd));
        if ((hp.arch == "qwen35moe" || q4) && (l.ffn_up_shexp = find(b + "ffn_up_shexp.weight")) != nullptr) {
            const int64_t n_sh = l.ffn_up_shexp->ne[1];
            l.ffn_up_shexp       = get(b + "ffn_up_shexp.weight", {n_embd, n_sh});
            l.ffn_gate_shexp     = get(b + "ffn_gate_shexp.weight", {n_embd, n_sh});
            l.ffn_down_shexp     = get(b + "ffn_down_shexp.weight", {n_sh, n_embd});
            l.ffn_gate_inp_shexp = get(b + "ffn_gate_inp_shexp.weight", {n_embd});
        }
        if (oai) {
            l.ffn_gate_exps_b = get(b + "ffn_gate_exps.bias", {n_ff, hp.n_expert});
            l.ffn_up_exps_b   = get(b + "ffn_up_exps.bias", {n_ff, hp.n_expert});
            l.ffn_down_exps_b = get(b + "ffn_down_exps.bias", {n_embd, hp.n_expert});
        }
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
            for (ggml_tensor ** t : small_tensors(l)) {
                if (*t != nullptr) moved.push_back(t);
            }
            const bool on_host = il < (int) p.experts_on_host.size() && p.experts_on_host[il];
            if (!on_host) {
                for (ggml_tensor ** t : {&l.ffn_gate_exps, &l.ffn_gate_exps_b, &l.ffn_up_exps, &l.ffn_up_exps_b,
                                         &l.ffn_down_exps, &l.ffn_down_exps_b}) {
                    if (*t != nullptr) moved.push_back(t);
                }
            }
        }
        if (m.layer_device[n_layer] == d) {
            for (ggml_tensor ** t : {&m.output_norm, &m.hc_head_norm, &m.hc_head_down, &m.hc_head_up, &m.output}) {
                if (*t != nullptr) moved.push_back(t);
            }
        }
        if (m.layer_device[n_layer] == d && p.draft && m.has_draft()) {
            layer & l = m.layers[(size_t) n_layer];
            for (ggml_tensor ** t : small_tensors(l)) {
                if (*t != nullptr) moved.push_back(t);
            }
            if (!p.draft_experts_on_host) {
                for (ggml_tensor ** t : {&l.ffn_gate_exps, &l.ffn_up_exps, &l.ffn_down_exps}) {
                    if (*t != nullptr) moved.push_back(t);
                }
            }
            for (ggml_tensor ** t : {&m.nextn_eh_proj, &m.nextn_enorm, &m.nextn_hnorm, &m.nextn_head_norm, &m.nextn_head_down,
                                     &m.nextn_head_up}) {
                if (*t != nullptr) moved.push_back(t);
            }
        }
        if (moved.empty()) {
            continue;
        }
        // the layers of this device that keep their experts in RAM and some of them here as well
        std::vector<int> with_hot;
        for (int il = 0; il < n_layer; il++) {
            const layer & l = m.layers[il];
            if (m.layer_device[il] == d && il < (int) p.hot.size() && !p.hot[il].empty() && m.hp.n_expert > 0 &&
                il < (int) p.experts_on_host.size() && p.experts_on_host[il] &&
                l.ffn_up_exps_b == nullptr && l.ffn_gate_exps_b == nullptr && l.ffn_down_exps_b == nullptr) {
                with_hot.push_back(il);
            }
        }

        ggml_init_params ip = { ggml_tensor_overhead() * (moved.size() + 3 * with_hot.size()), nullptr, /*.no_alloc =*/ true };
        ggml_context * ctx = ggml_init(ip);
        std::vector<ggml_tensor *> copies;
        for (ggml_tensor ** t : moved) {
            ggml_tensor * c = ggml_dup_tensor(ctx, *t);
            ggml_set_name(c, ggml_get_name(*t));
            copies.push_back(c);
        }
        for (int il : with_hot) {
            layer & l = m.layers[il];
            const int64_t n = (int64_t) p.hot[il].size();
            const auto table = [&](const ggml_tensor * all, const char * what) {
                ggml_tensor * t = ggml_new_tensor_3d(ctx, all->type, all->ne[0], all->ne[1], n);
                ggml_format_name(t, "blk.%d.%s", il, what);
                return t;
            };
            l.hot_gate_exps = table(l.ffn_gate_exps, "hot_gate_exps");
            l.hot_up_exps   = table(l.ffn_up_exps, "hot_up_exps");
            l.hot_down_exps = table(l.ffn_down_exps, "hot_down_exps");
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
        for (int il : with_hot) {
            layer & l = m.layers[il];
            l.hot_slot = std::make_shared<std::vector<int32_t>>((size_t) m.hp.n_expert, -1);
            const std::vector<int32_t> & ids = p.hot[il];
            for (size_t s = 0; s < ids.size(); s++) {
                if (ids[s] < 0 || ids[s] >= m.hp.n_expert || (*l.hot_slot)[(size_t) ids[s]] >= 0) {
                    fail("the placement names an expert twice or one the model does not have");
                }
                (*l.hot_slot)[(size_t) ids[s]] = (int32_t) s;
                // (the experts of a tensor lie one after the other)
                for (const auto & pair : {std::make_pair(l.ffn_gate_exps, l.hot_gate_exps), std::make_pair(l.ffn_up_exps, l.hot_up_exps),
                                          std::make_pair(l.ffn_down_exps, l.hot_down_exps)}) {
                    const size_t one = ggml_nbytes(pair.first) / (size_t) m.hp.n_expert;
                    ggml_backend_tensor_set(pair.second, (const char *) pair.first->data + (size_t) ids[s] * one, s * one, one);
                }
            }
        }
    }
}

std::vector<std::vector<int32_t>> hot_experts(const model & m, const std::vector<bool> & experts_on_host, int n,
                                              const std::string & stats) {
    const int n_layer = m.hp.n_layer, n_expert = m.hp.n_expert;
    std::vector<std::vector<int32_t>> hot((size_t) n_layer);
    n = std::min(n, n_expert);
    if (n <= 0) {
        return hot;
    }
    std::vector<std::vector<int64_t>> counts((size_t) n_layer);
    if (!stats.empty()) {
        FILE * f = fopen(stats.c_str(), "r");
        if (f == nullptr) {
            fail("cannot open " + stats);
        }
        std::string text;
        char buf[65536];
        size_t got;
        while ((got = fread(buf, 1, sizeof(buf), f)) > 0) text.append(buf, got);
        fclose(f);
        size_t at = 0;
        while (at < text.size()) {
            const size_t end = std::min(text.find('\n', at), text.size());
            const std::string line = text.substr(at, end - at);
            at = end + 1;
            int il = -1;
            const size_t colon = line.find(':');
            if (colon == std::string::npos || sscanf(line.c_str(), "blk.%d.", &il) != 1 || il < 0 || il >= n_layer) {
                continue;
            }
            const char * c = line.c_str() + colon + 1;
            char * stop = nullptr;
            for (long long v = strtoll(c, &stop, 10); stop != c; c = stop, v = strtoll(c, &stop, 10)) {
                counts[(size_t) il].push_back(v);
            }
        }
    }
    for (int il = 0; il < n_layer; il++) {
        if (il >= (int) experts_on_host.size() || !experts_on_host[il]) {
            continue;
        }
        std::vector<int32_t> order((size_t) n_expert);
        for (int e = 0; e < n_expert; e++) order[(size_t) e] = e;
        const std::vector<int64_t> & c = counts[(size_t) il];
        if ((int) c.size() == n_expert) {
            std::stable_sort(order.begin(), order.end(), [&](int32_t a, int32_t b) { return c[(size_t) a] > c[(size_t) b]; });
        }
        hot[(size_t) il].assign(order.begin(), order.begin() + n);
    }
    return hot;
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
    // (a model whose output matrix is its token embeddings has one tensor behind both names)
    struct same_again {
        model & m;
        bool    tied;
        ~same_again() { if (tied) m.output = m.tok_embd; }
    } tie{m, m.output == m.tok_embd};
    std::vector<ggml_tensor **> kept;
    for (ggml_tensor ** t : {&m.tok_embd, &m.output_norm, &m.hc_head_norm, &m.hc_head_down, &m.hc_head_up, &m.output,
                             &m.nextn_eh_proj, &m.nextn_enorm, &m.nextn_hnorm, &m.nextn_head_norm, &m.nextn_head_down,
                             &m.nextn_head_up}) {
        if (*t != nullptr && (t != &m.output || !tie.tied)) kept.push_back(t);
    }
    for (layer & l : m.layers) {
        for (ggml_tensor ** t : small_tensors(l)) {
            kept.push_back(t);
        }
        for (ggml_tensor ** t : {&l.ffn_gate_exps, &l.ffn_gate_exps_b, &l.ffn_up_exps, &l.ffn_up_exps_b,
                                 &l.ffn_down_exps, &l.ffn_down_exps_b}) {
            kept.push_back(t);
        }
    }
    // The files the weights are still mapped from: the model's first file, then the others of a split one.
    struct source {
        const std::string *     path;
        ggml_backend_buffer_t * buffer;
        void **                 map;
        size_t *                map_size;
    };
    std::vector<source> files = {{&m.path, &m.buffer, &m.map, &m.map_size}};
    for (file_part & p : m.parts) {
        files.push_back({&p.path, &p.buffer, &p.map, &p.map_size});
    }
    const auto file_of = [&](const ggml_tensor * t) -> int {
        for (size_t f = 0; t != nullptr && t->buffer != nullptr && f < files.size(); f++) {
            if (t->buffer == *files[f].buffer) return (int) f;
        }
        return -1;
    };

    // Where each of them is in its file. They are read with ordinary file reads after the mapping is let
    // go: copying out of the mapping would need the file's pages and the copies in RAM at the same time,
    // and on the dev rig (64 GB, 45 GiB to read) Windows then spent minutes trading one for the other.
    std::vector<ggml_tensor **> mapped;
    std::vector<int>            from;
    std::vector<size_t>         offsets;
    for (ggml_tensor ** t : kept) {
        const int f = file_of(*t);
        if (f >= 0) {
            mapped.push_back(t);
            from.push_back(f);
            offsets.push_back((size_t) ((const char *) (*t)->data - (const char *) *files[f].map));
        }
    }

    // The n-gram table is not copied anywhere (see small_tensors): it gets a view of its own of the part of
    // its file it lies in, so that the rest of that file can be let go.
    for (layer & l : m.layers) {
        const int f = file_of(l.ple_table);
        if (f < 0) {
            continue;
        }
        const uint64_t first = (uint64_t) ((const char *) l.ple_table->data - (const char *) *files[f].map);
        char * base = map_range(*files[f].path, first, first + ggml_nbytes(l.ple_table), m.table_map, m.table_map_size);
        m.table_buffer = ggml_backend_cpu_buffer_from_ptr(m.table_map, m.table_map_size);
        ggml_backend_buffer_set_usage(m.table_buffer, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        l.ple_table->data = base;
        l.ple_table->buffer = m.table_buffer;
        break;
    }

    // GPUE_RAM_MAP=1 (an experiment): the weights stay pages of the file instead of becoming memory of
    // the process. Windows counts such pages against no commit limit (RAM + page file), which 49.6 GiB of
    // copies ran into on the development PC while 42 GiB of RAM were free. Only the span of each file that
    // holds what stays on the host is mapped: with the whole file mapped, the pages of the weights already
    // on the cards competed for RAM (README: 272 s for 4096 tokens). Each tensor is then read once, so the
    // first prompt does not wait for the disk.
    const auto stay_mapped = [&] {
        uint64_t total = 0, viewed = 0;
        for (size_t f = 0; f < files.size(); f++) {
            uint64_t first = UINT64_MAX, end = 0;
            for (size_t i = 0; i < mapped.size(); i++) {
                if (from[i] != (int) f) continue;
                first = std::min<uint64_t>(first, offsets[i]);
                end = std::max<uint64_t>(end, offsets[i] + ggml_nbytes(*mapped[i]));
                total += ggml_nbytes(*mapped[i]);
            }
            void * view = nullptr;
            size_t view_size = 0;
            ggml_backend_buffer_t wrapped = nullptr;
            if (end > 0) {
                char * base = map_range(*files[f].path, first, end, view, view_size);
                wrapped = ggml_backend_cpu_buffer_from_ptr(view, view_size);
                ggml_backend_buffer_set_usage(wrapped, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
                for (size_t i = 0; i < mapped.size(); i++) {
                    if (from[i] != (int) f) continue;
                    (*mapped[i])->data = base + (offsets[i] - first);
                    (*mapped[i])->buffer = wrapped;
                }
                viewed += view_size;
            }
            ggml_backend_buffer_free(*files[f].buffer);
            unmap_file(*files[f].map, *files[f].map_size);
            *files[f].buffer = wrapped;
            *files[f].map = view;
            *files[f].map_size = view_size;
        }
        // read them in: a few threads, each touching every page of its share of the tensors in file order
        std::vector<size_t> order(mapped.size());
        for (size_t i = 0; i < order.size(); i++) order[i] = i;
        std::sort(order.begin(), order.end(), [&](size_t a, size_t b) {
            return from[a] != from[b] ? from[a] < from[b] : offsets[a] < offsets[b];
        });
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
                    const uintptr_t start = (uintptr_t) t->data & ~(page - 1);
                    madvise((void *) start, (uintptr_t) t->data + n - start, MADV_WILLNEED);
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
               total / 1073741824.0, viewed / 1073741824.0);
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
    // the old host buffers only wrapped the mappings; the new one takes the first one's place (model::~model frees it)
    for (size_t f = 0; f < files.size(); f++) {
        ggml_backend_buffer_free(*files[f].buffer);
        unmap_file(*files[f].map, *files[f].map_size);
        *files[f].buffer = nullptr;
        *files[f].map = nullptr;
        *files[f].map_size = 0;
    }
    m.buffer = ram;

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
    for (size_t f = 0; f < files.size(); f++) {
        const std::string & path = *files[f].path;
        std::vector<size_t> mine;
        for (size_t i = 0; i < copies.size(); i++) {
            if (from[i] == (int) f) mine.push_back(i);
        }
        if (mine.empty()) {
            continue;
        }
        bool done_unbuffered = false;
#ifdef _WIN32
        // Past the file cache: an ordinary read leaves a second copy of every page in the cache, and once RAM
        // ran low on the development PC (64 GB, 48 GiB to read) Windows spent minutes trading the cached
        // pages for ours. GPUE_BUFFERED_READ=1 reads the ordinary way, to compare.
        if (getenv("GPUE_BUFFERED_READ") == nullptr) {
            HANDLE h = CreateFileA(path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING,
                                   FILE_FLAG_NO_BUFFERING, nullptr);
            const size_t cap = (size_t) 32 << 20;
            char * bounce = h != INVALID_HANDLE_VALUE
                ? (char *) VirtualAlloc(nullptr, cap, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE) : nullptr;
            if (bounce != nullptr) {
                // such reads start and end on sector boundaries, in memory aligned the same way
                const uint64_t align = 4096;
                bool ok = true;
                const std::vector<GROUP_AFFINITY> nodes = numa_nodes();
                if (!nodes.empty() && f == 0) {
                    printf("gpue: the weights are spread over %d NUMA nodes\n", (int) nodes.size());
                }
                for (size_t k = 0; ok && k < mine.size(); k++) {
                    const size_t i = mine[k];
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
                        const uint64_t lo = std::max(pos, first), hi = std::min<uint64_t>(pos + got, end);
                        if (hi <= lo) {
                            ok = false;
                            break;
                        }
                        spread_copy(out + (lo - first), bounce + (lo - pos), (size_t) (hi - lo), nodes);
                        pos += got;
                        if (got % align != 0 && pos < end) {
                            ok = false;  // the file ended early
                        }
                    }
                }
                VirtualFree(bounce, 0, MEM_RELEASE);
                CloseHandle(h);
                if (!ok) {
                    fail("cannot read " + path);
                }
                done_unbuffered = true;
            } else if (h != INVALID_HANDLE_VALUE) {
                CloseHandle(h);
            }
            // (no such handle or memory: the ordinary way below)
        }
#endif
        if (done_unbuffered) {
            continue;
        }
        FILE * file = fopen(path.c_str(), "rb");
        if (file == nullptr) {
            fail("cannot open " + path);
        }
        setvbuf(file, nullptr, _IONBF, 0);  // large reads straight into the tensors
        for (size_t i : mine) {
#ifdef _WIN32
            const bool sought = _fseeki64(file, (long long) offsets[i], SEEK_SET) == 0;
#else
            const bool sought = fseeko(file, (off_t) offsets[i], SEEK_SET) == 0;
#endif
            const size_t size = ggml_nbytes(copies[i]);
            size_t done = 0;
            while (sought && done < size) {
                const size_t want = std::min<size_t>(size - done, (size_t) 64 << 20);
                const size_t got = fread((char *) copies[i]->data + done, 1, want, file);
                if (got == 0) {
                    break;
                }
                done += got;
            }
            if (done != size) {
                fclose(file);
                fail("cannot read " + path);
            }
        }
        fclose(file);
    }
}

} // namespace gpue
