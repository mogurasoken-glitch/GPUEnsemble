// gpue-expert-bench: how fast does this PC's CPU compute the experts that stay in RAM?
//
// When a mixture-of-experts model does not fit on the cards, the experts of some layers stay in RAM
// and the CPU computes them for every generated token: on the development PC that is about 60 ms of
// a 90 ms token with gpt-oss-120b (README, "生成の速さ"). This tool runs only that step, with made-up
// weights of the same shapes and no card, so that it can be measured alone: by thread count, by
// weight type (is it the arithmetic or the memory that limits it?), and by where the process runs
// (start /node on Windows, numactl on Linux).
//
//   gpue-expert-bench [--layers 4] [--type mxfp4] [--threads 8] [--tokens 200] [--warm 20]
//                     [--embd 2880] [--ff 2880] [--experts 128] [--used 4] [--seed 1]
//                     [--split auto | "0-15;16-31"] [--check] [--large-pages]
//
// Each layer holds three tensors of --experts matrices (up, gate, down), as gpt-oss does. One token
// picks --used experts in each layer at random and computes up/gate, the activation and down, layer
// after layer. The picked experts' weights are read once per token: with --layers large enough the
// weights do not fit in the processor's cache, as in the model. Memory: about 1.7 GB a layer at
// mxfp4 (the type of gpt-oss's experts) with the default shapes.
//
// --split is an experiment for PCs with two processors. ggml puts all the weights where the process
// starts, and the threads of the other processor then read memory that is far from them: on the
// development PC 16 or 32 threads are no faster than 8, while two copies of this tool, one on each
// processor with its own weights, each keep their speed (experiment 56). With --split the rows of
// every expert matrix are divided among the groups of logical processors given (auto: the PC's NUMA
// nodes), and --threads threads fixed to each group compute their own rows. The matrices stay whole
// in the address space, as a model's tensors are; before they are filled, a thread of each group
// writes one byte into every page of its rows, which is what makes the system put those pages into
// that group's memory. The weights themselves are then written by the main thread, as a model's
// reader would. --check compares its numbers with ggml's on a token.

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"

#include "ggml-cpu.h"
#include "split.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <functional>
#include <memory>
#include <mutex>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <thread>
#include <vector>

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <pthread.h>
#include <sched.h>
#include <sys/mman.h>
#endif

namespace {

double now_ms() {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

ggml_type type_by_name(const std::string & name) {
    for (int t = 0; t < GGML_TYPE_COUNT; t++) {
        const char * n = ggml_type_name((ggml_type) t);
        if (n == nullptr) continue;
        std::string lower = n;
        std::transform(lower.begin(), lower.end(), lower.begin(), [](unsigned char c) { return (char) tolower(c); });
        if (lower == name) return (ggml_type) t;
    }
    return GGML_TYPE_COUNT;
}

// one matrix of `rows` rows of `cols` weights in `type`, from random numbers
std::vector<uint8_t> one_matrix(ggml_type type, int64_t cols, int64_t rows, std::mt19937 & rng) {
    std::vector<float> src((size_t) cols * rows);
    std::normal_distribution<float> normal(0.0f, 0.02f);
    for (float & v : src) v = normal(rng);
    std::vector<uint8_t> out(ggml_row_size(type, cols) * (size_t) rows);
    if (type == GGML_TYPE_F32) {
        memcpy(out.data(), src.data(), out.size());
    } else {
        ggml_quantize_chunk(type, src.data(), out.data(), 0, rows, cols, nullptr);
    }
    return out;
}

// ---- --split: the same step with the rows of each matrix divided among groups of processors ----

using gpue::teams;
using gpue::parse_groups;
using gpue::numa_groups;
using gpue::cores_first;

// One layer's experts: whole matrices, experts x rows. Group g computes rows [first[g], first[g + 1])
// of every expert's matrix, and its threads touched the pages of those rows first.
struct split_layer {
    uint8_t * up = nullptr, * gate = nullptr, * down = nullptr;
};

struct split_model {
    ggml_type type;
    int embd, ff, experts, groups;
    size_t row_in, row_out;             // bytes of a row of embd weights, of ff weights
    std::vector<int> ff_first, embd_first;  // row ranges of the groups, groups + 1 entries each
    std::vector<split_layer> layers;
    std::vector<void *> blocks;

    ~split_model() {
        for (void * b : blocks) {
#ifdef _WIN32
            VirtualFree(b, 0, MEM_RELEASE);
#else
            free(b);
#endif
        }
    }
};

// --large-pages: the weights in pages of 2 MiB instead of 4 KiB, so that reading them asks the processor
// for 512 times fewer page table entries. Windows gives such pages only to an account with the right to
// lock pages in memory ("Lock pages in memory" in the local security policy; the account must sign in
// again after it is given), all of them at once and never to the page file; Linux gives them where it
// can when asked (transparent huge pages).
#ifdef _WIN32
// turns on the right to lock pages for this process; false when the account does not have it
bool lock_pages_right() {
    HANDLE token = nullptr;
    if (!OpenProcessToken(GetCurrentProcess(), TOKEN_ADJUST_PRIVILEGES | TOKEN_QUERY, &token)) return false;
    TOKEN_PRIVILEGES tp = {};
    tp.PrivilegeCount = 1;
    tp.Privileges[0].Attributes = SE_PRIVILEGE_ENABLED;
    bool ok = LookupPrivilegeValueA(nullptr, "SeLockMemoryPrivilege", &tp.Privileges[0].Luid) != 0;
    ok = ok && AdjustTokenPrivileges(token, FALSE, &tp, 0, nullptr, nullptr) != 0 && GetLastError() == ERROR_SUCCESS;
    CloseHandle(token);
    return ok;
}

// the NUMA node of a logical processor (0 when the system does not tell)
int node_of(int cpu) {
    PROCESSOR_NUMBER pn = {};
    pn.Group = (WORD) (cpu / 64);
    pn.Number = (BYTE) (cpu % 64);
    USHORT node = 0;
    return GetNumaProcessorNodeEx(&pn, &node) && node != 0xffff ? (int) node : 0;
}
#endif

// `node`: with large pages on Windows the memory is taken at once, from this NUMA node (nothing is left
// for the first write to decide)
void * big_block(size_t bytes, bool large = false, int node = 0) {
#ifdef _WIN32
    if (large) {
        const size_t page = GetLargePageMinimum();
        if (page == 0) return nullptr;
        bytes = (bytes + page - 1) / page * page;
        void * p = VirtualAllocExNuma(GetCurrentProcess(), nullptr, bytes, MEM_RESERVE | MEM_COMMIT | MEM_LARGE_PAGES,
                                      PAGE_READWRITE, (DWORD) node);
        if (p == nullptr) {
            // 1450: not enough memory free in whole large pages; 1314: the right to lock pages is not held
            fprintf(stderr, "gpue-expert-bench: Windows gave no %.0f MiB in large pages (error %lu)\n",
                    (double) bytes / (1 << 20), (unsigned long) GetLastError());
        }
        return p;
    }
    return VirtualAlloc(nullptr, bytes, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);
#else
    (void) node;
    void * p = nullptr;
    const size_t align = large ? ((size_t) 2 << 20) : 4096;
    if (large) bytes = (bytes + align - 1) / align * align;
    if (posix_memalign(&p, align, bytes) != 0) return nullptr;
#ifdef MADV_HUGEPAGE
    if (large) madvise(p, bytes, MADV_HUGEPAGE);
#endif
    return p;
#endif
}

// the step of one layer for one token: `x` (embd numbers) in, the sum of the picked experts' outputs
// (embd numbers) out; the same arithmetic as ggml's mul_mat_id / swiglu_oai / mul_mat_id
struct split_step {
    const split_model & m;
    teams & pool;
    int used;
    const ggml_type_traits_cpu * traits;
    const ggml_type_traits_cpu * in_traits;
    std::vector<uint8_t> xq;                 // the input as ggml's dot product wants it (q8_0 for the 4-bit types)
    std::vector<std::vector<uint8_t>> actq;  // the same for each picked expert's activation
    std::vector<float> up, gate, act, down;  // used x ff, used x ff, used x ff, used x embd
    // The threads of a group take the group's rows a few at a time from a shared counter, so that
    // one that is held up does not hold up the layer.
    struct counter { std::atomic<int> next{0}; char pad[60]; };
    std::vector<counter> at;
    static constexpr int ROWS = 16;

    split_step(const split_model & model, teams & t, int n_used)
        : m(model), pool(t), used(n_used), traits(ggml_get_type_traits_cpu(model.type)),
          in_traits(ggml_get_type_traits_cpu(traits->vec_dot_type)) {
        xq.resize(ggml_row_size(traits->vec_dot_type, m.embd));
        actq.assign((size_t) used, std::vector<uint8_t>(ggml_row_size(traits->vec_dot_type, m.ff)));
        up.resize((size_t) used * m.ff);
        gate.resize((size_t) used * m.ff);
        act.resize((size_t) used * m.ff);
        down.resize((size_t) used * m.embd);
        at = std::vector<counter>((size_t) m.groups);
    }

    void as_input(const float * src, uint8_t * dst, int n) const {
        if (traits->vec_dot_type == GGML_TYPE_F32) memcpy(dst, src, sizeof(float) * (size_t) n);
        else in_traits->from_float(src, dst, n);
    }

    void run(const split_layer & l, const int32_t * picked, const float * x, float * out) {
        as_input(x, xq.data(), m.embd);
        for (counter & c : at) c.next.store(0);
        const std::function<void(int, int)> first = [&](int g, int) {
            const int rows = m.ff_first[(size_t) g + 1] - m.ff_first[(size_t) g];
            for (;;) {
                const int r0 = at[(size_t) g].next.fetch_add(ROWS), r1 = std::min(r0 + ROWS, rows);
                if (r0 >= rows) break;
                for (int u = 0; u < used; u++) {
                    const size_t from = ((size_t) picked[u] * m.ff + m.ff_first[(size_t) g]) * m.row_in;
                    const uint8_t * wu = l.up + from, * wg = l.gate + from;
                    float * du = up.data() + (size_t) u * m.ff + m.ff_first[(size_t) g];
                    float * dg = gate.data() + (size_t) u * m.ff + m.ff_first[(size_t) g];
                    for (int r = r0; r < r1; r++) {
                        traits->vec_dot(m.embd, du + r, 0, wu + (size_t) r * m.row_in, 0, xq.data(), 0, 1);
                        traits->vec_dot(m.embd, dg + r, 0, wg + (size_t) r * m.row_in, 0, xq.data(), 0, 1);
                    }
                }
            }
        };
        pool.run(first);
        const float alpha = 1.702f, limit = 7.0f;
        for (int u = 0; u < used; u++) {
            float * a = act.data() + (size_t) u * m.ff;
            const float * g = gate.data() + (size_t) u * m.ff, * p = up.data() + (size_t) u * m.ff;
            for (int k = 0; k < m.ff; k++) {
                const float v = std::min(g[k], limit);
                const float y = std::max(-limit, std::min(p[k], limit));
                a[k] = v / (1.0f + expf(alpha * (-v))) * (y + 1.0f);
            }
            as_input(a, actq[(size_t) u].data(), m.ff);
        }
        for (counter & c : at) c.next.store(0);
        const std::function<void(int, int)> second = [&](int g, int) {
            const int rows = m.embd_first[(size_t) g + 1] - m.embd_first[(size_t) g];
            for (;;) {
                const int r0 = at[(size_t) g].next.fetch_add(ROWS), r1 = std::min(r0 + ROWS, rows);
                if (r0 >= rows) break;
                for (int u = 0; u < used; u++) {
                    const uint8_t * w = l.down + ((size_t) picked[u] * m.embd + m.embd_first[(size_t) g]) * m.row_out;
                    float * d = down.data() + (size_t) u * m.embd + m.embd_first[(size_t) g];
                    for (int r = r0; r < r1; r++) {
                        traits->vec_dot(m.ff, d + r, 0, w + (size_t) r * m.row_out, 0, actq[(size_t) u].data(), 0, 1);
                    }
                }
            }
        };
        pool.run(second);
        for (int k = 0; k < m.embd; k++) {
            float sum = 0;
            for (int u = 0; u < used; u++) sum += down[(size_t) u * m.embd + k];
            out[k] = sum;
        }
    }
};

void rms_norm(float * v, int n) {
    double sum = 0;
    for (int i = 0; i < n; i++) sum += (double) v[i] * v[i];
    const float scale = 1.0f / sqrtf((float) (sum / n) + 1e-6f);
    for (int i = 0; i < n; i++) v[i] *= scale;
}

}  // namespace

int main(int argc, char ** argv) {
    int layers = 4, threads = 8, tokens = 200, warm = 20, embd = 2880, ff = 2880, experts = 128, used = 4, seed = 1;
    std::string type_name = "mxfp4", split;
    bool check = false, large = false;
    for (int i = 1; i < argc; i++) {
        const std::string a = argv[i];
        auto value = [&]() -> const char * {
            if (i + 1 >= argc) {
                fprintf(stderr, "gpue-expert-bench: %s needs a value\n", a.c_str());
                exit(2);
            }
            return argv[++i];
        };
        if (a == "--layers") layers = atoi(value());
        else if (a == "--type") type_name = value();
        else if (a == "--threads") threads = atoi(value());
        else if (a == "--tokens") tokens = atoi(value());
        else if (a == "--warm") warm = atoi(value());
        else if (a == "--embd") embd = atoi(value());
        else if (a == "--ff") ff = atoi(value());
        else if (a == "--experts") experts = atoi(value());
        else if (a == "--used") used = atoi(value());
        else if (a == "--seed") seed = atoi(value());
        else if (a == "--split") split = value();
        else if (a == "--check") check = true;
        else if (a == "--large-pages") large = true;
        else {
            fprintf(stderr, "usage: gpue-expert-bench [--layers 4] [--type mxfp4] [--threads 8] [--tokens 200] [--warm 20]\n"
                            "                         [--embd 2880] [--ff 2880] [--experts 128] [--used 4] [--seed 1]\n"
                            "                         [--split auto|\"0-15;16-31\"] [--check] [--large-pages]\n");
            return 2;
        }
    }
    const ggml_type type = type_by_name(type_name);
    if (type == GGML_TYPE_COUNT) {
        fprintf(stderr, "gpue-expert-bench: no weight type %s (mxfp4, q4_0, q8_0, f32, ...)\n", type_name.c_str());
        return 2;
    }
    if (embd % ggml_blck_size(type) != 0 || ff % ggml_blck_size(type) != 0) {
        fprintf(stderr, "gpue-expert-bench: %s holds weights in blocks of %d, and %d or %d is no multiple of that\n",
                type_name.c_str(), (int) ggml_blck_size(type), embd, ff);
        return 2;
    }
    if (layers < 1 || threads < 1 || tokens < 1 || warm < 0 || used < 1 || used > experts || embd % 32 != 0 || ff % 32 != 0) {
        fprintf(stderr, "gpue-expert-bench: need --layers, --threads, --tokens >= 1, --used <= --experts, --embd and --ff multiples of 32\n");
        return 2;
    }

    std::vector<std::vector<int>> groups;
    if (!split.empty()) {
        groups = split == "auto" ? numa_groups() : parse_groups(split);
        for (auto & g : groups) g = cores_first(g);
        if (groups.empty()) {
            fprintf(stderr, "gpue-expert-bench: --split %s names no processors%s\n", split.c_str(),
                    split == "auto" ? " (this PC does not tell its NUMA nodes: give the lists, \"0-15;16-31\")" : "");
            return 2;
        }
        if (embd < 32 * (int) groups.size() || ff < 32 * (int) groups.size()) {
            fprintf(stderr, "gpue-expert-bench: too few rows for %d groups\n", (int) groups.size());
            return 2;
        }
    }
    if (large && groups.size() != 1) {
        // Windows takes large pages from one node for a whole block, and the rows of two groups lie in turn
        // inside a block: this measures what the pages themselves give, with one group
        fprintf(stderr, "gpue-expert-bench: --large-pages measures one group of processors for now: give --split with one list, \"0-15\"\n");
        return 2;
    }
#ifdef _WIN32
    if (large && !lock_pages_right()) {
        fprintf(stderr, "gpue-expert-bench: this account has no right to lock pages in memory, which Windows asks for large pages "
                        "(local security policy, \"Lock pages in memory\"; sign in again after it is given)\n");
        return 3;
    }
#endif
    const bool with_ggml = split.empty() || check;

    ggml_backend_load_all();
    ggml_backend_t cpu = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
    if (cpu == nullptr) {
        fprintf(stderr, "gpue-expert-bench: this build has no CPU backend\n");
        return 1;
    }
    {
        // the thread count is set through the backend's registry, as llama.cpp does
        ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(ggml_backend_get_device(cpu));
        auto set_threads = (ggml_backend_set_n_threads_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_set_n_threads");
        if (set_threads == nullptr) {
            fprintf(stderr, "gpue-expert-bench: the CPU backend does not take a thread count\n");
            return 1;
        }
        set_threads(cpu, threads);
    }

    // every expert gets the same made-up matrix: what is measured is reading and multiplying them,
    // and each copy is memory of its own
    std::mt19937 rng((unsigned) seed);
    const std::vector<uint8_t> in = one_matrix(type, embd, ff, rng), out = one_matrix(type, ff, embd, rng);
    const double token_gb = (double) layers * used * (2.0 * in.size() + (double) out.size()) / 1e9;
    double weight_gb = 0;

    // ggml's own way: whole tensors, one graph for a token through every layer
    ggml_context * wctx = nullptr, * ctx = nullptr;
    ggml_backend_buffer_t wbuf = nullptr;
    ggml_gallocr_t galloc = nullptr;
    ggml_cgraph * gf = nullptr;
    ggml_tensor * inp = nullptr, * result = nullptr;
    std::vector<ggml_tensor *> picks;
    if (with_ggml) {
        ggml_init_params wp = { ggml_tensor_overhead() * (size_t) layers * 3 + 1024, nullptr, /*.no_alloc =*/ true };
        wctx = ggml_init(wp);
        struct layer { ggml_tensor * up, * gate, * down; };
        std::vector<layer> ls((size_t) layers);
        for (layer & l : ls) {
            l.up   = ggml_new_tensor_3d(wctx, type, embd, ff, experts);
            l.gate = ggml_new_tensor_3d(wctx, type, embd, ff, experts);
            l.down = ggml_new_tensor_3d(wctx, type, ff, embd, experts);
        }
        wbuf = ggml_backend_alloc_ctx_tensors(wctx, cpu);
        if (wbuf == nullptr) {
            fprintf(stderr, "gpue-expert-bench: no memory for %d layers\n", layers);
            return 1;
        }
        for (layer & l : ls) {
            for (int e = 0; e < experts; e++) {
                memcpy((uint8_t *) l.up->data + in.size() * (size_t) e, in.data(), in.size());
                memcpy((uint8_t *) l.gate->data + in.size() * (size_t) e, in.data(), in.size());
                memcpy((uint8_t *) l.down->data + out.size() * (size_t) e, out.data(), out.size());
            }
        }
        weight_gb = ggml_backend_buffer_get_size(wbuf) / 1e9;

        ggml_init_params gp = { ggml_tensor_overhead() * ((size_t) layers * 24 + 16) + ggml_graph_overhead_custom(4096, false),
                                nullptr, /*.no_alloc =*/ true };
        ctx = ggml_init(gp);
        gf = ggml_new_graph_custom(ctx, 4096, false);
        inp = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, embd, 1, 1);
        ggml_set_input(inp);
        ggml_tensor * cur = inp;
        for (const layer & l : ls) {
            ggml_tensor * selected = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, used, 1);
            ggml_set_input(selected);
            picks.push_back(selected);
            ggml_tensor * up   = ggml_mul_mat_id(ctx, l.up, cur, selected);    // [ff, used, 1]
            ggml_tensor * gate = ggml_mul_mat_id(ctx, l.gate, cur, selected);
            ggml_tensor * act  = ggml_swiglu_oai(ctx, gate, up, 1.702f, 7.0f);
            ggml_tensor * down = ggml_mul_mat_id(ctx, l.down, act, selected);  // [embd, used, 1]
            ggml_tensor * sum = nullptr;
            for (int i = 0; i < used; i++) {
                ggml_tensor * one = ggml_view_2d(ctx, down, embd, 1, down->nb[2], (size_t) i * down->nb[1]);
                sum = sum ? ggml_add(ctx, sum, one) : one;
            }
            cur = ggml_reshape_3d(ctx, ggml_rms_norm(ctx, sum, 1e-6f), embd, 1, 1);  // keeps the numbers in range
        }
        result = cur;
        ggml_set_output(result);
        ggml_build_forward_expand(gf, result);
        galloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(cpu));
        if (!ggml_gallocr_alloc_graph(galloc, gf)) {
            fprintf(stderr, "gpue-expert-bench: no memory for the graph\n");
            return 1;
        }
    }

    // --split: the rows of each matrix divided among the groups, each part written first by its own group
    split_model sm;
    std::unique_ptr<teams> pool;
    std::unique_ptr<split_step> step;
    if (!groups.empty()) {
        const int ng = (int) groups.size();
        sm.type = type; sm.embd = embd; sm.ff = ff; sm.experts = experts; sm.groups = ng;
        sm.row_in = ggml_row_size(type, embd);
        sm.row_out = ggml_row_size(type, ff);
        for (int g = 0; g <= ng; g++) {
            sm.ff_first.push_back((int) ((int64_t) ff * g / ng));
            sm.embd_first.push_back((int) ((int64_t) embd * g / ng));
        }
        sm.layers.assign((size_t) layers, split_layer{});
        for (split_layer & l : sm.layers) {
            int node = 0;
#ifdef _WIN32
            node = node_of(groups[0][0]);
#endif
            l.up = (uint8_t *) big_block(in.size() * experts, large, node);
            l.gate = (uint8_t *) big_block(in.size() * experts, large, node);
            l.down = (uint8_t *) big_block(out.size() * experts, large, node);
            for (uint8_t * b : {l.up, l.gate, l.down}) {
                if (b == nullptr) {
                    fprintf(stderr, "gpue-expert-bench: no memory for %d layers%s\n", layers,
                            large ? " in large pages (Windows needs that much RAM free in whole pieces of 2 MiB: fewer --layers, "
                                    "or soon after the PC starts)" : "");
                    return 1;
                }
                sm.blocks.push_back(b);
            }
        }
        pool.reset(new teams(groups, threads));
        // each group writes a byte into every page of its rows before anything else does: the system
        // then takes those pages from that group's memory
        const std::function<void(int, int)> touch = [&](int g, int i) {
            auto rows_of = [&](uint8_t * base, size_t row_bytes, int n_rows, const std::vector<int> & first) {
                for (int e = i; e < experts; e += threads) {  // the group's threads share the experts
                    uint8_t * from = base + ((size_t) e * n_rows + first[(size_t) g]) * row_bytes;
                    uint8_t * to = base + ((size_t) e * n_rows + first[(size_t) g + 1]) * row_bytes;
                    for (uint8_t * p = from; p < to; p += 4096) *p = 1;
                }
            };
            for (split_layer & l : sm.layers) {
                rows_of(l.up, sm.row_in, ff, sm.ff_first);
                rows_of(l.gate, sm.row_in, ff, sm.ff_first);
                rows_of(l.down, sm.row_out, embd, sm.embd_first);
            }
        };
        pool->run(touch);
        for (split_layer & l : sm.layers) {
            for (int e = 0; e < experts; e++) {
                memcpy(l.up + in.size() * (size_t) e, in.data(), in.size());
                memcpy(l.gate + in.size() * (size_t) e, in.data(), in.size());
                memcpy(l.down + out.size() * (size_t) e, out.data(), out.size());
            }
        }
        step.reset(new split_step(sm, *pool, used));
        weight_gb = (double) layers * experts * (2.0 * in.size() + (double) out.size()) / 1e9;
    }

    std::vector<float> x((size_t) embd);
    std::normal_distribution<float> normal(0.0f, 1.0f);
    for (float & v : x) v = normal(rng);
    std::vector<int32_t> all((size_t) experts);
    for (int e = 0; e < experts; e++) all[(size_t) e] = e;
    std::vector<std::vector<int32_t>> picked((size_t) layers, std::vector<int32_t>((size_t) used));
    std::vector<float> a((size_t) embd), b((size_t) embd), by_ggml((size_t) embd);

    auto pick = [&]() {
        for (int l = 0; l < layers; l++) {
            std::shuffle(all.begin(), all.end(), rng);
            std::copy(all.begin(), all.begin() + used, picked[(size_t) l].begin());
        }
    };
    auto token_ggml = [&]() -> bool {
        ggml_backend_tensor_set(inp, x.data(), 0, ggml_nbytes(inp));
        for (int l = 0; l < layers; l++) ggml_backend_tensor_set(picks[(size_t) l], picked[(size_t) l].data(), 0, ggml_nbytes(picks[(size_t) l]));
        return ggml_backend_graph_compute(cpu, gf) == GGML_STATUS_SUCCESS;
    };
    auto token_split = [&]() {
        a = x;
        for (int l = 0; l < layers; l++) {
            step->run(sm.layers[(size_t) l], picked[(size_t) l].data(), a.data(), b.data());
            rms_norm(b.data(), embd);
            a.swap(b);
        }
    };

    if (groups.empty()) {
        printf("gpue-expert-bench: %d layers of %d experts (%d x %d, %s), %d picked a token; weights %.2f GB, %.3f GB read a token; %d threads\n",
               layers, experts, embd, ff, ggml_type_name(type), used, weight_gb, token_gb, threads);
    } else {
        printf("gpue-expert-bench: %d layers of %d experts (%d x %d, %s), %d picked a token; weights %.2f GB, %.3f GB read a token; "
               "rows split over %d groups of processors, %d threads fixed to each\n",
               layers, experts, embd, ff, ggml_type_name(type), used, weight_gb, token_gb, (int) groups.size(), threads);
        if (large) printf("the weights lie in large pages (--large-pages)\n");
    }
    if (check) {
        if (groups.empty()) {
            fprintf(stderr, "gpue-expert-bench: --check compares --split with ggml: give --split\n");
            return 2;
        }
        double worst = 0, size = 0;
        for (int t = 0; t < 5; t++) {
            pick();
            if (!token_ggml()) {
                fprintf(stderr, "gpue-expert-bench: the computation failed\n");
                return 1;
            }
            ggml_backend_tensor_get(result, by_ggml.data(), 0, ggml_nbytes(result));
            token_split();
            for (int k = 0; k < embd; k++) {
                worst = std::max(worst, (double) fabsf(a[(size_t) k] - by_ggml[(size_t) k]));
                size = std::max(size, (double) fabsf(by_ggml[(size_t) k]));
            }
        }
        printf("check: 5 tokens, largest difference from ggml %.3g (largest value %.3g): %s\n", worst, size,
               worst <= 1e-3 * std::max(size, 1.0) ? "the same" : "DIFFERENT");
        if (worst > 1e-3 * std::max(size, 1.0)) return 1;
    }

    std::vector<double> times;
    for (int t = 0; t < warm + tokens; t++) {
        pick();
        const double start = now_ms();
        if (groups.empty()) {
            if (!token_ggml()) {
                fprintf(stderr, "gpue-expert-bench: the computation failed\n");
                return 1;
            }
        } else {
            token_split();
        }
        if (t >= warm) times.push_back(now_ms() - start);
    }
    std::sort(times.begin(), times.end());
    double sum = 0;
    for (double v : times) sum += v;
    const double mean = sum / times.size(), median = times[times.size() / 2];
    printf("a token: mean %.2f ms, median %.2f ms, fastest %.2f ms, slowest %.2f ms\n", mean, median, times.front(), times.back());
    printf("a layer: %.3f ms (median); weights read at %.1f GB/s\n", median / layers, token_gb / (median / 1000.0));

    step.reset();
    pool.reset();
    if (with_ggml) {
        ggml_gallocr_free(galloc);
        ggml_free(ctx);
        ggml_backend_buffer_free(wbuf);
        ggml_free(wctx);
    }
    ggml_backend_free(cpu);
    return 0;
}
