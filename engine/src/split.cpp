#include "split.h"

#include "ggml-backend.h"
#include "ggml-cpu.h"

#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)
#include <immintrin.h>
#endif
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <pthread.h>
#include <sched.h>
#endif

namespace gpue {

static void pin_to(int cpu) {
#ifdef _WIN32
    if (cpu < 64) SetThreadAffinityMask(GetCurrentThread(), (DWORD_PTR) 1 << cpu);
#else
    cpu_set_t set;
    CPU_ZERO(&set);
    CPU_SET(cpu, &set);
    pthread_setaffinity_np(pthread_self(), sizeof(set), &set);
#endif
}

// "0-15;16-31" -> {{0..15}, {16..31}}
std::vector<std::vector<int>> parse_groups(const std::string & text) {
    std::vector<std::vector<int>> groups;
    size_t at = 0;
    while (at <= text.size()) {
        const size_t end = std::min(text.find(';', at), text.size());
        std::vector<int> cpus;
        size_t p = at;
        while (p < end) {
            const size_t stop = std::min(text.find(',', p), end);
            const std::string part = text.substr(p, stop - p);
            const size_t dash = part.find('-');
            const int first = atoi(part.c_str()), last = dash == std::string::npos ? first : atoi(part.c_str() + dash + 1);
            for (int c = first; c <= last; c++) cpus.push_back(c);
            p = stop + 1;
        }
        if (!cpus.empty()) groups.push_back(cpus);
        at = end + 1;
    }
    return groups;
}

// `cpus` with one logical processor of every core first and the cores' second ones after them, so
// that a few threads fixed to the first entries each get a core of their own
std::vector<int> cores_first(const std::vector<int> & cpus) {
    std::vector<int> firsts, others;
#ifdef _WIN32
    DWORD bytes = 0;
    GetLogicalProcessorInformationEx(RelationProcessorCore, nullptr, &bytes);
    std::vector<uint8_t> buf(bytes);
    uint64_t first_of_core = 0;  // bit c: c is the lowest logical processor of its core
    if (bytes > 0 && GetLogicalProcessorInformationEx(RelationProcessorCore, (PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX) buf.data(), &bytes)) {
        for (DWORD at = 0; at < bytes;) {
            auto * info = (PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX) (buf.data() + at);
            if (info->Relationship == RelationProcessorCore && info->Processor.GroupCount >= 1 && info->Processor.GroupMask[0].Group == 0) {
                const KAFFINITY mask = info->Processor.GroupMask[0].Mask;
                if (mask) first_of_core |= (uint64_t) (mask & (~mask + 1));
            }
            at += info->Size;
        }
    }
    for (int c : cpus) ((c < 64 && (first_of_core >> c & 1)) ? firsts : others).push_back(c);
#else
    for (int c : cpus) {
        const std::string path = "/sys/devices/system/cpu/cpu" + std::to_string(c) + "/topology/thread_siblings_list";
        int lowest = c;
        if (FILE * f = fopen(path.c_str(), "r")) {
            if (fscanf(f, "%d", &lowest) != 1) lowest = c;
            fclose(f);
        }
        (lowest == c ? firsts : others).push_back(c);
    }
#endif
    if (firsts.empty()) return cpus;
    firsts.insert(firsts.end(), others.begin(), others.end());
    return firsts;
}

// the logical processors of each NUMA node of this PC
std::vector<std::vector<int>> numa_groups() {
    std::vector<std::vector<int>> groups;
#ifdef _WIN32
    ULONG highest = 0;
    if (!GetNumaHighestNodeNumber(&highest)) return groups;
    for (USHORT node = 0; node <= (USHORT) highest; node++) {
        GROUP_AFFINITY mask = {};
        if (!GetNumaNodeProcessorMaskEx(node, &mask) || mask.Group != 0) continue;
        std::vector<int> cpus;
        for (int c = 0; c < 64; c++) {
            if (mask.Mask & ((KAFFINITY) 1 << c)) cpus.push_back(c);
        }
        if (!cpus.empty()) groups.push_back(cpus);
    }
#else
    for (int node = 0; node < 64; node++) {
        const std::string path = "/sys/devices/system/node/node" + std::to_string(node) + "/cpulist";
        FILE * f = fopen(path.c_str(), "r");
        if (f == nullptr) break;
        char line[4096] = {};
        if (fgets(line, sizeof(line), f) != nullptr) {
            std::string text = line;
            while (!text.empty() && (text.back() == '\n' || text.back() == ' ')) text.pop_back();
            for (auto & g : parse_groups(text)) groups.push_back(g);  // a cpulist has no ';': one group
        }
        fclose(f);
    }
#endif
    return groups;
}

int cores_among(const std::vector<int> & cpus) {
    // cores_first puts the cores' first processors first: count how many of the front are in rising order
    const std::vector<int> ordered = cores_first(cpus);
    int n = 0;
    for (size_t i = 0; i < ordered.size(); i++) {
        if (i > 0 && ordered[i] < ordered[i - 1]) break;
        n++;
    }
    return std::max(1, n);
}

// what a thread may run on, to give back after a call
#ifdef _WIN32
typedef DWORD_PTR affinity;
static affinity pin_caller(int cpu) {
    return cpu < 64 ? SetThreadAffinityMask(GetCurrentThread(), (DWORD_PTR) 1 << cpu) : 0;
}
static void unpin_caller(affinity old) {
    if (old != 0) SetThreadAffinityMask(GetCurrentThread(), old);
}
#else
typedef cpu_set_t affinity;
static affinity pin_caller(int cpu) {
    affinity old;
    CPU_ZERO(&old);
    pthread_getaffinity_np(pthread_self(), sizeof(old), &old);
    pin_to(cpu);
    return old;
}
static void unpin_caller(const affinity & old) {
    pthread_setaffinity_np(pthread_self(), sizeof(old), &old);
}
#endif

teams::teams(const std::vector<std::vector<int>> & groups, int per, int spin_us)
        : per_(per), n_groups_((int) groups.size()), n_((int) groups.size() * per), spin_us_(spin_us),
          first_cpu_(groups[0][0]) {
    for (int g = 0; g < n_groups_; g++) {
        for (int i = 0; i < per; i++) {
            if (g == 0 && i == 0) continue;  // the caller
            const int cpu = groups[(size_t) g][(size_t) i % groups[(size_t) g].size()];
            threads_.emplace_back([this, g, i, cpu] { work(g, i, cpu); });
        }
    }
}

teams::~teams() {
    {
        std::lock_guard<std::mutex> lock(m_);
        stop_ = true;
        gen_.fetch_add(1);
    }
    cv_.notify_all();
    for (std::thread & t : threads_) t.join();
}

void teams::run(const std::function<void(int, int)> & job) {
    const affinity old = pin_caller(first_cpu_);
    job_ = &job;
    left_.store(n_ - 1);
    {
        std::lock_guard<std::mutex> lock(m_);
        gen_.fetch_add(1);
    }
    cv_.notify_all();
    job(0, 0);
    while (left_.load(std::memory_order_acquire) > 0) {
    }
    unpin_caller(old);
}

static inline void cpu_relax() {
#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)
    _mm_pause();
#endif
}

void teams::work(int group, int index, int cpu) {
    pin_to(cpu);
    uint64_t seen = 0;
    for (;;) {
        const auto began = std::chrono::steady_clock::now();
        while (gen_.load(std::memory_order_acquire) == seen) {
            cpu_relax();  // (the core's other logical processor may be working)
            if (std::chrono::steady_clock::now() - began > std::chrono::microseconds(spin_us_)) {
                std::unique_lock<std::mutex> lock(m_);
                cv_.wait(lock, [&] { return gen_.load() != seen; });
                break;
            }
        }
        seen = gen_.load();
        if (stop_) return;
        (*job_)(group, index);
        left_.fetch_sub(1, std::memory_order_release);
    }
}

// ---- what GPUE_SPLIT asks for ----

const std::vector<std::vector<int>> & split_groups() {
    static const std::vector<std::vector<int>> groups = [] {
        std::vector<std::vector<int>> g;
        const char * env = getenv("GPUE_SPLIT");
        if (env == nullptr || *env == 0 || strcmp(env, "0") == 0) return g;
        const bool automatic = strcmp(env, "auto") == 0 || strcmp(env, "1") == 0;
        g = automatic ? numa_groups() : parse_groups(env);
        if (g.size() < 2 && automatic) g.clear();  // one processor: ggml's own way is right
        for (auto & cpus : g) cpus = cores_first(cpus);
        if (!g.empty()) {
            printf("gpue: the experts in RAM are divided among %d groups of processors (GPUE_SPLIT)\n", (int) g.size());
        }
        return g;
    }();
    return groups;
}

bool split_on() {
    return !split_groups().empty();
}

static teams & split_teams() {
    static std::unique_ptr<teams> pool = [] {
        const auto & groups = split_groups();
        int per = getenv("GPUE_SPLIT_THREADS") ? atoi(getenv("GPUE_SPLIT_THREADS")) : 0;
        if (per < 1) {
            per = (int) groups[0].size();
            for (const auto & cpus : groups) per = std::min(per, cores_among(cpus));
        }
        // A thread that sleeps is slow to wake, and with cards between the expert steps of a token (most of
        // all a card of another PC) the gaps are longer than a millisecond: development PC with such a card,
        // 1000 us 7.5-9.0 tokens/s, 20000 us 12.5-12.6, ggml's own threads 11.8-12.7 (experiment 62). So the
        // threads stay awake through an answer and sleep 20 ms after its last token.
        const int spin = getenv("GPUE_SPLIT_SPIN_US") ? std::max(0, atoi(getenv("GPUE_SPLIT_SPIN_US"))) : 20000;
        printf("gpue: %d threads fixed to each group compute them\n", per);
        return std::unique_ptr<teams>(new teams(groups, per, spin));
    }();
    return *pool;
}

void split_touch(ggml_tensor * t) {
    if (!split_on() || t == nullptr || t->data == nullptr) return;
    const int ng = (int) split_groups().size();
    const int64_t rows = t->ne[1], experts = t->ne[2];
    const size_t row_bytes = ggml_row_size(t->type, t->ne[0]);
    if (rows < ng) return;
    teams & pool = split_teams();
    const int per = pool.per();
    uint8_t * base = (uint8_t *) t->data;
    const std::function<void(int, int)> touch = [&](int g, int i) {
        const int64_t first = rows * g / ng, end = rows * (g + 1) / ng;
        for (int64_t e = i; e < experts; e += per) {  // the group's threads share the experts
            uint8_t * from = base + ((size_t) e * rows + first) * row_bytes;
            uint8_t * to = base + ((size_t) e * rows + end) * row_bytes;
            for (uint8_t * p = from; p < to; p += 4096) *p = 1;
        }
    };
    pool.run(touch);
}

// the threads of a group take the group's rows a few at a time from a shared counter, so that one
// that is held up does not hold up the layer
namespace {
struct counter {
    std::atomic<int64_t> next{0};
    char pad[56];
};
const int64_t ROWS = 16;
}

static std::atomic<int64_t> split_spent_ns{0};

int64_t split_ns() {
    return split_spent_ns.load(std::memory_order_relaxed);
}

static void split_mul_mat_id_op(ggml_tensor * dst, int ith, int, void *) {
    if (ith != 0) return;
    const auto started = std::chrono::steady_clock::now();
    const ggml_tensor * as = dst->src[0], * b = dst->src[1], * ids = dst->src[2];
    const int64_t cols = as->ne[0], rows = as->ne[1], n_used = ids->ne[0];
    const ggml_type_traits_cpu * traits = ggml_get_type_traits_cpu(as->type);
    const ggml_type in_type = traits->vec_dot_type;
    const size_t row_bytes = ggml_row_size(as->type, cols), in_bytes = ggml_row_size(in_type, cols);

    // the inputs as ggml's dot product wants them (q8_0 for the 4-bit types): one for each column of b
    static thread_local std::vector<uint8_t> inputs;
    const int64_t n_in = b->ne[1];
    inputs.resize((size_t) n_in * in_bytes);
    for (int64_t c = 0; c < n_in; c++) {
        const float * src = (const float *) ((const char *) b->data + c * b->nb[1]);
        if (in_type == GGML_TYPE_F32) memcpy(inputs.data() + c * in_bytes, src, in_bytes);
        else ggml_get_type_traits_cpu(in_type)->from_float(src, inputs.data() + c * in_bytes, cols);
    }

    teams & pool = split_teams();
    const int ng = pool.groups();
    static thread_local std::vector<counter> at;
    if ((int) at.size() != ng) at = std::vector<counter>((size_t) ng);
    for (counter & c : at) c.next.store(0);
    counter * counters = at.data();
    const uint8_t * in = inputs.data();
    const int32_t * picked = (const int32_t *) ids->data;
    const std::function<void(int, int)> job = [&, counters, in, picked](int g, int) {
        const int64_t first = rows * g / ng, n = rows * (g + 1) / ng - first;
        for (;;) {
            const int64_t r0 = counters[g].next.fetch_add(ROWS), r1 = std::min(r0 + ROWS, n);
            if (r0 >= n) break;
            for (int64_t u = 0; u < n_used; u++) {
                const uint8_t * w = (const uint8_t *) as->data + ((size_t) picked[u] * rows + first) * row_bytes;
                const uint8_t * x = in + (n_in == 1 ? 0 : u) * in_bytes;
                float * d = (float *) ((char *) dst->data + u * dst->nb[1]) + first;
                for (int64_t r = r0; r < r1; r++) {
                    traits->vec_dot((int) cols, d + r, 0, w + (size_t) r * row_bytes, 0, x, 0, 1);
                }
            }
        }
    };
    pool.run(job);
    split_spent_ns.fetch_add(std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - started).count(),
                             std::memory_order_relaxed);
}

ggml_tensor * split_mul_mat_id(ggml_context * ctx, ggml_tensor * as, ggml_tensor * b, ggml_tensor * ids) {
    GGML_ASSERT(b->ne[2] == 1 && ids->ne[1] == 1 && b->type == GGML_TYPE_F32);
    GGML_ASSERT(b->ne[1] == 1 || b->ne[1] == ids->ne[0]);
    ggml_tensor * args[3] = { as, b, ids };
    return ggml_custom_4d(ctx, GGML_TYPE_F32, as->ne[1], ids->ne[0], 1, 1, args, 3, split_mul_mat_id_op, 1, nullptr);
}

} // namespace gpue
