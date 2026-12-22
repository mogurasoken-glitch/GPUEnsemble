#include "split.h"

#include "ggml-backend.h"
#include "ggml-cpu.h"

#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)
#include <immintrin.h>
#endif
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <memory>
#include <mutex>
#include <string>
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

static std::atomic<int> teams_running{0};

bool split_busy() {
    return teams_running.load(std::memory_order_relaxed) > 0;
}

void teams::run(const std::function<void(int, int)> & job) {
    struct running {
        running() { teams_running.fetch_add(1, std::memory_order_relaxed); }
        ~running() { teams_running.fetch_sub(1, std::memory_order_relaxed); }
    } now_running;
    // One job at a time. Two stages of a pipeline can each ask from a thread of their own (chunks of a few
    // tokens following one another through the stages), and the threads know one job: without this both
    // computed wrong numbers or the process fell (gpue-compare, chunks of one token, experts in RAM in both
    // stages; found with experiment 148). A generated token passes the stages one after the other.
    std::lock_guard<std::mutex> one(run_m_);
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

void split_keep_off() {
    if (!split_on()) return;
    const auto & groups = split_groups();
    const int per = split_teams().per();
    std::vector<int> free_cpus;
    for (const auto & cpus : groups) {
        for (size_t i = (size_t) per; i < cpus.size(); i++) free_cpus.push_back(cpus[i]);
    }
    if (free_cpus.empty()) return;
#ifdef _WIN32
    DWORD_PTR mask = 0;
    for (int c : free_cpus) {
        if (c < 64) mask |= (DWORD_PTR) 1 << c;
    }
    if (mask != 0) SetThreadAffinityMask(GetCurrentThread(), mask);
#else
    cpu_set_t set;
    CPU_ZERO(&set);
    for (int c : free_cpus) CPU_SET(c, &set);
    pthread_setaffinity_np(pthread_self(), sizeof(set), &set);
#endif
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

// How many rows a thread takes at a time. An operation ends when its last thread ends, and the rows
// taken last end up to one portion after the others; too small a portion costs every thread more trips
// to the counter. Measured on the development PC (two processors of 8 cores, Qwen3.8-Flash-Next, 43 layers
// of experts in RAM, experiment 147): 16 rows at a time 10.8-10.9 tokens/s, 4 rows 11.2, 2 rows 10.8-10.9,
// 1 row 10.5; the operation's last thread ended 415, 394, 411 and 442 microseconds after the call. So: a
// sixteenth of what one thread of the group gets when all get the same, between 1 and 16 rows (11.2
// there, as with 4). Qwen4-35B-A3B (13 layers in RAM, experiment 148): 38.1-38.2 with 16 rows, 38.2-38.6
// so, 38.7 with 8.
//   GPUE_SPLIT_ROWS=N: N rows at a time instead (0: as above).
//   GPUE_SPLIT_TUNE=FILE (for measurements): the number is read from FILE again every 256 operations, so
//   that one loaded model can be measured with several values.
std::atomic<int> rows_asked{getenv("GPUE_SPLIT_ROWS") ? std::max(0, atoi(getenv("GPUE_SPLIT_ROWS"))) : 0};

// rows a thread takes at a time of a group's `n` rows shared by `per` threads
int64_t portion(int64_t n, int per) {
    const int asked = rows_asked.load(std::memory_order_relaxed);
    if (asked > 0) return asked;
    return std::min<int64_t>(16, std::max<int64_t>(1, n / ((int64_t) per * 16)));
}
}

static std::atomic<int64_t> split_spent_ns{0};

int64_t split_ns() {
    return split_spent_ns.load(std::memory_order_relaxed);
}

// GPUE_EXPERT_STATS=FILE (an experiment): how often a generated token picked each expert of each layer
// whose experts are in RAM, written to FILE as one line per layer ("blk.N.ffn_down_exps.weight: c0 c1 ...")
// every 4000 picks of a layer and never reset. For finding how many experts of a layer most tokens use.
static void count_picks(const ggml_tensor * as, const ggml_tensor * ids) {
    static const char * const path = getenv("GPUE_EXPERT_STATS");
    if (path == nullptr || strstr(as->name, "ffn_down_exps") == nullptr) return;
    static std::mutex lock;
    static std::map<std::string, std::vector<int64_t>> counts;
    static int64_t calls = 0;
    std::lock_guard<std::mutex> hold(lock);
    std::vector<int64_t> & c = counts[as->name];
    c.resize((size_t) as->ne[2], 0);
    for (int64_t t = 0; t < ids->ne[1]; t++) {
        const int32_t * picked = (const int32_t *) ((const char *) ids->data + t * ids->nb[1]);
        for (int64_t u = 0; u < ids->ne[0]; u++) {
            if (picked[u] >= 0 && picked[u] < (int32_t) c.size()) c[picked[u]]++;
        }
    }
    if (++calls % 4000 == 0) {
        if (FILE * f = fopen(path, "w")) {
            for (const auto & layer : counts) {
                fprintf(f, "%s:", layer.first.c_str());
                for (int64_t n : layer.second) fprintf(f, " %lld", (long long) n);
                fprintf(f, "\n");
            }
            fclose(f);
        }
    }
}

// GPUE_SPLIT_STATS=1 (a measurement): where the time of the experts in RAM goes, printed every 3000
// operations and never reset: the whole operation, the input's conversion, and for the threads the time each
// took to start after the call and the time it worked. Threads that all work for as long as the operation
// lasts are limited by the arithmetic or the memory; threads that start late or end early are not.
namespace {
struct split_stats {
    std::atomic<int64_t> calls{0}, wall_ns{0}, convert_ns{0}, start_ns{0}, busy_ns{0}, late_ns{0}, threads{0}, last_ns{0};
};
split_stats stats;
const bool stats_on = getenv("GPUE_SPLIT_STATS") != nullptr && atoi(getenv("GPUE_SPLIT_STATS")) > 0;
int64_t since_ns(std::chrono::steady_clock::time_point t) {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - t).count();
}
void print_stats() {
    const double n = (double) std::max<int64_t>(1, stats.calls.load()), th = (double) std::max<int64_t>(1, stats.threads.load());
    fprintf(stderr, "gpue split stats: %lld operations; each %.0f us (input %.0f us); a thread starts after %.0f us "
                    "(the slowest after %.0f us) and works %.0f us (the one that ends last, %.0f us after the call); "
                    "rows at a time: %d (0: by the size of the operation)\n", (long long) stats.calls.load(),
            stats.wall_ns.load() / n / 1000.0, stats.convert_ns.load() / n / 1000.0, stats.start_ns.load() / th / 1000.0,
            stats.late_ns.load() / n / 1000.0, stats.busy_ns.load() / th / 1000.0, stats.last_ns.load() / n / 1000.0,
            rows_asked.load());
}

// GPUE_SPLIT_TUNE: the rows at a time are read again from the file now and then; a change starts the
// statistics anew
void tune() {
    static const char * const path = getenv("GPUE_SPLIT_TUNE");
    static std::atomic<int64_t> calls{0};
    if (path == nullptr || calls.fetch_add(1, std::memory_order_relaxed) % 256 != 0) return;
    int rows = 0;
    FILE * f = fopen(path, "r");
    if (f == nullptr) return;
    const int got = fscanf(f, "%d", &rows);
    fclose(f);
    if (got != 1 || rows < 0 || rows == rows_asked.load()) return;
    if (stats_on && stats.calls.load() > 0) print_stats();
    rows_asked.store(rows);
    fprintf(stderr, "gpue: the experts in RAM are now taken %d rows at a time (GPUE_SPLIT_TUNE)\n", rows);
    for (std::atomic<int64_t> * v : { &stats.calls, &stats.wall_ns, &stats.convert_ns, &stats.start_ns, &stats.busy_ns,
                                      &stats.late_ns, &stats.threads, &stats.last_ns }) {
        v->store(0);
    }
}
}

static std::atomic<int>     tail_rank{-1};  // (-1: GPUE_TAIL_RANK not read yet)
static std::atomic<int64_t> tail_skipped{0};

void split_tail_rank(int rank) {
    tail_rank.store(rank >= 2 ? rank : 0);
}

int split_tail_rank() {
    int rank = tail_rank.load(std::memory_order_relaxed);
    if (rank < 0) {
        const char * asked = getenv("GPUE_TAIL_RANK");
        rank = asked != nullptr && atoi(asked) >= 2 ? atoi(asked) : 0;
        tail_rank.store(rank);
    }
    return rank;
}

int64_t split_tail_skipped() {
    return tail_skipped.load(std::memory_order_relaxed);
}

static void split_mul_mat_id_op(ggml_tensor * dst, int ith, int, void * userdata) {
    if (ith != 0) return;
    tune();
    const auto started = std::chrono::steady_clock::now();
    const ggml_tensor * as = dst->src[0], * b = dst->src[1], * ids = dst->src[2];
    count_picks(as, ids);
    const int64_t cols = as->ne[0], rows = as->ne[1], n_used = ids->ne[0], n_tok = ids->ne[1];
    // the picks computed: all of them, or those before the rank asked to be left out (split_tail_rank)
    const int     rank = userdata != nullptr ? split_tail_rank() : 0;
    const int64_t keep = rank >= 2 ? std::min<int64_t>(n_used, rank - 1) : n_used;
    if (keep < n_used && strstr(as->name, "ffn_down_exps") != nullptr) {
        tail_skipped.fetch_add((n_used - keep) * n_tok, std::memory_order_relaxed);
    }
    const ggml_type_traits_cpu * traits = ggml_get_type_traits_cpu(as->type);
    const ggml_type in_type = traits->vec_dot_type;
    const size_t row_bytes = ggml_row_size(as->type, cols), in_bytes = ggml_row_size(in_type, cols);

    // the inputs as ggml's dot product wants them (q8_0 for the 4-bit types): one for each column of b, token after token
    static thread_local std::vector<uint8_t> inputs;
    const int64_t n_in = b->ne[1];
    inputs.resize((size_t) (n_in * n_tok) * in_bytes);
    for (int64_t t = 0; t < n_tok; t++) {
        for (int64_t c = 0; c < std::min(n_in, keep); c++) {  // (one input for all picks, or one for each: the kept ones)
            const float * src = (const float *) ((const char *) b->data + t * b->nb[2] + c * b->nb[1]);
            uint8_t * to = inputs.data() + (size_t) (t * n_in + c) * in_bytes;
            if (in_type == GGML_TYPE_F32) memcpy(to, src, in_bytes);
            else ggml_get_type_traits_cpu(in_type)->from_float(src, to, cols);
        }
    }

    teams & pool = split_teams();
    const int ng = pool.groups();
    static thread_local std::vector<counter> at;
    if ((int) at.size() != ng) at = std::vector<counter>((size_t) ng);
    for (counter & c : at) c.next.store(0);
    counter * counters = at.data();
    const uint8_t * in = inputs.data();
    const int64_t converted_ns = stats_on ? since_ns(started) : 0;
    const auto called = std::chrono::steady_clock::now();
    std::atomic<int64_t> latest{0}, last{0};
    const int64_t at_a_time = portion(rows / ng, pool.per());
    const std::function<void(int, int)> job = [&, counters, in](int g, int) {
        const int64_t began_ns = stats_on ? since_ns(called) : 0;
        struct note {
            int64_t began;
            std::chrono::steady_clock::time_point from, called;
            std::atomic<int64_t> & latest, & last;
            ~note() {
                if (!stats_on) return;
                stats.start_ns.fetch_add(began);
                stats.busy_ns.fetch_add(since_ns(from));
                stats.threads.fetch_add(1);
                int64_t seen = latest.load();
                while (began > seen && !latest.compare_exchange_weak(seen, began)) {
                }
                const int64_t ended = since_ns(called);
                seen = last.load();
                while (ended > seen && !last.compare_exchange_weak(seen, ended)) {
                }
            }
        } noted{began_ns, std::chrono::steady_clock::now(), called, latest, last};
        const int64_t first = rows * g / ng, n = rows * (g + 1) / ng - first;
        for (;;) {
            const int64_t r0 = counters[g].next.fetch_add(at_a_time), r1 = std::min(r0 + at_a_time, n);
            if (r0 >= n) break;
            for (int64_t t = 0; t < n_tok; t++) {
                const int32_t * picked = (const int32_t *) ((const char *) ids->data + t * ids->nb[1]);  // (a view: rows apart)
                for (int64_t u = 0; u < n_used; u++) {
                    float * d = (float *) ((char *) dst->data + t * dst->nb[2] + u * dst->nb[1]) + first;
                    if (u >= keep) {
                        memset(d + r0, 0, (size_t) (r1 - r0) * sizeof(float));
                        continue;
                    }
                    const uint8_t * w = (const uint8_t *) as->data + ((size_t) picked[u] * rows + first) * row_bytes;
                    const uint8_t * x = in + (size_t) (t * n_in + (n_in == 1 ? 0 : u)) * in_bytes;
                    for (int64_t r = r0; r < r1; r++) {
                        traits->vec_dot((int) cols, d + r, 0, w + (size_t) r * row_bytes, 0, x, 0, 1);
                    }
                }
            }
        }
    };
    pool.run(job);
    split_spent_ns.fetch_add(std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - started).count(),
                             std::memory_order_relaxed);
    if (stats_on) {
        stats.wall_ns.fetch_add(since_ns(started));
        stats.convert_ns.fetch_add(converted_ns);
        stats.late_ns.fetch_add(latest.load());
        stats.last_ns.fetch_add(last.load());
        if (stats.calls.fetch_add(1) % 3000 == 2999) print_stats();
    }
}

ggml_tensor * split_mul_mat_id(ggml_context * ctx, ggml_tensor * as, ggml_tensor * b, ggml_tensor * ids, bool may_skip) {
    GGML_ASSERT(b->ne[2] == ids->ne[1] && b->type == GGML_TYPE_F32);
    GGML_ASSERT(b->ne[1] == 1 || b->ne[1] == ids->ne[0]);
    ggml_tensor * args[3] = { as, b, ids };
    static int allowed;  // (the operation only asks whether its userdata is set)
    return ggml_custom_4d(ctx, GGML_TYPE_F32, as->ne[1], ids->ne[0], ids->ne[1], 1, args, 3, split_mul_mat_id_op, 1,
                          may_skip ? &allowed : nullptr);
}

// ---- a layer with some experts on its device as well ----

static std::atomic<int64_t> hot_hits{0}, hot_misses{0};

void hot_counts(int64_t & hits, int64_t & misses) {
    hits = hot_hits.load(std::memory_order_relaxed);
    misses = hot_misses.load(std::memory_order_relaxed);
}

static void hot_slots_op(ggml_tensor * dst, int ith, int, void * userdata) {
    if (ith != 0) return;
    const std::vector<int32_t> & slot = *(const std::vector<int32_t> *) userdata;
    const int32_t * picked = (const int32_t *) dst->src[0]->data;
    int32_t * out = (int32_t *) dst->data;
    for (int64_t u = 0; u < dst->ne[0]; u++) out[u] = std::max(0, slot[(size_t) picked[u]]);
}

static void hot_mask_op(ggml_tensor * dst, int ith, int, void * userdata) {
    if (ith != 0) return;
    const std::vector<int32_t> & slot = *(const std::vector<int32_t> *) userdata;
    const int32_t * picked = (const int32_t *) dst->src[0]->data;
    float * out = (float *) dst->data;
    for (int64_t u = 0; u < dst->ne[1]; u++) out[u] = slot[(size_t) picked[u]] >= 0 ? 1.0f : 0.0f;
}

ggml_tensor * hot_slots(ggml_context * ctx, ggml_tensor * ids, const std::vector<int32_t> * slot) {
    GGML_ASSERT(ids->ne[1] == 1 && ids->type == GGML_TYPE_I32);
    ggml_tensor * args[1] = { ids };
    return ggml_custom_4d(ctx, GGML_TYPE_I32, ids->ne[0], 1, 1, 1, args, 1, hot_slots_op, 1, (void *) slot);
}

ggml_tensor * hot_mask(ggml_context * ctx, ggml_tensor * ids, const std::vector<int32_t> * slot) {
    GGML_ASSERT(ids->ne[1] == 1 && ids->type == GGML_TYPE_I32);
    ggml_tensor * args[1] = { ids };
    return ggml_custom_4d(ctx, GGML_TYPE_F32, 1, ids->ne[0], 1, 1, args, 1, hot_mask_op, 1, (void *) slot);
}

// x as ggml's dot product with a row of `type` wants it
static void dot_input(ggml_type type, const float * x, int64_t n, std::vector<uint8_t> & out) {
    const ggml_type in_type = ggml_get_type_traits_cpu(type)->vec_dot_type;
    out.resize(ggml_row_size(in_type, n));
    if (in_type == GGML_TYPE_F32) memcpy(out.data(), x, out.size());
    else ggml_get_type_traits_cpu(in_type)->from_float(x, out.data(), n);
}

static void expert_misses_op(ggml_tensor * dst, int ith, int, void * userdata) {
    if (ith != 0) return;
    const auto started = std::chrono::steady_clock::now();
    const std::vector<int32_t> & slot = *(const std::vector<int32_t> *) userdata;
    const ggml_tensor * up = dst->src[0], * gate = dst->src[1], * down = dst->src[2], * x = dst->src[3], * ids = dst->src[4],
                      * weights = dst->src[5];
    count_picks(down, ids);
    const int64_t n_embd = up->ne[0], n_ff = up->ne[1], n_used = ids->ne[0];
    const int32_t * picked = (const int32_t *) ids->data;
    const float * weight = (const float *) weights->data;
    float * out = (float *) dst->data;
    memset(out, 0, (size_t) n_embd * sizeof(float));

    static thread_local std::vector<int32_t> missed;  // the experts to compute, and their weights
    static thread_local std::vector<float> scale;
    missed.clear();
    scale.clear();
    for (int64_t u = 0; u < n_used; u++) {
        if (slot[(size_t) picked[u]] < 0) {
            missed.push_back(picked[u]);
            scale.push_back(weight[u]);
        }
    }
    const int64_t n_miss = (int64_t) missed.size();
    hot_hits.fetch_add(n_used - n_miss, std::memory_order_relaxed);
    hot_misses.fetch_add(n_miss, std::memory_order_relaxed);
    if (n_miss == 0) return;

    tune();
    teams & pool = split_teams();
    const int ng = pool.groups();
    static thread_local std::vector<counter> at;
    if ((int) at.size() != ng) at = std::vector<counter>((size_t) ng);
    counter * counters = at.data();
    const int32_t * which = missed.data();

    // silu(gate x) * up x of every missed expert
    static thread_local std::vector<uint8_t> x_up, x_gate;
    static thread_local std::vector<float> hidden;
    dot_input(up->type, (const float *) x->data, n_embd, x_up);
    dot_input(gate->type, (const float *) x->data, n_embd, x_gate);
    hidden.resize((size_t) (n_miss * n_ff));
    {
        const ggml_type_traits_cpu * t_up = ggml_get_type_traits_cpu(up->type), * t_gate = ggml_get_type_traits_cpu(gate->type);
        const size_t up_row = ggml_row_size(up->type, n_embd), gate_row = ggml_row_size(gate->type, n_embd);
        const uint8_t * in_up = x_up.data(), * in_gate = x_gate.data();
        float * h = hidden.data();
        for (int g = 0; g < ng; g++) counters[g].next.store(0);
        const int64_t at_a_time = portion(n_ff / ng, pool.per());
        const std::function<void(int, int)> job = [&, counters, which, in_up, in_gate, h](int g, int) {
            const int64_t first = n_ff * g / ng, n = n_ff * (g + 1) / ng - first;
            for (;;) {
                const int64_t r0 = counters[g].next.fetch_add(at_a_time), r1 = std::min(r0 + at_a_time, n);
                if (r0 >= n) break;
                for (int64_t k = 0; k < n_miss; k++) {
                    const uint8_t * wu = (const uint8_t *) up->data + ((size_t) which[k] * n_ff + first) * up_row;
                    const uint8_t * wg = (const uint8_t *) gate->data + ((size_t) which[k] * n_ff + first) * gate_row;
                    float * d = h + k * n_ff + first;
                    for (int64_t r = r0; r < r1; r++) {
                        float a = 0.0f, b = 0.0f;
                        t_up->vec_dot((int) n_embd, &a, 0, wu + (size_t) r * up_row, 0, in_up, 0, 1);
                        t_gate->vec_dot((int) n_embd, &b, 0, wg + (size_t) r * gate_row, 0, in_gate, 0, 1);
                        d[r] = b / (1.0f + expf(-b)) * a;
                    }
                }
            }
        };
        pool.run(job);
    }

    // through down, weighted and summed
    {
        const ggml_type_traits_cpu * t_down = ggml_get_type_traits_cpu(down->type);
        const size_t down_row = ggml_row_size(down->type, n_ff);
        const size_t in_bytes = ggml_row_size(t_down->vec_dot_type, n_ff);
        static thread_local std::vector<uint8_t> inputs, one;
        inputs.resize((size_t) n_miss * in_bytes);
        for (int64_t k = 0; k < n_miss; k++) {
            dot_input(down->type, hidden.data() + k * n_ff, n_ff, one);
            memcpy(inputs.data() + (size_t) k * in_bytes, one.data(), in_bytes);
        }
        const uint8_t * in = inputs.data();
        const float * w = scale.data();
        for (int g = 0; g < ng; g++) counters[g].next.store(0);
        const int64_t at_a_time = portion(n_embd / ng, pool.per());
        const std::function<void(int, int)> job = [&, counters, which, in, w, out](int g, int) {
            const int64_t first = n_embd * g / ng, n = n_embd * (g + 1) / ng - first;
            for (;;) {
                const int64_t r0 = counters[g].next.fetch_add(at_a_time), r1 = std::min(r0 + at_a_time, n);
                if (r0 >= n) break;
                for (int64_t k = 0; k < n_miss; k++) {
                    const uint8_t * wd = (const uint8_t *) down->data + ((size_t) which[k] * n_embd + first) * down_row;
                    for (int64_t r = r0; r < r1; r++) {
                        float a = 0.0f;
                        t_down->vec_dot((int) n_ff, &a, 0, wd + (size_t) r * down_row, 0, in + (size_t) k * in_bytes, 0, 1);
                        out[first + r] += w[k] * a;
                    }
                }
            }
        };
        pool.run(job);
    }
    split_spent_ns.fetch_add(std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - started).count(),
                             std::memory_order_relaxed);
}

ggml_tensor * expert_misses(ggml_context * ctx, ggml_tensor * up, ggml_tensor * gate, ggml_tensor * down, ggml_tensor * x,
                            ggml_tensor * ids, ggml_tensor * weights, const std::vector<int32_t> * slot) {
    GGML_ASSERT(ids->ne[1] == 1 && x->type == GGML_TYPE_F32 && ggml_nelements(x) == up->ne[0]);
    GGML_ASSERT(ggml_nelements(weights) == ids->ne[0] && down->ne[0] == up->ne[1] && down->ne[1] == up->ne[0]);
    ggml_tensor * args[6] = { up, gate, down, x, ids, weights };
    return ggml_custom_4d(ctx, GGML_TYPE_F32, up->ne[0], 1, 1, 1, args, 6, expert_misses_op, 1, (void *) slot);
}

} // namespace gpue
