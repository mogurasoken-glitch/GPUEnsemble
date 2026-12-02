// The experts that stay in RAM, computed by both processors of a PC that has two (an experiment).
//
// ggml puts all the weights where the process starts, and the threads of the other processor then read
// memory that is far from them: on the development PC (two 8-core processors) 16 or 32 threads compute
// the experts no faster than 8, while each processor alone keeps its speed when the weights it reads lie
// in its own memory (README, experiments 56-58). So, when asked to (GPUE_SPLIT):
//
//   - the rows of every expert matrix are divided among the NUMA nodes. The matrices stay whole in the
//     address space; before the weights are read, a thread of each node writes one byte into every page
//     of its rows, which makes the system take those pages from that node's memory (split_touch);
//   - a generated token computes the experts with threads fixed to each node, each node its own rows
//     (split_mul_mat_id, in place of ggml_mul_mat_id). The numbers are the same bits as ggml's.
#pragma once

#include "ggml.h"

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <functional>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace gpue {

// "0-15;16-31" -> {{0..15}, {16..31}}
std::vector<std::vector<int>> parse_groups(const std::string & text);

// the logical processors of each NUMA node of this PC (empty when the system does not tell)
std::vector<std::vector<int>> numa_groups();

// `cpus` with one logical processor of every core first and the cores' second ones after them, so that
// a few threads fixed to the first entries each get a core of their own
std::vector<int> cores_first(const std::vector<int> & cpus);

// how many of `cpus` are a core's first logical processor (the cores among them)
int cores_among(const std::vector<int> & cpus);

// Threads fixed to their processors, `per` for each group. run(job) calls job(group, index) on every
// thread and returns when all are done. The calling thread is thread 0 of group 0 for the length of
// the call (it is fixed to that group's first processor meanwhile, and free again after): a caller that
// only waited would take a processor from a thread that works. A thread that has just worked looks for
// the next job for `spin_us` microseconds before it sleeps.
class teams {
public:
    teams(const std::vector<std::vector<int>> & groups, int per, int spin_us = 200);
    ~teams();
    teams(const teams &) = delete;
    teams & operator=(const teams &) = delete;

    void run(const std::function<void(int, int)> & job);
    int per() const { return per_; }
    int groups() const { return n_groups_; }

private:
    void work(int group, int index, int cpu);

    int per_, n_groups_, n_, spin_us_, first_cpu_;
    std::vector<std::thread> threads_;
    std::mutex m_;
    std::condition_variable cv_;
    std::atomic<uint64_t> gen_{0};
    std::atomic<int> left_{0};
    const std::function<void(int, int)> * job_ = nullptr;
    bool stop_ = false;
};

// GPUE_SPLIT: "auto" (the PC's NUMA nodes; nothing happens with fewer than two) or the groups of
// logical processors, "0-15;16-31". Empty: not asked for, or one node. GPUE_SPLIT_THREADS: threads a
// group (default: its cores). GPUE_SPLIT_SPIN_US: how long a thread looks for more work before it sleeps
// (default 20000: awake through an answer).
const std::vector<std::vector<int>> & split_groups();
bool split_on();

// Has each group write a byte into every page of its rows of `t` (an expert tensor [cols, rows, experts]
// whose memory nothing has written to yet).
void split_touch(ggml_tensor * t);

// ggml_mul_mat_id for one token, computed by the groups: as [cols, rows, experts], b [cols, 1 or
// n_used, 1], ids [n_used, 1] -> [rows, n_used, 1]. `as` must be weights in RAM.
ggml_tensor * split_mul_mat_id(ggml_context * ctx, ggml_tensor * as, ggml_tensor * b, ggml_tensor * ids);

// nanoseconds spent inside split_mul_mat_id's computation so far (the experts in RAM of generated tokens)
int64_t split_ns();

} // namespace gpue
