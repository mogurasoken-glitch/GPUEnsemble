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
    std::mutex m_, run_m_;
    std::condition_variable cv_;
    std::atomic<uint64_t> gen_{0};
    std::atomic<int> left_{0};
    const std::function<void(int, int)> * job_ = nullptr;
    bool stop_ = false;
};

// GPUE_SPLIT: "auto" (the PC's NUMA nodes; nothing happens with fewer than two) or the groups of
// logical processors, "0-15;16-31". Empty: not asked for, or one node. GPUE_SPLIT_THREADS: threads a
// group (default: its cores). GPUE_SPLIT_SPIN_US: how long a thread looks for more work before it sleeps
// (default 20000: awake through an answer). GPUE_SPLIT_ROWS: rows a thread takes at a time (default: by
// the size of the operation, split.cpp).
const std::vector<std::vector<int>> & split_groups();
bool split_on();

// Keeps the calling thread off the logical processors the groups' threads are fixed to (nothing happens
// without GPUE_SPLIT, or when they take every processor). For a thread of the engine that works all through
// an answer beside them: where the system put it on one of their processors, the thread fixed there waited
// for its turn with rows of an expert in hand, and the whole layer waited for it (experiment 105).
void split_keep_off();

// Whether the groups' threads are computing right now. The keep-awake thread rests then: its kernels on the
// card took time from them even from other processors (experiment 106: experts 11.8 ms a token with it,
// 6.8 without), and the card is only kept awake for the stretches in which it has work of its own.
bool split_busy();

// Has each group write a byte into every page of its rows of `t` (an expert tensor [cols, rows, experts]
// whose memory nothing has written to yet).
void split_touch(ggml_tensor * t);

// ggml_mul_mat_id for one token or a few, computed by the groups: as [cols, rows, experts], b [cols, 1 or
// n_used, n_tokens], ids [n_used, n_tokens] -> [rows, n_used, n_tokens]. `as` must be weights in RAM.
// `may_skip`: see split_tail_rank.
ggml_tensor * split_mul_mat_id(ggml_context * ctx, ggml_tensor * as, ggml_tensor * b, ggml_tensor * ids, bool may_skip = false);

// Leaving out the least of a token's experts in RAM (an experiment after Strata's "route tail skip"; off by
// default, because the text changes). The router's picks come ordered by weight. With rank R (2 to
// n_used; GPUE_TAIL_RANK=R, or set here), split_mul_mat_id leaves out the experts a token picked R-th or
// later where its caller allows it (`may_skip`: a layer whose experts have no biases): their part of the
// result is 0, which silu(gate x) * up x and the down matrix carry to the layer's sum as nothing. The other
// picks keep their weights (they are not scaled up to sum 1). 0: every picked expert is computed.
// Only what split_mul_mat_id computes is touched: generated tokens (and the few of a step with the draft
// block) in layers whose experts are in RAM, with GPUE_SPLIT on. Prompt chunks stay exact.
void split_tail_rank(int rank);
int  split_tail_rank();
// picks left out so far (counted once a layer and token: at its down matrix)
int64_t split_tail_skipped();

// For a layer that keeps some experts on its device as well (layer::hot_slot, given as `slot`: for every
// expert its place in the device's tables or -1), one generated token:
// hot_slots: ids [n_used, 1] -> the places of the picked experts [n_used, 1] (0 for one that is only in RAM);
// hot_mask: -> [1, n_used, 1], 1 for a picked expert in the tables and 0 for one only in RAM;
// expert_misses: the weighted sum of the picked experts that are only in RAM, computed by the groups:
// up, gate [n_embd, n_ff, experts], down [n_ff, n_embd, experts] in RAM, x [n_embd, 1, 1], ids [n_used, 1],
// weights [1, n_used, 1] -> [n_embd, 1] (silu(gate x) * up x through down, times the expert's weight).
ggml_tensor * hot_slots(ggml_context * ctx, ggml_tensor * ids, const std::vector<int32_t> * slot);
ggml_tensor * hot_mask(ggml_context * ctx, ggml_tensor * ids, const std::vector<int32_t> * slot);
ggml_tensor * expert_misses(ggml_context * ctx, ggml_tensor * up, ggml_tensor * gate, ggml_tensor * down, ggml_tensor * x,
                            ggml_tensor * ids, ggml_tensor * weights, const std::vector<int32_t> * slot);
// picked experts of generated tokens so far that were in a device's tables, and that were only in RAM
void hot_counts(int64_t & hits, int64_t & misses);

// nanoseconds spent inside split_mul_mat_id's computation so far (the experts in RAM of generated tokens)
int64_t split_ns();

} // namespace gpue
