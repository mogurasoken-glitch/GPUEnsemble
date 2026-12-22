// gpue-hc-mix-check: is the hyper-connection mix of qwen4exp computed right on a card, and how long does it take?
//
// Builds the mix alone, as the engine's graph has it (RMS_NORM, MUL, MUL_MAT, SCALE, SILU, MUL_MAT, gated
// DSV4_HC_PRE), with made-up weights of the real sizes, and runs it
//
//   - on the CPU,
//   - on each card with GPUE_CUDA_NO_HC_MIX=1 (ggml's single kernels, "old"),
//   - on each card without it ("new": the kernels of engine/patches/ggml-cuda-hc-mix-*.patch, if the ggml
//     this was built with has them; if not, the two runs give the same bits and the tool says so),
//   - on each card with only one of the patch's two kernels ("down": GPUE_CUDA_NO_HC_MIX=up, "up": =down),
//
// and compares each with the same sums computed here in double precision from the weights as stored
// (a Q8_0 weight is the number its 8 bits stand for). ggml's kernels round the activations before a Q8_0
// matrix (and, on the CPU, before a BF16 one); the patch's kernels do not, so "new" is expected nearer to
// the exact numbers than "old" with Q8_0 weights, and equal to rounding with float weights.
//
// The graph holds --layers mixes of the same input, each with weights of its own, as a model's layers have
// (one mix alone would find its weights in the card's cache every time). The time printed is one mix's
// share of one run of the graph, the graph run again and again as a generated token's graph is. The "parts"
// line gives the same for the front of the mix alone: the norm (RMS_NORM, MUL), and the norm with the down
// half (MUL_MAT, SCALE, SILU).
//
// Every run takes a backend of its own: ggml's CUDA backend keeps the kernels it recorded for a graph under
// the address of the graph's first node, and would play the previous run's kernels again where the next
// graph lands on the same address.
//
// No model is needed.
//
//   gpue-hc-mix-check [--devices CUDA0,CUDA1] [--types f32,f16,bf16,q8_0] [--tokens 1,3] [--repeat 300]
//                     [--layers 8] [--embd 2048] [--streams 4] [--low 256] [--seed 1]
//
// Exit code 0: every "new" run that took place is within 1e-4 (relative) of the exact numbers.

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace {

std::vector<std::string> pieces(const std::string & text, char sep) {
    std::vector<std::string> out;
    size_t at = 0;
    while (at <= text.size()) {
        const size_t end = std::min(text.find(sep, at), text.size());
        if (end > at) out.push_back(text.substr(at, end - at));
        at = end + 1;
    }
    return out;
}

void put_env(const char * name, const char * value) {
#ifdef _WIN32
    _putenv_s(name, value ? value : "");  // (an empty value removes it)
#else
    if (value) setenv(name, value, 1); else unsetenv(name);
#endif
}

// the same numbers on every platform
struct rng {
    uint64_t s;
    explicit rng(uint64_t seed) : s(seed * 0x9E3779B97F4A7C15ull + 0x1234567ull) {}
    double uniform() {
        s ^= s << 13; s ^= s >> 7; s ^= s << 17;
        return (double) ((s >> 11) + 1) / 9007199254740994.0;
    }
    float normal() {
        const double u = uniform(), v = uniform();
        return (float) (std::sqrt(-2.0 * std::log(u)) * std::cos(6.283185307179586 * v));
    }
};

struct shape {
    int64_t n_embd = 2048, hc = 4, n_lo = 256;
    int64_t nt = 1;
    int64_t layers = 8;
    bool inject = true;
    int64_t n_in() const { return n_embd * hc; }
    int64_t n_out() const { return n_lo + (inject ? hc : 0); }
};

// a matrix as ggml stores it (rows of n_per_row values) and as the numbers its bits stand for
struct matrix {
    ggml_type type = GGML_TYPE_F32;
    int64_t rows = 0, n_per_row = 0;
    std::vector<uint8_t> stored;
    std::vector<float> value;
};

matrix make_matrix(ggml_type type, int64_t rows, int64_t n_per_row, float sigma, rng & r) {
    matrix m;
    m.type = type;
    m.rows = rows;
    m.n_per_row = n_per_row;
    std::vector<float> made((size_t) (rows * n_per_row));
    for (float & v : made) v = sigma * r.normal();
    m.stored.resize(ggml_row_size(type, n_per_row) * (size_t) rows);
    if (type == GGML_TYPE_F32) {
        memcpy(m.stored.data(), made.data(), m.stored.size());
    } else if (type == GGML_TYPE_F16) {
        ggml_fp32_to_fp16_row(made.data(), (ggml_fp16_t *) m.stored.data(), (int64_t) made.size());
    } else if (type == GGML_TYPE_BF16) {
        ggml_fp32_to_bf16_row(made.data(), (ggml_bf16_t *) m.stored.data(), (int64_t) made.size());
    } else {
        ggml_quantize_chunk(type, made.data(), m.stored.data(), 0, rows, n_per_row, nullptr);
    }
    m.value.resize(made.size());
    if (type == GGML_TYPE_F32) {
        m.value = made;
    } else {
        ggml_get_type_traits(type)->to_float(m.stored.data(), m.value.data(), (int64_t) m.value.size());
    }
    return m;
}

struct inputs {
    shape sh;
    std::vector<float> x;       // [n_embd, hc, nt]
    std::vector<float> w_norm;  // [n_embd, hc]
    std::vector<matrix> down, up;  // one of each for every layer
    float eps = 1e-6f;
};

struct outputs {
    std::vector<float> cur;     // [n_embd, nt] of every layer, one after the other
    std::vector<float> inject;  // [hc, nt] of every layer, empty without the inject rows
    double us = 0.0;            // one mix's share of one run of the graph, microseconds (0: not timed)
    bool ok = false;
};

// the mixes in double precision
outputs exact(const inputs & in) {
    const shape & sh = in.sh;
    outputs out;
    out.cur.resize((size_t) (sh.layers * sh.n_embd * sh.nt));
    if (sh.inject) out.inject.resize((size_t) (sh.layers * sh.hc * sh.nt));
    std::vector<double> xn((size_t) sh.n_in()), both((size_t) sh.n_out()), act((size_t) sh.n_lo);
    for (int64_t t = 0; t < sh.nt; t++) {
        const float * x = in.x.data() + t * sh.n_in();
        for (int64_t c = 0; c < sh.hc; c++) {
            double sq = 0.0;
            for (int64_t e = 0; e < sh.n_embd; e++) sq += (double) x[e + c * sh.n_embd] * x[e + c * sh.n_embd];
            const double scale = 1.0 / std::sqrt(sq / (double) sh.n_embd + (double) in.eps);
            for (int64_t e = 0; e < sh.n_embd; e++) {
                xn[(size_t) (e + c * sh.n_embd)] = (double) x[e + c * sh.n_embd] * scale * (double) in.w_norm[(size_t) (e + c * sh.n_embd)];
            }
        }
        for (int64_t l = 0; l < sh.layers; l++) {
            const matrix & down = in.down[(size_t) l];
            const matrix & up   = in.up[(size_t) l];
            for (int64_t r = 0; r < sh.n_out(); r++) {
                const float * w = down.value.data() + r * sh.n_in();
                double sum = 0.0;
                for (int64_t j = 0; j < sh.n_in(); j++) sum += (double) w[j] * xn[(size_t) j];
                both[(size_t) r] = sum / (double) sh.hc;
            }
            for (int64_t r = 0; r < sh.n_lo; r++) act[(size_t) r] = both[(size_t) r] / (1.0 + std::exp(-both[(size_t) r]));
            float * cur = out.cur.data() + (l * sh.nt + t) * sh.n_embd;
            for (int64_t e = 0; e < sh.n_embd; e++) {
                double acc = 0.0;
                for (int64_t c = 0; c < sh.hc; c++) {
                    const float * w = up.value.data() + (e + c * sh.n_embd) * sh.n_lo;
                    double gate = 0.0;
                    for (int64_t j = 0; j < sh.n_lo; j++) gate += (double) w[j] * act[(size_t) j];
                    acc += xn[(size_t) (e + c * sh.n_embd)] / (1.0 + std::exp(-gate));
                }
                cur[e] = (float) (acc / (double) sh.hc);
            }
            for (int64_t c = 0; c < (sh.inject ? sh.hc : 0); c++) {
                out.inject[(size_t) ((l * sh.nt + t) * sh.hc + c)] = (float) both[(size_t) (sh.n_lo + c)];
            }
        }
    }
    out.ok = true;
    return out;
}

enum part { PART_ALL = 0, PART_DOWN = 1, PART_NORM = 2 };

// the mixes as a ggml graph on one device (with the CPU behind it, as the engine has it); `dev` null: the CPU.
// A part of the mix is only timed (no numbers come back).
outputs run(ggml_backend_dev_t dev, ggml_backend_t cpu, const inputs & in, int repeat, part what = PART_ALL) {
    const shape & sh = in.sh;
    outputs out;
    ggml_backend_t device = dev ? ggml_backend_dev_init(dev, nullptr) : cpu;
    if (device == nullptr) {
        fprintf(stderr, "gpue-hc-mix-check: the device did not start\n");
        return out;
    }

    ggml_init_params wp = { ggml_tensor_overhead() * (size_t) (8 + 2 * sh.layers), nullptr, true };
    ggml_context * wctx = ggml_init(wp);
    ggml_tensor * x      = ggml_new_tensor_3d(wctx, GGML_TYPE_F32, sh.n_embd, sh.hc, sh.nt);
    ggml_tensor * w_norm = ggml_new_tensor_2d(wctx, GGML_TYPE_F32, sh.n_embd, sh.hc);
    std::vector<ggml_tensor *> w_down, w_up;
    for (int64_t l = 0; l < sh.layers; l++) {
        w_down.push_back(ggml_new_tensor_2d(wctx, in.down[(size_t) l].type, sh.n_in(), sh.n_out()));
        w_up.push_back(ggml_new_tensor_2d(wctx, in.up[(size_t) l].type, sh.n_lo, sh.n_in()));
    }
    ggml_backend_buffer_t wbuf = ggml_backend_alloc_ctx_tensors(wctx, device);
    if (wbuf == nullptr) {
        fprintf(stderr, "gpue-hc-mix-check: no room for the weights\n");
        ggml_free(wctx);
        if (dev) ggml_backend_free(device);
        return out;
    }
    ggml_backend_tensor_set(x, in.x.data(), 0, ggml_nbytes(x));
    ggml_backend_tensor_set(w_norm, in.w_norm.data(), 0, ggml_nbytes(w_norm));
    for (int64_t l = 0; l < sh.layers; l++) {
        ggml_backend_tensor_set(w_down[(size_t) l], in.down[(size_t) l].stored.data(), 0, ggml_nbytes(w_down[(size_t) l]));
        ggml_backend_tensor_set(w_up[(size_t) l], in.up[(size_t) l].stored.data(), 0, ggml_nbytes(w_up[(size_t) l]));
    }

    const size_t max_nodes = (size_t) (32 * sh.layers + 32);
    ggml_init_params gp = { ggml_tensor_overhead() * max_nodes + ggml_graph_overhead_custom(max_nodes, false), nullptr, true };
    ggml_context * ctx = ggml_init(gp);
    ggml_cgraph * gf = ggml_new_graph_custom(ctx, max_nodes, false);
    std::vector<ggml_tensor *> curs, injects;
    for (int64_t l = 0; l < sh.layers; l++) {
        // (the same calls in the same order as hc_mix in engine/src/forward.cpp)
        ggml_tensor * xn = ggml_mul(ctx, ggml_rms_norm(ctx, x, in.eps), w_norm);
        if (what == PART_NORM) {
            ggml_set_output(xn);
            ggml_build_forward_expand(gf, xn);
            continue;
        }
        xn = ggml_reshape_2d(ctx, xn, sh.n_in(), sh.nt);
        ggml_tensor * lo = nullptr, * inject = nullptr;
        if (sh.inject) {
            ggml_tensor * both = ggml_scale(ctx, ggml_mul_mat(ctx, w_down[(size_t) l], xn), 1.0f / (float) sh.hc);
            lo     = ggml_view_2d(ctx, both, sh.n_lo, sh.nt, both->nb[1], 0);
            inject = ggml_view_2d(ctx, both, sh.hc, sh.nt, both->nb[1], ggml_row_size(both->type, sh.n_lo));
        } else {
            lo = ggml_scale(ctx, ggml_mul_mat(ctx, w_down[(size_t) l], xn), 1.0f / (float) sh.hc);
        }
        ggml_tensor * act = ggml_silu(ctx, lo);
        if (what == PART_DOWN) {
            ggml_set_output(act);
            ggml_build_forward_expand(gf, act);
            if (inject != nullptr) {
                ggml_tensor * inject_out = ggml_cont(ctx, inject);
                ggml_set_output(inject_out);
                ggml_build_forward_expand(gf, inject_out);
            }
            continue;
        }
        ggml_tensor * gate = ggml_mul_mat(ctx, w_up[(size_t) l], act);
        ggml_tensor * cur = ggml_dsv4_hc_pre_gated(ctx, ggml_reshape_3d(ctx, xn, sh.n_embd, sh.hc, sh.nt),
                ggml_reshape_3d(ctx, gate, sh.n_embd, sh.hc, sh.nt), 1.0f / (float) sh.hc);
        ggml_set_output(cur);
        ggml_build_forward_expand(gf, cur);
        curs.push_back(cur);
        if (inject != nullptr) {
            ggml_tensor * inject_out = ggml_cont(ctx, inject);
            ggml_set_output(inject_out);
            ggml_build_forward_expand(gf, inject_out);
            injects.push_back(inject_out);
        }
    }

    ggml_backend_t backends[2] = { device, cpu };
    const int n_backends = device == cpu ? 1 : 2;
    ggml_backend_sched_t sched = ggml_backend_sched_new(backends, nullptr, n_backends, max_nodes, false, false);
    if (ggml_backend_sched_alloc_graph(sched, gf) && ggml_backend_sched_graph_compute(sched, gf) == GGML_STATUS_SUCCESS) {
        if (what == PART_ALL) {
            out.cur.resize((size_t) (sh.layers * sh.n_embd * sh.nt));
            if (sh.inject) out.inject.resize((size_t) (sh.layers * sh.hc * sh.nt));
        }
        for (int64_t l = 0; l < (what == PART_ALL ? sh.layers : 0); l++) {
            ggml_backend_tensor_get(curs[(size_t) l], out.cur.data() + l * sh.n_embd * sh.nt, 0, ggml_nbytes(curs[(size_t) l]));
            if (sh.inject) {
                ggml_backend_tensor_get(injects[(size_t) l], out.inject.data() + l * sh.hc * sh.nt, 0, ggml_nbytes(injects[(size_t) l]));
            }
        }
        out.ok = true;
        if (repeat > 0) {
            // the same graph again and again, as a generated token's graph is run: warm up for a fifth of a
            // second (a card that rested starts at a low clock), then time
            const auto w0 = std::chrono::steady_clock::now();
            for (int i = 0; i < 20 || std::chrono::steady_clock::now() - w0 < std::chrono::milliseconds(200); i++) {
                ggml_backend_sched_graph_compute(sched, gf);
                ggml_backend_sched_synchronize(sched);
            }
            const auto t0 = std::chrono::steady_clock::now();
            for (int i = 0; i < repeat; i++) ggml_backend_sched_graph_compute(sched, gf);
            ggml_backend_sched_synchronize(sched);
            const auto t1 = std::chrono::steady_clock::now();
            out.us = std::chrono::duration<double, std::micro>(t1 - t0).count() / (double) repeat / (double) sh.layers;
        }
    } else {
        fprintf(stderr, "gpue-hc-mix-check: the graph did not run\n");
    }
    ggml_backend_sched_free(sched);
    ggml_free(ctx);
    ggml_backend_buffer_free(wbuf);
    ggml_free(wctx);
    if (dev) ggml_backend_free(device);
    return out;
}

struct distance {
    double largest = 0.0;   // largest difference of one number
    double relative = 0.0;  // root of (sum of squared differences / sum of squares of b)
};

distance compare(const std::vector<float> & a, const std::vector<float> & b) {
    distance d;
    double num = 0.0, den = 0.0;
    for (size_t i = 0; i < a.size() && i < b.size(); i++) {
        const double diff = (double) a[i] - (double) b[i];
        d.largest = std::max(d.largest, std::fabs(diff));
        num += diff * diff;
        den += (double) b[i] * (double) b[i];
    }
    d.relative = den > 0.0 ? std::sqrt(num / den) : 0.0;
    return d;
}

bool same_bits(const outputs & a, const outputs & b) {
    return a.cur.size() == b.cur.size() && a.inject.size() == b.inject.size() &&
           memcmp(a.cur.data(), b.cur.data(), a.cur.size() * sizeof(float)) == 0 &&
           (a.inject.empty() || memcmp(a.inject.data(), b.inject.data(), a.inject.size() * sizeof(float)) == 0);
}

void print_row(const char * device, const char * mode, const outputs & o, const outputs & ref) {
    if (!o.ok) {
        printf("  %-8s %-4s did not run\n", device, mode);
        return;
    }
    const distance c = compare(o.cur, ref.cur);
    const distance j = compare(o.inject, ref.inject);
    printf("  %-8s %-4s block input: largest %.3g relative %.3g", device, mode, c.largest, c.relative);
    if (!o.inject.empty()) printf("   inject: largest %.3g relative %.3g", j.largest, j.relative);
    if (o.us > 0.0) printf("   %.1f us a mix", o.us);
    printf("\n");
}

}  // namespace

int main(int argc, char ** argv) {
    std::string devices_arg, types_arg = "f32,f16,bf16,q8_0", tokens_arg = "1,3";
    int repeat = 300;
    uint64_t seed = 1;
    shape base;
    for (int i = 1; i < argc; i++) {
        const std::string a = argv[i];
        auto value = [&]() -> const char * {
            if (i + 1 >= argc) {
                fprintf(stderr, "gpue-hc-mix-check: %s needs a value\n", a.c_str());
                exit(2);
            }
            return argv[++i];
        };
        if (a == "--devices") devices_arg = value();
        else if (a == "--types") types_arg = value();
        else if (a == "--tokens") tokens_arg = value();
        else if (a == "--repeat") repeat = atoi(value());
        else if (a == "--layers") base.layers = atoll(value());
        else if (a == "--embd") base.n_embd = atoll(value());
        else if (a == "--streams") base.hc = atoll(value());
        else if (a == "--low") base.n_lo = atoll(value());
        else if (a == "--seed") seed = (uint64_t) atoll(value());
        else {
            fprintf(stderr, "usage: gpue-hc-mix-check [--devices CUDA0,CUDA1] [--types f32,f16,bf16,q8_0] [--tokens 1,3] [--repeat 300]\n"
                            "                         [--layers 8] [--embd 2048] [--streams 4] [--low 256] [--seed 1]\n");
            return 2;
        }
    }
    if (base.n_embd % 32 != 0 || base.n_lo % 32 != 0 || base.hc < 1 || base.layers < 1) {
        fprintf(stderr, "gpue-hc-mix-check: --embd and --low must be multiples of 32\n");
        return 2;
    }

    ggml_backend_load_all();
    ggml_backend_t cpu = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
    if (cpu == nullptr) {
        fprintf(stderr, "gpue-hc-mix-check: no CPU backend\n");
        return 1;
    }
    std::vector<std::string> names;
    std::vector<ggml_backend_dev_t> cards;
    if (devices_arg.empty()) {
        for (size_t d = 0; d < ggml_backend_dev_count(); d++) {
            ggml_backend_dev_t dev = ggml_backend_dev_get(d);
            if (ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_GPU) names.push_back(ggml_backend_dev_name(dev));
        }
    } else {
        names = pieces(devices_arg, ',');
    }
    for (const std::string & name : names) {
        ggml_backend_dev_t dev = ggml_backend_dev_by_name(name.c_str());
        if (dev == nullptr) {
            fprintf(stderr, "gpue-hc-mix-check: no device %s\n", name.c_str());
            return 1;
        }
        cards.push_back(dev);
    }

    int failed = 0, new_runs = 0;
    for (const std::string & type_name : pieces(types_arg, ',')) {
        ggml_type type;
        if (type_name == "f32") type = GGML_TYPE_F32;
        else if (type_name == "f16") type = GGML_TYPE_F16;
        else if (type_name == "bf16") type = GGML_TYPE_BF16;
        else if (type_name == "q8_0") type = GGML_TYPE_Q8_0;
        else {
            fprintf(stderr, "gpue-hc-mix-check: unknown type %s\n", type_name.c_str());
            return 2;
        }
        for (const std::string & nt_text : pieces(tokens_arg, ',')) {
            for (int with_inject = 1; with_inject >= 0; with_inject--) {
                inputs in;
                in.sh = base;
                in.sh.nt = atoll(nt_text.c_str());
                in.sh.inject = with_inject != 0;
                if (in.sh.nt < 1) continue;
                rng r(seed + 1000 * (uint64_t) type + 10 * (uint64_t) in.sh.nt + (uint64_t) with_inject);
                in.x.resize((size_t) (in.sh.n_in() * in.sh.nt));
                for (int64_t t = 0; t < in.sh.nt; t++) {
                    for (int64_t c = 0; c < in.sh.hc; c++) {
                        const float size = 0.5f + 1.5f * (float) r.uniform();  // (the streams differ in size)
                        for (int64_t e = 0; e < in.sh.n_embd; e++) in.x[(size_t) (e + c * in.sh.n_embd + t * in.sh.n_in())] = size * r.normal();
                    }
                }
                in.w_norm.resize((size_t) in.sh.n_in());
                for (float & v : in.w_norm) v = 1.0f + 0.2f * r.normal();
                for (int64_t l = 0; l < in.sh.layers; l++) {
                    in.down.push_back(make_matrix(type, in.sh.n_out(), in.sh.n_in(), 4.0f / std::sqrt((float) in.sh.n_in()), r));
                    in.up.push_back(make_matrix(type, in.sh.n_in(), in.sh.n_lo, 2.0f / std::sqrt((float) in.sh.n_lo), r));
                }

                printf("%s weights, %lld token(s), %s (differences from the exact numbers)\n", type_name.c_str(), (long long) in.sh.nt,
                        in.sh.inject ? "with inject rows" : "without inject rows");
                const outputs ref = exact(in);
                put_env("GPUE_CUDA_NO_HC_MIX", nullptr);
                const outputs on_cpu = run(nullptr, cpu, in, 0);
                print_row("CPU", "", on_cpu, ref);
                // the front of the mix alone
                auto print_parts = [&](size_t d, const outputs & old_run, const outputs & new_run) {
                    if (repeat <= 0) return;
                    put_env("GPUE_CUDA_NO_HC_MIX", nullptr);
                    const double norm = run(cards[d], cpu, in, repeat, PART_NORM).us;
                    const double down_new = run(cards[d], cpu, in, repeat, PART_DOWN).us;
                    put_env("GPUE_CUDA_NO_HC_MIX", "1");
                    const double down_old = run(cards[d], cpu, in, repeat, PART_DOWN).us;
                    put_env("GPUE_CUDA_NO_HC_MIX", nullptr);
                    printf("  %-8s parts, us a mix: norm %.1f, norm and down old %.1f new %.1f, all old %.1f new %.1f\n",
                            names[d].c_str(), norm, down_old, down_new, old_run.us, new_run.us);
                };
                for (size_t d = 0; d < cards.size(); d++) {
                    put_env("GPUE_CUDA_NO_HC_MIX", "1");
                    const outputs old_run = run(cards[d], cpu, in, repeat);
                    put_env("GPUE_CUDA_NO_HC_MIX", nullptr);
                    const outputs new_run = run(cards[d], cpu, in, repeat);
                    print_row(names[d].c_str(), "old", old_run, ref);
                    if (old_run.ok && new_run.ok && same_bits(old_run, new_run)) {
                        printf("  %-8s new  the same bits as old: the patch's kernels did not run here", names[d].c_str());
                        if (new_run.us > 0.0) printf("   %.1f us a mix", new_run.us);
                        printf("\n");
                        print_parts(d, old_run, new_run);
                        continue;
                    }
                    print_row(names[d].c_str(), "new", new_run, ref);
                    // one of the two kernels at a time, for their times
                    put_env("GPUE_CUDA_NO_HC_MIX", "up");
                    print_row(names[d].c_str(), "down", run(cards[d], cpu, in, repeat), ref);
                    put_env("GPUE_CUDA_NO_HC_MIX", "down");
                    print_row(names[d].c_str(), "up", run(cards[d], cpu, in, repeat), ref);
                    put_env("GPUE_CUDA_NO_HC_MIX", nullptr);
                    print_parts(d, old_run, new_run);
                    if (new_run.ok) {
                        new_runs++;
                        const bool good = compare(new_run.cur, ref.cur).relative <= 1e-4 &&
                                          (new_run.inject.empty() || compare(new_run.inject, ref.inject).relative <= 1e-4);
                        if (!good) {
                            failed++;
                            printf("  %-8s new  NOT within 1e-4 of the exact numbers\n", names[d].c_str());
                        }
                    } else {
                        failed++;
                    }
                }
                fflush(stdout);
            }
        }
    }
    printf("\nverdict: %s (%d run(s) of the patch's kernels, %d outside 1e-4)\n",
            failed ? "FAIL" : (new_runs ? "PASS" : "NOT RUN"), new_runs, failed);

    ggml_backend_free(cpu);
    return failed ? 1 : 0;
}
