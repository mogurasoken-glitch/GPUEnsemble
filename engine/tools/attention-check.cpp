// gpue-attention-check: does one attention step give the same numbers on every device?
//
// Runs ggml's flash attention for one query over the keys of a cache, as a generated token does, on
// each device with the same inputs and compares the outputs. Two questions it answers by measurement:
//
//   1. Do the rows of the cache past the query (hidden by the mask) change the result? They must not.
//   2. Does the same step give the same bits on two cards of the same generation? The CUDA kernel
//      divides the keys among as many blocks as the card has room for, so the order of the sums, and
//      with 16-bit sums the rounding, can depend on the card.
//
// No model is needed. Shapes default to gpt-oss (64 query heads of 64, 8 key heads, window 128).
//
//   gpue-attention-check [--devices CUDA0,CUDA1] [--positions 4100,4286,...] [--head 64] [--heads 64]
//                        [--kv-heads 8] [--window 128]

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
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

// the same values on every platform: roughly normal, from a generator of our own
struct values {
    uint64_t s;
    explicit values(uint64_t seed) : s(0x9E3779B97F4A7C15ull * (seed + 1)) {}
    float next() {
        float sum = 0;
        for (int i = 0; i < 4; i++) {
            s ^= s << 13; s ^= s >> 7; s ^= s << 17;
            sum += (float) (s >> 40) / (float) (1 << 24);
        }
        return (sum - 2.0f) * 1.7320508f;  // four uniform values: mean 0, deviation 1
    }
};

struct inputs {
    std::vector<float>       q;     // [head, 1, heads]
    std::vector<ggml_fp16_t> k, v;  // [head * kv_heads, keys]
    std::vector<ggml_fp16_t> mask;  // [keys, 1]
};

// One attention step on `backend`: the keys and values are a view of a cache laid out as the engine's.
std::vector<float> run(ggml_backend_t backend, const inputs & in, int head, int heads, int kv_heads, int64_t keys) {
    ggml_init_params ip = { ggml_tensor_overhead() * 32 + ggml_graph_overhead(), nullptr, true };
    ggml_context * ctx = ggml_init(ip);
    ggml_tensor * q    = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, head, 1, heads);
    ggml_tensor * ck   = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, (int64_t) head * kv_heads, keys);
    ggml_tensor * cv   = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, (int64_t) head * kv_heads, keys);
    ggml_tensor * mask = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, keys, 1);
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
    if (buf == nullptr) {
        fprintf(stderr, "no memory for the inputs on %s\n", ggml_backend_name(backend));
        exit(1);
    }
    ggml_backend_tensor_set(q,    in.q.data(),    0, ggml_nbytes(q));
    ggml_backend_tensor_set(ck,   in.k.data(),    0, ggml_nbytes(ck));
    ggml_backend_tensor_set(cv,   in.v.data(),    0, ggml_nbytes(cv));
    ggml_backend_tensor_set(mask, in.mask.data(), 0, ggml_nbytes(mask));

    ggml_init_params gp = { ggml_tensor_overhead() * 32 + ggml_graph_overhead(), nullptr, true };
    ggml_context * gctx = ggml_init(gp);
    const size_t row = ggml_row_size(GGML_TYPE_F16, (int64_t) head * kv_heads);
    ggml_tensor * k = ggml_permute(gctx, ggml_view_3d(gctx, ck, head, kv_heads, keys, ggml_row_size(GGML_TYPE_F16, head), row, 0), 0, 2, 1, 3);
    ggml_tensor * v = ggml_permute(gctx, ggml_view_3d(gctx, cv, head, kv_heads, keys, ggml_row_size(GGML_TYPE_F16, head), row, 0), 0, 2, 1, 3);
    ggml_tensor * out = ggml_flash_attn_ext(gctx, q, k, v, mask, 1.0f / sqrtf((float) head), 0.0f, 0.0f);
    ggml_prec_set_acc(out, GGML_PREC_F32);
    ggml_cgraph * gf = ggml_new_graph(gctx);
    ggml_build_forward_expand(gf, out);
    ggml_gallocr_t alloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend));
    if (!ggml_gallocr_alloc_graph(alloc, gf) || ggml_backend_graph_compute(backend, gf) != GGML_STATUS_SUCCESS) {
        fprintf(stderr, "the attention step did not run on %s\n", ggml_backend_name(backend));
        exit(1);
    }
    std::vector<float> result(ggml_nelements(out));
    ggml_backend_tensor_get(out, result.data(), 0, ggml_nbytes(out));
    ggml_gallocr_free(alloc);
    ggml_free(gctx);
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    return result;
}

struct difference {
    bool   same_bits;
    double largest;   // of the absolute differences
    double relative;  // the same over the largest absolute value of the first
};

difference compare(const std::vector<float> & a, const std::vector<float> & b) {
    difference d = { memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0, 0, 0 };
    double top = 0;
    for (size_t i = 0; i < a.size(); i++) {
        d.largest = std::max(d.largest, (double) std::fabs(a[i] - b[i]));
        top = std::max(top, (double) std::fabs(a[i]));
    }
    d.relative = top > 0 ? d.largest / top : 0;
    return d;
}

} // namespace

int main(int argc, char ** argv) {
    std::string devices_arg, positions_arg = "4100,4160,4224,4286,4300,4352,4400,4608,6000,8000";
    int head = 64, heads = 64, kv_heads = 8, window = 128;
    for (int i = 1; i < argc; i++) {
        const std::string a = argv[i];
        const auto next = [&]() -> const char * {
            if (i + 1 >= argc) {
                fprintf(stderr, "%s needs a value\n", a.c_str());
                exit(2);
            }
            return argv[++i];
        };
        if (a == "--devices") devices_arg = next();
        else if (a == "--positions") positions_arg = next();
        else if (a == "--head") head = atoi(next());
        else if (a == "--heads") heads = atoi(next());
        else if (a == "--kv-heads") kv_heads = atoi(next());
        else if (a == "--window") window = atoi(next());
        else {
            fprintf(stderr, "usage: gpue-attention-check [--devices CUDA0,CUDA1] [--positions 4100,4286,...]\n"
                            "       [--head 64] [--heads 64] [--kv-heads 8] [--window 128]\n");
            return 2;
        }
    }
    ggml_backend_load_all();
    std::vector<ggml_backend_t> backends;
    std::vector<std::string> names;
    if (devices_arg.empty()) {
        for (size_t d = 0; d < ggml_backend_dev_count(); d++) {
            ggml_backend_dev_t dev = ggml_backend_dev_get(d);
            if (ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_GPU) {
                names.push_back(ggml_backend_dev_name(dev));
            }
        }
    } else {
        names = pieces(devices_arg, ',');
    }
    for (const std::string & name : names) {
        ggml_backend_dev_t dev = ggml_backend_dev_by_name(name.c_str());
        if (dev == nullptr) {
            fprintf(stderr, "no device %s\n", name.c_str());
            return 2;
        }
        backends.push_back(ggml_backend_dev_init(dev, nullptr));
    }
    if (backends.empty()) {
        fprintf(stderr, "no device to check (name some with --devices)\n");
        return 2;
    }
    printf("one query over the keys of a cache: %d query heads of %d, %d key heads; devices", heads, head, kv_heads);
    for (const std::string & name : names) printf(" %s", name.c_str());
    printf("\n");

    int rows_matter = 0, cards_differ = 0, cases = 0;
    for (const std::string & text : pieces(positions_arg, ',')) {
        const int64_t used = atoll(text.c_str());  // the query's own row is the last of these
        const int64_t keys = (used + 255) / 256 * 256;
        if (used <= 0) continue;
        for (int kind = 0; kind < 2; kind++) {  // every earlier key, or the last `window` of them
            const int64_t from = kind == 0 ? 0 : std::max<int64_t>(0, used - window);
            inputs in;
            values gen((uint64_t) used * 2 + kind);
            in.q.resize((size_t) head * heads);
            for (float & x : in.q) x = gen.next();
            in.k.resize((size_t) head * kv_heads * keys);
            in.v.resize(in.k.size());
            for (ggml_fp16_t & x : in.k) x = ggml_fp32_to_fp16(gen.next());
            for (ggml_fp16_t & x : in.v) x = ggml_fp32_to_fp16(gen.next());
            in.mask.assign((size_t) keys, ggml_fp32_to_fp16(-std::numeric_limits<float>::infinity()));
            for (int64_t i = from; i < used; i++) in.mask[i] = ggml_fp32_to_fp16(0.0f);
            // the same with zeros in the rows past the query
            inputs zeros = in;
            const size_t past = (size_t) head * kv_heads * used;
            std::fill(zeros.k.begin() + past, zeros.k.end(), ggml_fp32_to_fp16(0.0f));
            std::fill(zeros.v.begin() + past, zeros.v.end(), ggml_fp32_to_fp16(0.0f));

            std::vector<std::vector<float>> out;
            printf("%5lld rows used of %5lld, %s:", (long long) used, (long long) keys, kind == 0 ? "all keys   " : "last window");
            for (size_t d = 0; d < backends.size(); d++) {
                out.push_back(run(backends[d], in, head, heads, kv_heads, keys));
                const difference z = compare(out[d], run(backends[d], zeros, head, heads, kv_heads, keys));
                const difference again = compare(out[d], run(backends[d], in, head, heads, kv_heads, keys));
                if (!z.same_bits) rows_matter++;
                printf(" %s: rows past the query %s", names[d].c_str(), z.same_bits ? "do not matter" : "CHANGE THE RESULT");
                if (!z.same_bits) printf(" (by %.3g)", z.largest);
                if (!again.same_bits) printf(", NOT THE SAME TWICE (%.3g)", again.largest);
                printf(";");
            }
            for (size_t d = 1; d < backends.size(); d++) {
                const difference c = compare(out[0], out[d]);
                cases++;
                if (c.same_bits) {
                    printf(" %s = %s", names[0].c_str(), names[d].c_str());
                } else {
                    cards_differ++;
                    printf(" %s and %s differ by %.3g (%.3g of the largest value)", names[0].c_str(), names[d].c_str(), c.largest, c.relative);
                }
            }
            printf("\n");
        }
    }
    printf("summary: the rows past the query changed the result in %d runs; the devices differed in %d of %d comparisons\n",
           rows_matter, cards_differ, cases);
    for (ggml_backend_t b : backends) ggml_backend_free(b);
    return rows_matter > 0 ? 1 : 0;
}
