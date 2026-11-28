// gpue-kick: an experiment. Does a small load now and then keep a card's clocks up while another
// program (llama-server) generates tokens on it?
//
// A card that works in short bursts falls to a low clock on the development PC (the one with the
// display most of all), and tokens are then generated 15-20 % slower. The engine sets a small kernel to
// work on such a card for a moment every few seconds (GPUE_AWAKE with GPUE_KICK_EVERY_MS); llama.cpp has
// nothing like it. This tool does the same from a process of its own, so that the effect can be
// measured beside an unchanged llama-server:
//
//   gpue-kick --device CUDA0 [--work-ms 300] [--every-ms 3000] [--size 512] [--seconds 0]
//
// It multiplies a size x size matrix by itself again and again for work-ms, then rests until every-ms
// have passed since the start of the work, and repeats: until --seconds have passed (0: until it is
// stopped). It needs about size*size*8 bytes on the card plus the backend's own context. Ctrl+C stops it.

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"

#include <atomic>
#include <chrono>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <thread>
#include <vector>

namespace {

std::atomic<bool> stop{false};

void on_signal(int) { stop.store(true); }

int64_t now_ms() {
    return std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

}  // namespace

int main(int argc, char ** argv) {
    std::string device;
    int work_ms = 300, every_ms = 3000, size = 512, seconds = 0;
    for (int i = 1; i < argc; i++) {
        const std::string a = argv[i];
        auto value = [&]() -> const char * {
            if (i + 1 >= argc) {
                fprintf(stderr, "gpue-kick: %s needs a value\n", a.c_str());
                exit(2);
            }
            return argv[++i];
        };
        if (a == "--device") device = value();
        else if (a == "--work-ms") work_ms = atoi(value());
        else if (a == "--every-ms") every_ms = atoi(value());
        else if (a == "--size") size = atoi(value());
        else if (a == "--seconds") seconds = atoi(value());
        else {
            fprintf(stderr, "usage: gpue-kick --device NAME [--work-ms 300] [--every-ms 3000] [--size 512] [--seconds 0]\n");
            return 2;
        }
    }
    if (work_ms < 1 || every_ms < work_ms || size < 16) {
        fprintf(stderr, "gpue-kick: need --work-ms >= 1, --every-ms >= --work-ms, --size >= 16\n");
        return 2;
    }

    ggml_backend_load_all();
    ggml_backend_dev_t dev = device.empty() ? nullptr : ggml_backend_dev_by_name(device.c_str());
    if (dev == nullptr) {
        fprintf(stderr, "gpue-kick: no device %s; this build has:", device.empty() ? "given (--device)" : device.c_str());
        for (size_t d = 0; d < ggml_backend_dev_count(); d++) {
            fprintf(stderr, " %s", ggml_backend_dev_name(ggml_backend_dev_get(d)));
        }
        fprintf(stderr, "\n");
        return 2;
    }
    ggml_backend_t on = ggml_backend_dev_init(dev, nullptr);
    if (on == nullptr) {
        fprintf(stderr, "gpue-kick: cannot open %s\n", device.c_str());
        return 1;
    }

    // the same small graph as the engine's keep-awake kernel (share::keep_awake)
    ggml_init_params ip = { ggml_tensor_overhead() * 8 + ggml_graph_overhead(), nullptr, /*.no_alloc =*/ true };
    ggml_context * ctx = ggml_init(ip);
    ggml_tensor * a = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, size, size);
    ggml_set_input(a);
    ggml_tensor * b = ggml_mul_mat(ctx, a, a);
    ggml_set_output(b);
    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, b);
    ggml_gallocr_t galloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(on));
    if (!ggml_gallocr_alloc_graph(galloc, gf)) {
        fprintf(stderr, "gpue-kick: no memory for the kernel on %s\n", device.c_str());
        return 1;
    }
    const std::vector<float> zeros((size_t) size * size, 0.0f);
    ggml_backend_tensor_set(a, zeros.data(), 0, ggml_nbytes(a));

    signal(SIGINT, on_signal);
    signal(SIGTERM, on_signal);
#ifdef SIGBREAK
    signal(SIGBREAK, on_signal);
#endif
    fprintf(stderr, "gpue-kick: %s works %d ms every %d ms (a %d x %d product)\n", device.c_str(), work_ms, every_ms, size, size);

    const int64_t began = now_ms();
    int64_t rounds = 0, kernels = 0;
    while (!stop.load() && (seconds <= 0 || now_ms() - began < (int64_t) seconds * 1000)) {
        const int64_t start = now_ms();
        while (!stop.load() && now_ms() - start < work_ms) {
            ggml_backend_graph_compute(on, gf);
            ggml_backend_synchronize(on);
            kernels++;
        }
        rounds++;
        while (!stop.load() && now_ms() - start < every_ms) {
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
        }
    }
    fprintf(stderr, "gpue-kick: %lld rounds, %lld products in %.1f s\n", (long long) rounds, (long long) kernels,
            (now_ms() - began) / 1000.0);

    ggml_gallocr_free(galloc);
    ggml_free(ctx);
    ggml_backend_free(on);
    return 0;
}
