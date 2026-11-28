// (a) how much pinned host memory Windows gives: cudaMallocHost and cudaHostRegister of 1/4/8/16 GiB, and H2D GB/s from it
// (b) does an H2D upload overlap a running kernel (separate streams)? Measures copy alone, kernel alone, both together.
// (c) H2D GB/s for the per-tensor sizes of op offload (64..1024 MiB chunks from a large pinned buffer, both cards at once).
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <thread>
#include <vector>
#include <cuda_runtime.h>
#define CK(x) do { cudaError_t e = (x); if (e != cudaSuccess) { printf("CUDA error %s at %s:%d\n", cudaGetErrorString(e), __FILE__, __LINE__); exit(1); } } while (0)
static const size_t MiB = 1 << 20, GiB = 1ull << 30;
static double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

__global__ void burn(float *x, int n, int iters) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float v = x[i];
    for (int k = 0; k < iters; k++) v = v * 1.000001f + 0.5f;
    x[i] = v;
}

static double h2d(int dev, const void *host, size_t bytes, size_t chunk) {
    CK(cudaSetDevice(dev));
    void *d; CK(cudaMalloc(&d, chunk));
    cudaStream_t s; CK(cudaStreamCreate(&s));
    CK(cudaMemcpyAsync(d, host, chunk, cudaMemcpyHostToDevice, s)); CK(cudaStreamSynchronize(s));
    double t0 = now();
    for (size_t off = 0; off + chunk <= bytes; off += chunk)
        CK(cudaMemcpyAsync(d, (const char *)host + off, chunk, cudaMemcpyHostToDevice, s));
    CK(cudaStreamSynchronize(s));
    double t = now() - t0;
    CK(cudaFree(d)); CK(cudaStreamDestroy(s));
    return (double)(bytes / chunk * chunk) / t / 1e9;
}

int main(int argc, char **argv) {
    int n; CK(cudaGetDeviceCount(&n));
    printf("== (a) pinned host memory limits\n");
    size_t sizes[] = {1 * GiB, 4 * GiB, 8 * GiB, 16 * GiB};
    for (size_t s : sizes) {
        void *p = nullptr;
        double t0 = now();
        cudaError_t e = cudaMallocHost(&p, s);
        double ta = now() - t0;
        if (e == cudaSuccess) {
            memset(p, 1, s);
            printf("cudaMallocHost %2zu GiB: ok (%.2f s); H2D 256 MiB chunks: dev0 %.2f GB/s, dev1 %.2f GB/s\n", s / GiB, ta,
                   h2d(0, p, s < 4 * GiB ? s : 4 * GiB, 256 * MiB), n > 1 ? h2d(1, p, s < 4 * GiB ? s : 4 * GiB, 256 * MiB) : 0.0);
            CK(cudaFreeHost(p));
        } else { printf("cudaMallocHost %2zu GiB: FAILED %s (%.2f s)\n", s / GiB, cudaGetErrorString(e), ta); cudaGetLastError(); }
        void *q = malloc(s);
        if (!q) { printf("malloc %zu GiB failed\n", s / GiB); continue; }
        memset(q, 1, s);
        t0 = now();
        e = cudaHostRegister(q, s, cudaHostRegisterDefault);
        ta = now() - t0;
        if (e == cudaSuccess) {
            printf("cudaHostRegister %2zu GiB: ok (%.2f s); H2D 256 MiB chunks: dev0 %.2f GB/s\n", s / GiB, ta, h2d(0, q, s < 4 * GiB ? s : 4 * GiB, 256 * MiB));
            CK(cudaHostUnregister(q));
        } else { printf("cudaHostRegister %2zu GiB: FAILED %s (%.2f s)\n", s / GiB, cudaGetErrorString(e), ta); cudaGetLastError(); }
        free(q);
    }

    printf("== (b) upload overlapping compute (pinned 2 GiB, 256 MiB chunks)\n");
    size_t bytes = 2 * GiB, chunk = 256 * MiB;
    void *pin; CK(cudaMallocHost(&pin, bytes)); memset(pin, 1, bytes);
    for (int dev = 0; dev < n; dev++) {
        CK(cudaSetDevice(dev));
        int N = 1 << 24; float *x; CK(cudaMalloc(&x, N * sizeof(float))); CK(cudaMemset(x, 0, N * sizeof(float)));
        void *d; CK(cudaMalloc(&d, chunk));
        cudaStream_t sc, sk; CK(cudaStreamCreateWithFlags(&sc, cudaStreamNonBlocking)); CK(cudaStreamCreateWithFlags(&sk, cudaStreamNonBlocking));
        int iters = 4000;
        burn<<<N / 256, 256, 0, sk>>>(x, N, 10); CK(cudaStreamSynchronize(sk));
        double t0 = now(); burn<<<N / 256, 256, 0, sk>>>(x, N, iters); CK(cudaStreamSynchronize(sk)); double tk = now() - t0;
        // scale kernel to ~1 s
        iters = (int)(iters * 1.0 / tk); if (iters < 1) iters = 1;
        t0 = now(); burn<<<N / 256, 256, 0, sk>>>(x, N, iters); CK(cudaStreamSynchronize(sk)); tk = now() - t0;
        t0 = now();
        for (size_t off = 0; off < bytes; off += chunk) CK(cudaMemcpyAsync(d, (char *)pin + off, chunk, cudaMemcpyHostToDevice, sc));
        CK(cudaStreamSynchronize(sc)); double tc = now() - t0;
        t0 = now();
        burn<<<N / 256, 256, 0, sk>>>(x, N, iters);
        for (size_t off = 0; off < bytes; off += chunk) CK(cudaMemcpyAsync(d, (char *)pin + off, chunk, cudaMemcpyHostToDevice, sc));
        CK(cudaStreamSynchronize(sc)); double tcb = now() - t0;
        CK(cudaStreamSynchronize(sk)); double tb = now() - t0;
        printf("dev %d: kernel alone %.3f s, 2 GiB copy alone %.3f s (%.2f GB/s), together: copy done %.3f s (%.2f GB/s), all done %.3f s (serial would be %.3f)\n",
               dev, tk, tc, bytes / tc / 1e9, tcb, bytes / tcb / 1e9, tb, tk + tc);
        CK(cudaFree(x)); CK(cudaFree(d)); CK(cudaStreamDestroy(sc)); CK(cudaStreamDestroy(sk));
    }

    printf("== (c) H2D by chunk size, pinned 2 GiB source, each card alone and both at once\n");
    size_t chunks[] = {16 * MiB, 64 * MiB, 256 * MiB, 1024 * MiB};
    void *pin2; CK(cudaMallocHost(&pin2, bytes)); memset(pin2, 2, bytes);
    for (size_t c : chunks) {
        double a0 = h2d(0, pin, bytes, c), a1 = n > 1 ? h2d(1, pin, bytes, c) : 0;
        double r[2] = {0, 0};
        std::thread t1([&] { r[0] = h2d(0, pin, bytes, c); });
        std::thread t2([&] { if (n > 1) r[1] = h2d(1, pin2, bytes, c); });
        t1.join(); t2.join();
        printf("chunk %4zu MiB: dev0 %.2f, dev1 %.2f GB/s alone; together %.2f + %.2f = %.2f GB/s\n", c / MiB, a0, a1, r[0], r[1], r[0] + r[1]);
    }
    // pageable source for comparison
    void *pg = malloc(bytes); memset(pg, 3, bytes);
    printf("pageable 2 GiB, 256 MiB chunks: dev0 %.2f, dev1 %.2f GB/s\n", h2d(0, pg, bytes, 256 * MiB), n > 1 ? h2d(1, pg, bytes, 256 * MiB) : 0.0);
    return 0;
}
