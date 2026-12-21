// Squared distances for 8x8 digit vectors. Compile with nvcc or use g++ -x c++ for CPU tests.
#include <algorithm>
#include <cmath>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>
#ifdef __CUDACC__
#include <cuda_runtime.h>
#endif

constexpr int D = 64;
constexpr int T = 16;
using Floats = std::vector<float>;

Floats reference(const Floats &q, const Floats &db, int m, int n) {
    Floats out(m * n);
    for (int i = 0; i < m; ++i)
        for (int j = 0; j < n; ++j) {
            float sum = 0;
            for (int k = 0; k < D; ++k) {
                float diff = q[i * D + k] - db[j * D + k];
                sum += diff * diff;
            }
            out[i * n + j] = sum;
        }
    return out;
}

#ifdef __CUDACC__
#define CHECK(x) check((x), #x)
void check(cudaError_t status, const char *expr) {
    if (status != cudaSuccess)
        throw std::runtime_error(std::string(expr) + " failed: " + cudaGetErrorString(status));
}

__global__ void direct(const float *q, const float *db, float *out, int m, int n) {
    int i = blockIdx.y * T + threadIdx.y, j = blockIdx.x * T + threadIdx.x;
    if (i >= m || j >= n)
        return;
    float sum = 0;
    for (int k = 0; k < D; ++k) {
        float diff = q[i * D + k] - db[j * D + k];
        sum += diff * diff;
    }
    out[i * n + j] = sum;
}

template <int Padding>
__global__ void tiled(const float *q, const float *db, float *out, int m, int n) {
    __shared__ float queries[T][T];
    __shared__ float refs[T][T + Padding];
    int x = threadIdx.x, y = threadIdx.y;
    int i = blockIdx.y * T + y, j = blockIdx.x * T + x;
    int row = blockIdx.x * T + y;
    float sum = 0;
    // All lanes must reach both barriers even on partial tiles.
    for (int b = 0; b < D; b += T) {
        queries[y][x] = i < m ? q[i * D + b + x] : 0.0f;
        refs[y][x] = row < n ? db[row * D + b + x] : 0.0f;
        __syncthreads();
#pragma unroll
        for (int k = 0; k < T; ++k) {
            float diff = queries[y][k] - refs[x][k];
            sum += diff * diff;
        }
        __syncthreads();
    }
    if (i < m && j < n)
        out[i * n + j] = sum;
}

struct Buffer {
    float *p = nullptr;
    explicit Buffer(size_t count) { CHECK(cudaMalloc(&p, count * sizeof(float))); }
    ~Buffer() { cudaFree(p); }
    Buffer(const Buffer &) = delete;
    Buffer &operator=(const Buffer &) = delete;
};
struct Event {
    cudaEvent_t e;
    Event() { CHECK(cudaEventCreate(&e)); }
    ~Event() { cudaEventDestroy(e); }
    Event(const Event &) = delete;
    Event &operator=(const Event &) = delete;
};

Floats run(const Floats &q, const Floats &db, int m, int n, const Floats &expected, bool bench) {
    Buffer a(q.size()), b(db.size()), c(expected.size());
    CHECK(cudaMemcpy(a.p, q.data(), q.size() * sizeof(float), cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(b.p, db.data(), db.size() * sizeof(float), cudaMemcpyHostToDevice));
    dim3 threads(T, T), blocks((n + T - 1) / T, (m + T - 1) / T);
    Floats got(expected.size());
    auto launch = [&](int v) {
        if (v == 0)
            direct<<<blocks, threads>>>(a.p, b.p, c.p, m, n);
        if (v == 1)
            tiled<0><<<blocks, threads>>>(a.p, b.p, c.p, m, n);
        if (v == 2)
            tiled<1><<<blocks, threads>>>(a.p, b.p, c.p, m, n);
        CHECK(cudaGetLastError());
    };
    const char *names[] = {"direct", "tiled", "padded"};
    for (int v = 0; v < 3; ++v) {
        CHECK(cudaMemset(c.p, 0xff, got.size() * sizeof(float)));
        launch(v);
        CHECK(cudaMemcpy(got.data(), c.p, got.size() * sizeof(float), cudaMemcpyDeviceToHost));
        if (got != expected)
            throw std::runtime_error(std::string(names[v]) + " disagrees with CPU");
    }
    if (bench) {
        Event start, stop;
        Floats times[3];
        for (int i = 0; i < 5; ++i)
            for (int v = 0; v < 3; ++v)
                launch(v);
        CHECK(cudaDeviceSynchronize());
        constexpr int batch = 20;
        for (int r = 0; r < 21; ++r)
            for (int j = 0; j < 3; ++j) {
                int v = (r + j) % 3;
                CHECK(cudaEventRecord(start.e));
                for (int i = 0; i < batch; ++i)
                    launch(v);
                CHECK(cudaEventRecord(stop.e));
                CHECK(cudaEventSynchronize(stop.e));
                float ms;
                CHECK(cudaEventElapsedTime(&ms, start.e, stop.e));
                times[v].push_back(ms / batch);
            }
        for (auto &t : times)
            std::sort(t.begin(), t.end());
        for (int v = 0; v < 3; ++v) {
            auto &t = times[v];
            if (t[10] <= 0)
                throw std::runtime_error("Timing resolution too low");
            std::cout << names[v] << " median_ms=" << t[10] << " q1_ms=" << t[5]
                      << " q3_ms=" << t[15] << " direct_over_variant=" << times[0][10] / t[10]
                      << "\n";
        }
    }
    return got;
}
#endif

int main(int argc, char **argv) try {
    if (argc != 5)
        throw std::runtime_error("Usage: distances queries refs input.u8 output.f32");
    int m = std::stoi(argv[1]), n = std::stoi(argv[2]);
    if (m < 1 || m > 4096 || n < 1 || n > 8192)
        throw std::runtime_error("Invalid shape");
    std::ifstream in(argv[3], std::ios::binary);
    Floats q(m * D), db(n * D);
    for (auto *a : {&q, &db})
        for (float &x : *a) {
            int pixel = in.get();
            if (pixel < 0 || pixel > 16)
                throw std::runtime_error("Missing or invalid pixel");
            x = static_cast<float>(pixel);
        }
    if (in.peek() != EOF)
        throw std::runtime_error("Unexpected trailing input");
    Floats result = reference(q, db, m, n);
#ifdef __CUDACC__
    cudaDeviceProp device{};
    CHECK(cudaGetDeviceProperties(&device, 0));
    int driver = 0, runtime = 0;
    CHECK(cudaDriverGetVersion(&driver));
    CHECK(cudaRuntimeGetVersion(&runtime));
    std::cout << "device=" << device.name << " cc=" << device.major << "." << device.minor
              << " driver_api=" << driver << " runtime=" << runtime << "\n";
    result = run(q, db, m, n, result, m >= 128 && n >= 128);
    std::cout << "3 CUDA variants matched CPU for " << m << " x " << n << "\n";
#else
    std::cout << "CPU only: " << m << " x " << n << "\n";
#endif
    std::ofstream out(argv[4], std::ios::binary);
    out.write(reinterpret_cast<const char *>(result.data()), result.size() * sizeof(float));
    out.close();
    if (!out)
        throw std::runtime_error("Output write failed");
    return 0;
} catch (const std::exception &ex) {
    std::cerr << ex.what() << "\n";
    return 1;
}
