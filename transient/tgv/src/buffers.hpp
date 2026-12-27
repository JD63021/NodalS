#pragma once
// FP32 workspace and vector kernels extracted from Sudo90 Mirror BF3
#include <vector>
#include <memory>
#include <stdexcept>
#include <cstring>
#include <algorithm>
#include <cstdio>
#include <cmath>
#include <chrono>
#include <cstdint>
#ifdef __CUDACC__
#define K __global__
#define LOOP(n) for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < (n); i += blockDim.x * gridDim.x)
#define RUN(k, n, ...)                                                                                  \
    do {                                                                                                \
        if ((n) > 0) {                                                                                  \
            k<<<((n) + 127) / 128, 128>>>(n, __VA_ARGS__);                                              \
            ck(cudaGetLastError());                                                                     \
        }                                                                                               \
    } while (0)
inline void ck(cudaError_t e) {
    if (e != cudaSuccess)
        throw std::runtime_error(cudaGetErrorString(e));
}
#else
#define K inline
#define LOOP(n) for (int i = 0; i < (n); i++)
#define RUN(k, n, ...) k(n, __VA_ARGS__)
#endif
namespace smp {
static std::uint64_t live_bytes = 0, peak_bytes = 0;
static float setup_seconds = 0, solve_seconds = 0;
using Clock = std::chrono::steady_clock;
inline float elapsed(Clock::time_point t) {
    return std::chrono::duration<double>(Clock::now() - t).count();
}
inline void reset_profile() {
    peak_bytes = live_bytes;
    setup_seconds = solve_seconds = 0;
}
struct BorrowTag {};
template <class T> struct Buf {
    T *p = nullptr;
    int n;
    bool owned = true;
    Buf(int sz, T *device, BorrowTag) : p(device), n(sz), owned(false) {
        if (n && !p)
            throw std::runtime_error("null borrowed buffer");
    }
    Buf(int sz, const T *src = nullptr) : n(sz) {
        if (!n)
            return;
#ifdef __CUDACC__
        ck(cudaMalloc((void **)&p, size_t(n) * sizeof(T)));
        if (src)
            ck(cudaMemcpy(p, src, size_t(n) * sizeof(T), cudaMemcpyHostToDevice));
        else
            ck(cudaMemset(p, 0, size_t(n) * sizeof(T)));
#else
        p = new T[n]();
        if (src)
            std::copy(src, src + n, p);
#endif
        live_bytes += size_t(n) * sizeof(T);
        peak_bytes = std::max(peak_bytes, live_bytes);
    }
    ~Buf() { release(); }
    void release() {
        if (!owned) {
            p = nullptr;
            n = 0;
            return;
        }
        live_bytes -= size_t(n) * sizeof(T);
#ifdef __CUDACC__
        if (p)
            cudaFree(p);
#else
        delete[] p;
#endif
        p = nullptr;
        n = 0;
    }
    Buf(const Buf &) = delete;
    Buf(Buf &&o) noexcept : p(o.p), n(o.n), owned(o.owned) {
        o.p = nullptr;
        o.n = 0;
    }
    Buf &operator=(Buf &&o) noexcept {
        if (this != &o) {
            release();
            p = o.p;
            n = o.n;
            owned = o.owned;
            o.p = nullptr;
            o.n = 0;
        }
        return *this;
    }
    void set(const T *src) {
        if (!n)
            return;
#ifdef __CUDACC__
        if (src)
            ck(cudaMemcpy(p, src, size_t(n) * sizeof(T), cudaMemcpyHostToDevice));
        else
            ck(cudaMemset(p, 0, size_t(n) * sizeof(T)));
#else
        if (src)
            std::copy(src, src + n, p);
        else
            std::fill(p, p + n, T{});
#endif
    }
    void get(T *dest) {
        if (!n)
            return;
#ifdef __CUDACC__
        ck(cudaMemcpy(dest, p, size_t(n) * sizeof(T), cudaMemcpyDeviceToHost));
#else
        std::copy(p, p + n, dest);
#endif
    }
};
struct Desc {
    int n, m, nnz;
    const int *r, *c;
    const float *v;
};
struct FDesc {
    int n, m, nnz;
    const int *r, *c;
    const float *v;
};
template <class T> struct View {
    int n;
    const int *r, *c;
    const T *v;
};
template <class T> struct Mat {
    int n, m;
    Buf<int> r, c;
    Buf<T> v;
    template <class D> Mat(D d) : n(d.n), m(d.m), r(n + 1, d.r), c(d.nnz, d.c), v(d.nnz, d.v) {}
    template <class D>
    Mat(D d, T *device) : n(d.n), m(d.m), r(n + 1, d.r), c(d.nnz, d.c), v(d.nnz, device, BorrowTag{}) {}
    View<T> view() { return {n, r.p, c.p, v.p}; }
};
template <class T> K void mv(int n, View<T> a, const T *x, T *y, T alpha, T beta) {
    LOOP(n) {
        T s = 0;
        for (int j = a.r[i]; j < a.r[i + 1]; j++)
            s += a.v[j] * x[a.c[j]];
        y[i] = alpha * s + (beta == T(0) ? T(0) : beta * y[i]);
    }
}
template <class T> K void assign(int n, T *x, const T *y) { LOOP(n) x[i] = y[i]; }
template <class T> K void zero(int n, T *x) { LOOP(n) x[i] = 0; }
template <class T> K void axpy(int n, T *x, const T *y, T a) { LOOP(n) x[i] += a * y[i]; }
K void convert_down(int n, float *x, const float *y, float s) { LOOP(n) x[i] = float(y[i] * s); }
K void convert_up(int n, float *x, const float *y, float s) { LOOP(n) x[i] = float(y[i]) * s; }
K void corr(int n, float *u, const float *t, const float *q, float a) {
    LOOP(n) {
        for (int j = 0; j < 3; j++) {
            float v = 0;
            for (int k = 0; k < 3; k++)
                v += q[9 * i + 3 * j + k] * t[k * n + i];
            u[j * n + i] -= a * v;
        }
    }
}
#include "pmis_session.inc"
} // namespace smp
