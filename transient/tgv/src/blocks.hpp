#pragma once
// G4A: shared FP32 arithmetic; device entry accepts existing device buffers.
// Include after simple_native.hpp. Input and raw inverse may alias, Q must not.
#include <climits>
namespace smp {
#ifdef __CUDACC__
#define NB_HD __host__ __device__ inline
#define NB_KERNEL __global__
#else
#define NB_HD inline
#define NB_KERNEL inline
#endif
NB_HD bool nb_finite(float x) { return x == x && fabsf(x) <= 3.402823466e38f; }
// 1: invalid/nonfinite input or inverse; 2: singular raw block; 3: non-SPD sym block.
NB_HD int invert_nodal_one(const float *h, float *raw, float *q) {
    float a[9], s[9], r[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1};
    float scale = 0;
    for (int k = 0; k < 9; ++k) {
        a[k] = h[k];
        if (!nb_finite(a[k]))
            return 1;
        scale = fmaxf(scale, fabsf(a[k]));
    }
    if (!(scale > 0))
        return 2;
    for (int k = 0; k < 9; ++k)
        a[k] /= scale;
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j)
            s[3 * i + j] = 0.5f * a[3 * i + j] + 0.5f * a[3 * j + i];
    // Raw inverse by partial-pivoted Gauss-Jordan (no determinant threshold).
    for (int j = 0; j < 3; ++j) {
        int p = j;
        for (int i = j + 1; i < 3; ++i)
            if (fabsf(a[3 * i + j]) > fabsf(a[3 * p + j]))
                p = i;
        if (a[3 * p + j] == 0)
            return 2;
        if (p != j)
            for (int k = 0; k < 3; ++k) {
                float t = a[3 * j + k];
                a[3 * j + k] = a[3 * p + k];
                a[3 * p + k] = t;
                t = r[3 * j + k];
                r[3 * j + k] = r[3 * p + k];
                r[3 * p + k] = t;
            }
        float d = a[3 * j + j];
        if (!nb_finite(d))
            return 1;
        for (int k = 0; k < 3; ++k) {
            a[3 * j + k] /= d;
            r[3 * j + k] /= d;
        }
        for (int i = 0; i < 3; ++i)
            if (i != j) {
                float v = a[3 * i + j];
                for (int k = 0; k < 3; ++k) {
                    a[3 * i + k] -= v * a[3 * j + k];
                    r[3 * i + k] -= v * r[3 * j + k];
                }
            }
    }
    // Square-root-free Cholesky (LDL^T) of the scaled symmetric part.
    // Avoid sqrt roundoff turning exactly zero pivots into positive pivots.
    float l[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1}, d[3] = {};
    for (int j = 0; j < 3; ++j) {
        float v = s[3 * j + j];
        for (int k = 0; k < j; ++k)
            v -= l[3 * j + k] * l[3 * j + k] * d[k];
        if (!nb_finite(v))
            return 1;
        if (!(v > 0))
            return 3;
        d[j] = v;
        for (int i = j + 1; i < 3; ++i) {
            v = s[3 * i + j];
            for (int k = 0; k < j; ++k)
                v -= l[3 * i + k] * l[3 * j + k] * d[k];
            l[3 * i + j] = v / d[j];
        }
    }
    // Inverse via inverse unit lower triangular L; Q = L^-T D^-1 L^-1 / scale.
    float t[9] = {}, z[9];
    for (int j = 0; j < 3; ++j)
        for (int i = j; i < 3; ++i) {
            float v = (i == j ? 1.f : 0.f);
            for (int k = j; k < i; ++k)
                v -= l[3 * i + k] * t[3 * k + j];
            t[3 * i + j] = v;
        }
    for (int i = 0; i < 3; ++i)
        for (int j = i; j < 3; ++j) {
            float v = 0;
            for (int k = j; k < 3; ++k)
                v += t[3 * k + i] * t[3 * k + j] / d[k];
            z[3 * i + j] = z[3 * j + i] = v / scale;
        }
    for (int k = 0; k < 9; ++k) {
        r[k] /= scale;
        if (!nb_finite(r[k]) || !nb_finite(z[k]))
            return 1;
    }
    for (int k = 0; k < 9; ++k) {
        raw[k] = r[k];
        q[k] = z[k];
    }
    return 0;
}
} // namespace smp
#undef NB_HD
#undef NB_KERNEL
