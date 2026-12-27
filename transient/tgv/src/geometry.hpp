#pragma once
#include <cmath>
#ifdef __CUDACC__
#define HD __host__ __device__ inline
#else
#define HD inline
#endif
namespace tet {
struct V {
    float x[3];
    HD float &operator[](int i) { return x[i]; }
    HD float operator[](int i) const { return x[i]; }
};
HD float dot(V a, V b) { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; }
HD V sub(V a, V b) { return {{a[0] - b[0], a[1] - b[1], a[2] - b[2]}}; }
HD V cross(V a, V b) {
    return {{a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]}};
}
struct Geo {
    V g[4];
    float metric[3][3], m2, g2, vol;
};
HD bool geometry(const V *x, Geo &q) {
    V a = sub(x[1], x[0]), b = sub(x[2], x[0]), c = sub(x[3], x[0]);
    V r[3] = {cross(b, c), cross(c, a), cross(a, b)};
    float d = dot(a, r[0]);
    if (!(d > 0) || !std::isfinite(d))
        return false;
    q = {};
    q.vol = d / 6;
    for (int i = 0; i < 3; i++)
        for (int j = 0; j < 3; j++) {
            q.g[i + 1][j] = r[i][j] / d;
            q.g[0][j] -= q.g[i + 1][j];
        }
    q.g2 = dot(q.g[0], q.g[0]);
    for (int i = 0; i < 3; i++)
        for (int j = 0; j < 3; j++) {
            for (int k = 1; k < 4; k++)
                q.metric[i][j] += q.g[k][i] * q.g[k][j];
            q.m2 += q.metric[i][j] * q.metric[i][j];
        }
    return q.g2 > 0 && std::isfinite(q.m2);
}
// Normalized weights on affine tetrahedron. Four-point rule exact through degree 2.
HD void rule_light(int k, float *N, float &w) {
    for (int j = 0; j < 4; j++)
        N[j] = .13819660112501051518f;
    N[k] = .58541019662496845446f;
    w = .25f;
}
} // namespace tet
#undef HD
