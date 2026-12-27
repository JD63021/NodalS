// Additive Schwarz on each tetrahedron. Extract principal submatrices from
// the assembled system (not isolated cell stiffness matrices). Each patch
// contains 3*4 velocity and 4 pressure entries, including signed constraints.
DEV float patch_entry(Grid g, const Cell &c, int a, int b) {
    return g.mat[(4 * (a / 4) + b / 4) * g.e + c.slot[4 * (a % 4) + b % 4]];
}
#ifdef __CUDACC__
K void patch_setup(int ne, Grid g, const Cell *cell, float *inverse, int *bad) {
    // One warp per tetrahedron. A lane owns one column of [K | I].
    int e = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    if (e >= ne)
        return;
    int l = threadIdx.x % 32;
    float v[16];
    for (int j = 0; j < 16; j++)
        v[j] = l < 16 ? patch_entry(g, cell[e], j, l) : float(l - 16 == j);
    for (int k = 0; k < 16; k++) {
        int pivot = k;
        if (l == k)
            for (int i = k + 1; i < 16; i++)
                if (fabsf(v[i]) > fabsf(v[pivot]))
                    pivot = i;
        pivot = __shfl_sync(0xffffffffu, pivot, k);
        float t = v[k];
        v[k] = v[pivot];
        v[pivot] = t;
        float s = 1.f / __shfl_sync(0xffffffffu, v[k], k);
        if (!smp::nb_finite(s))
            mgfail(bad, 7);
        v[k] *= s;
        for (int i = 0; i < 16; i++)
            if (i != k) {
                float f = __shfl_sync(0xffffffffu, v[i], k);
                v[i] -= f * v[k];
            }
    }
    if (l >= 16)
        for (int i = 0; i < 16; i++) {
            if (!smp::nb_finite(v[i]))
                mgfail(bad, 8);
            inverse[256 * e + 16 * (l - 16) + i] = v[i];
        }
}
#else
K void patch_setup(int ne, Grid g, const Cell *cell, float *inverse, int *bad) {
    for (int e = 0; e < ne; e++) {
        float a[16][32] = {};
        for (int i = 0; i < 16; i++) {
            for (int j = 0; j < 16; j++)
                a[i][j] = patch_entry(g, cell[e], i, j);
            a[i][16 + i] = 1;
        }
        for (int k = 0; k < 16; k++) {
            int p = k;
            for (int i = k + 1; i < 16; i++)
                if (fabsf(a[i][k]) > fabsf(a[p][k]))
                    p = i;
            for (int l = 0; l < 32; l++)
                std::swap(a[k][l], a[p][l]);
            float s = 1.f / a[k][k];
            if (!smp::nb_finite(s))
                mgfail(bad, 7);
            for (int l = 0; l < 32; l++)
                a[k][l] *= s;
            for (int i = 0; i < 16; i++)
                if (i != k) {
                    float f = a[i][k];
                    for (int l = 0; l < 32; l++)
                        a[i][l] -= f * a[k][l];
                }
        }
        for (int i = 0; i < 16; i++)
            for (int j = 0; j < 16; j++) {
                if (!smp::nb_finite(a[i][16 + j]))
                    mgfail(bad, 8);
                inverse[256 * e + 16 * j + i] = a[i][16 + j];
            }
    }
}
#endif
K void patch_action(int count, int n, const Cell *cells, const float *inv, const float *weights,
                    const float *res, float *y, float omega) {
    LOOP(count) {
        int e = i / 16, l = i % 16, node = cells[e].id[l % 4], dof = (l / 4) * n + node;
        float v = 0;
#ifdef __CUDACC__
        float z = res[dof];
        unsigned group = (threadIdx.x & 16) ? 0xffff0000u : 0xffffu;
#endif
        for (int j = 0; j < 16; j++) {
#ifdef __CUDACC__
            float b = __shfl_sync(group, z, j, 16);
#else
            float b = res[(j / 4) * n + cells[e].id[j % 4]];
#endif
            v += inv[256 * e + 16 * j + l] * b;
        }
        scatter(y + dof, omega * weights[node] * v);
    }
}
// Verify each local inverse using a second multiplication. Only run at
// hierarchy construction or refresh, outside the captured V-cycle.
K void patch_check(int count, Grid g, const Cell *cells, const float *inv, int *bad) {
    LOOP(count) {
        int e = i / 16, l = i % 16;
        for (int j = 0; j < 16; j++) {
            double sum = 0;
            for (int k = 0; k < 16; k++)
                sum += double(patch_entry(g, cells[e], l, k)) * inv[256 * e + 16 * j + k];
            if (!(fabs(sum - (l == j ? 1. : 0.)) < 2.e-3))
                mgfail(bad, 9);
        }
    }
}
struct Patches {
    int ne;
    const Cell *cells;
    Buf<float> inv, weight;
    Patches(Mesh m, const Cell *cells) : ne(m.ne), cells(cells), inv(256 * m.ne), weight(m.n) {
        std::vector<float> w(m.n, 0);
        for (int i = 0; i < 4 * m.ne; i++)
            w[m.dof[m.tet[i]]] += 1.f;
        for (float &v : w)
            v = 1.f / v;
        weight.set(w.data());
    }
    void setup(Grid g, int *bad) {
#ifdef __CUDACC__
        patch_setup<<<(ne + 3) / 4, 128>>>(ne, g, cells, inv.p, bad);
        ck(cudaGetLastError());
#else
        patch_setup(ne, g, cells, inv.p, bad);
#endif
    }
    void step(Grid g, const float *b, const float *x, float *y, float *r, float damping, bool first) {
        if (first) {
            RUN(smp::zero<float>, 4 * g.n, y);
        } else {
            RUN(level_residual, 4 * g.n, g, b, x, r);
            RUN(smp::assign<float>, 4 * g.n, y, x);
        }
        RUN(patch_action, 16 * ne, g.n, cells, inv.p, weight.p, first ? b : r, y, damping);
    }
};
