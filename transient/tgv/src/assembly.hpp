// Affine P1/P1. One common scalar graph, component-major vectors,
// 16 plane-major entries per edge for [A G; D -C]. B is unstabilized.
#ifdef __CUDACC__
#define DEV __device__ inline
#else
#define DEV inline
#endif
using tet::Geo;
using tet::V;
struct Cell {
    Geo g;
    int id[4], slot[16];
};
struct Graph {
    int n, e;
    const int *row, *col, *diag, *trans, *mask;
    float *mat, *B;
};
struct Physics {
    // invdt sets the original stabilization time scale. The current
    // coefficient in the derivative (including SUPG/PSPG) is mass.
    float nu, invdt, supg, pspg, gd, mass, lag;
};
struct Quad {
    V wind;
    float tau, tc; // integrated weights
    float N[4], adv[4];
};
DEV void scatter(float *x, float y) {
#ifdef __CUDACC__
    atomicAdd(x, y);
#else
    *x += y;
#endif
}
// Sudo90 affine interior moment path. Strong viscous residual vanishes
// for constant viscosity and affine P1. Wind and test weights frozen per Picard.
DEV void moment(const Cell &cell, int n, const float *u, Physics p, int q, Quad &z) {
    float w;
    tet::rule_light(q, z.N, w);
    const Geo &g = cell.g;
    z.wind = {};
    for (int i = 0; i < 4; i++)
        for (int a = 0; a < 3; a++) {
            int k = a * n + cell.id[i];
            z.wind[a] += z.N[i] * u[k];
        }
    float m = 36 * p.nu * p.nu * g.m2 + 4 * p.invdt * p.invdt;
    for (int a = 0; a < 3; a++)
        for (int b = 0; b < 3; b++)
            m += z.wind[a] * g.metric[a][b] * z.wind[b];
    float t = 1.f / sqrtf(m);
    z.tau = w * g.vol * t;
    z.tc = w * g.vol / (t * g.g2);
    for (int j = 0; j < 4; j++)
        z.adv[j] = tet::dot(z.wind, g.g[j]);
}
DEV void pair_entry(const Cell &cell, int k, const Quad *z, Graph h, Physics p, const float *u) {
    int i = k / 4, j = k % 4, I = cell.id[i], J = cell.id[j], slot = cell.slot[k];
    int mi = h.mask[I], mj = h.mask[J];
    const Geo &g = cell.g;
    V gi = g.g[i], gj = g.g[j];
    float vol = g.vol, gg = tet::dot(gi, gj);
    float tc = 0, tm = 0, su = 0, ps = 0, ss = 0;
    for (int q = 0; q < 4; q++) {
        const Quad &v = z[q];
        float l = v.adv[j] + p.mass * v.N[j];
        tc += v.tc;
        tm += v.tau;
        su += v.tau * v.adv[i];
        ps += v.tau * l;
        ss += v.tau * v.adv[i] * l;
    }
    V sum{};
    for (int a = 0; a < 3; a++) {
        sum[a] = u[a * h.n + I];
        for (int l = 0; l < 4; l++)
            sum[a] += u[a * h.n + cell.id[l]];
    }
    float scalar = vol / 20.f * (tet::dot(sum, gj) + p.mass * (1 + (i == j))) + p.supg * ss;
    float *m = h.mat + slot;
    for (int a = 0; a < 3; a++) {
        if (mi & (1 << a)) {
            for (int b = 0; b < 3; b++)
                if (mj & (1 << b)) {
                    float visc = (a == b ? gg : 0.f) + gi[b] * gj[a] - (2.f / 3) * gi[a] * gj[b];
                    float value =
                        vol * p.nu * visc + p.gd * tc * gi[a] * gj[b] + (a == b ? scalar : 0.f);
                    scatter(m + (4 * a + b) * h.e, value);
                }
            scatter(m + (4 * a + 3) * h.e, -vol * .25f * gi[a] + p.supg * su * gj[a]);
        }
        if (mj & (1 << a)) {
            float b = -vol * .25f * gj[a];
            if (h.B)
                scatter(h.B + a * h.e + slot, b);
            scatter(m + (12 + a) * h.e, b - p.pspg * ps * gi[a]);
        }
    }
    scatter(m + 15 * h.e, -p.pspg * tm * gg);
}
K void assemble(int count, const Cell *cells, Graph h, Physics p, const float *u) {
#ifdef __CUDACC__
    __shared__ Quad s[8][4];
    int t = threadIdx.x / 16, k = threadIdx.x % 16, e = 8 * blockIdx.x + t;
    if (e < count && k < 4)
        moment(cells[e], h.n, u, p, k, s[t][k]);
    __syncthreads();
    if (e < count)
        pair_entry(cells[e], k, s[t], h, p, u);
#else
    for (int e = 0; e < count; e++) {
        Quad s[4];
        for (int q = 0; q < 4; q++)
            moment(cells[e], h.n, u, p, q, s[q]);
        for (int k = 0; k < 16; k++)
            pair_entry(cells[e], k, s, h, p, u);
    }
#endif
}
// Remove a single periodic pressure dof symmetrically, including the
// B row used in SIMPLE. Each thread owns one complete block row.
K void pin_pressure(int n, Graph h) {
    LOOP(n) {
        for (int k = h.row[i]; k < h.row[i + 1]; k++) {
            if (i == 0) {
                for (int a = 0; a < 3; a++) {
                    h.mat[(12 + a) * h.e + k] = 0;
                    if (h.B)
                        h.B[a * h.e + k] = 0;
                }
            }
            if (h.col[k] == 0)
                for (int a = 0; a < 3; a++)
                    h.mat[(4 * a + 3) * h.e + k] = 0;
            if (i == 0 || h.col[k] == 0)
                h.mat[15 * h.e + k] = (i == 0 && h.col[k] == 0) ? -1.f : 0.f;
        }
    }
}
K void finalize(int n, Graph h, float *raw, float *sym, int *bad) {
    LOOP(n) {
        float a[9];
        int d = h.diag[i];
        for (int l = 0; l < 3; l++) {
            if (!(h.mask[i] & (1 << l)))
                h.mat[(5 * l) * h.e + d] = 1;
            for (int j = 0; j < 3; j++)
                a[3 * l + j] = h.mat[(4 * l + j) * h.e + d];
        }
        if (!raw)
            continue;
        int code = smp::invert_nodal_one(a, raw + 9 * i, sym + 9 * i);
        if (code) {
#ifdef __CUDACC__
            atomicMax(bad, code);
#else
            *bad = code;
#endif
        }
    }
}
K void apply_op(int n, Graph h, const float *x, float *y) {
    LOOP(n) {
        int a = i / h.n, r = i % h.n;
        float val = 0;
        for (int k = h.row[r]; k < h.row[r + 1]; k++) {
            int j = h.col[k];
            for (int b = 0; b < 4; b++)
                val += h.mat[(4 * a + b) * h.e + k] * x[b * h.n + j];
        }
        y[i] = val;
    }
}
