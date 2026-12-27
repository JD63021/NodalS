// One zero-start SIMPLE sweep as a right preconditioner, never as
// an outer relaxation. This is the coupled 3x3 NodalS MCGS update
// specialized to a common node graph and homogeneous constraints.
using smp::Buf;
using smp::View;
K void sweep(int n, Graph h, const int *ids, const float *inv, const float *b, float *x, float damp) {
    LOOP(n) {
        int r = ids[i];
        float residual[3];
        for (int a = 0; a < 3; a++) {
            float s = b[a * h.n + r];
            for (int k = h.row[r]; k < h.row[r + 1]; k++)
                for (int j = 0; j < 3; j++)
                    s -= h.mat[(4 * a + j) * h.e + k] * x[j * h.n + h.col[k]];
            residual[a] = s;
        }
        for (int a = 0; a < 3; a++) {
            float v = 0;
            for (int j = 0; j < 3; j++)
                v += inv[9 * r + 3 * a + j] * residual[j];
            x[a * h.n + r] += damp * v;
        }
    }
}
K void pressure_rhs(int n, Graph h, const float *b, const float *x, float *r) {
    LOOP(n) {
        float v = -b[3 * n + i];
        for (int k = h.row[i]; k < h.row[i + 1]; k++)
            for (int j = 0; j < 3; j++)
                v += h.mat[(12 + j) * h.e + k] * x[j * n + h.col[k]];
        r[i] = v;
    }
}
K void gradient(int n, Graph h, const float *p, float *t) {
    LOOP(n) {
        int j = i % h.n, a = i / h.n;
        float v = 0;
        for (int k = h.row[j]; k < h.row[j + 1]; k++)
            v += h.B[a * h.e + h.trans[k]] * p[h.col[k]];
        t[i] = v;
    }
}
K void map_C(int n, Graph h, const int *slot, float *out) { LOOP(n) out[slot[i]] = -h.mat[15 * n + i]; }
// One reduction block per dot, targeting the small pipe. Double-precision
// reductions, FP32 vectors. No host round trip inside pressure PCG.
#ifdef __CUDACC__
__device__ inline double sum128(double x) {
    __shared__ double warp[4];
    for (int d = 16; d; d /= 2)
        x += __shfl_down_sync(0xffffffff, x, d);
    if (!(threadIdx.x % 32))
        warp[threadIdx.x / 32] = x;
    __syncthreads();
    x = threadIdx.x < 4 ? warp[threadIdx.x] : 0.;
    for (int d = 16; d; d /= 2)
        x += __shfl_down_sync(0xffffffff, x, d);
    return x;
}
#endif
// scalars = rho, denominator, rho_new. Exact zero residuals freeze updates.
K void pcg_dot(int n, const float *r, const float *v, const int *diag, const float *S, double *dst) {
    double s = 0;
    LOOP(n) s += double(r[i]) * (diag ? r[i] / S[diag[i]] : v[i]);
#ifdef __CUDACC__
    s = sum128(s);
    if (threadIdx.x == 0)
#endif
        *dst = s;
}
K void pcg_dir(int n, const float *r, float *d, const int *diag, const float *S, const double *now,
               const double *old) {
    LOOP(n) {
        float z = r[i] / S[diag[i]];
        d[i] = (old && *old > 1.e-36) ? z + float(*now / *old) * d[i] : z;
    }
}
K void pcg_step(int n, float *x, float *r, const float *d, const float *Ad, const double *rho,
                const double *den) {
    LOOP(n) {
        if (*rho > 1.e-36) {
            float a = (*den > 0) ? float(*rho / *den) : NAN;
            x[i] += a * d[i];
            r[i] -= a * Ad[i];
        }
    }
}
#ifdef __CUDACC__
#define SINGLE(k, ...)                                                                                  \
    do {                                                                                                \
        k<<<1, 128>>>(__VA_ARGS__);                                                                     \
        ck(cudaGetLastError());                                                                         \
    } while (0)
#else
#define SINGLE(k, ...) k(__VA_ARGS__)
#endif

struct Mesh {
    int n, ne, nc;
    const float *xyz, *load;
    const int *tet, *row, *col, *diag, *trans, *mask, *off, *ids, *sr, *sc, *sd, *er, *cs, *slot;
    const int *dof;
    const double *initial;
};
struct Options {
    int steps, picard, restart, cap, sweeps, pcg, pmis, verbose, graph, periodic, mode, pre, post,
        refresh, audit, order;
    float dt, nu, supg, pspg, gd, damping, linear_tol, picard_rtol, steady_tol, omega, patch_omega;
};
struct Simple {
    Mesh m;
    Options o;
    int n, e, se;
    Buf<int> row, col, diag, trans, mask, ids, sr, sc, sd, er, cs, bad;
    Buf<float> mat, B, raw, sym, C, S, r, d, Ad, t;
    Buf<double> scalars;
    Graph h;
#ifdef SMP_PMIS
    std::unique_ptr<smp::PMISSession> mg;
#endif
    Simple(Mesh m, Options o)
        : m(m), o(o), n(m.n), e(m.row[n]), se(o.mode ? 0 : m.sr[n]), row(n + 1, m.row), col(e, m.col),
          diag(n, m.diag), trans(e, m.trans), mask(n, m.mask), ids(n, m.ids),
          sr(o.mode ? 0 : n + 1, m.sr), sc(se, m.sc), sd(o.mode ? 0 : n, m.sd), er(se, m.er),
          cs(o.mode ? 0 : e, m.cs), bad(1), mat(16 * e), B(o.mode ? 0 : 3 * e), raw(o.mode ? 0 : 9 * n),
          sym(o.mode ? 0 : 9 * n), C(se), S(se), r(o.mode ? 0 : n), d(o.mode ? 0 : n),
          Ad(o.mode ? 0 : n), t(o.mode ? 0 : 3 * n), scalars(3),
          h{n, e, row.p, col.p, diag.p, trans.p, mask.p, mat.p, B.p} {}
    void setup() {
        int error;
#ifdef __CUDACC__
        ck(cudaMemcpy(&error, bad.p, sizeof(int), cudaMemcpyDeviceToHost));
#else
        error = bad.p[0];
#endif
        if (error)
            throw std::runtime_error("invalid velocity diagonal block " + std::to_string(error));
        RUN(map_C, e, h, cs.p, C.p);
        RUN(smp::block_schur_kernel, se, er.p, sc.p, row.p, col.p, B.p, sym.p, e, C.p, S.p);
#ifdef SMP_PMIS
        if (o.pmis) {
            // Reuse first hierarchy for this small fixed-dt experiment.
            // This option replaces the inner PCG by one V-cycle.
            if (!mg) {
                std::vector<float> host(se);
                S.get(host.data());
                smp::Desc A{n, n, se, m.sr, m.sc, host.data()};
                mg = std::make_unique<smp::PMISSession>();
                mg->build(A, 2, .25f, 8, 64, .7f, 1);
            }
        }
#endif
    }
    void apply(const float *b, float *x) {
        RUN(smp::zero<float>, 4 * n, x);
        for (int pass = 0; pass < o.sweeps; pass++)
            for (int c = 0; c < m.nc; c++) {
                int begin = m.off[c], size = m.off[c + 1] - begin;
                RUN(sweep, size, h, ids.p + begin, raw.p, b, x, o.damping);
            }
        RUN(pressure_rhs, n, h, b, x, r.p);
        float *p = x + 3 * n;
#ifdef SMP_PMIS
        if (o.pmis) {
            mg->apply(r.p, p, 1.f);
        } else
#endif
        {
            double *rho = scalars.p, *den = rho + 1, *next = rho + 2;
            View<float> A{n, sr.p, sc.p, S.p};
            SINGLE(pcg_dot, n, r.p, r.p, sd.p, S.p, rho);
            RUN(pcg_dir, n, r.p, d.p, sd.p, S.p, rho, nullptr);
            for (int j = 0; j < o.pcg; j++) {
                RUN(smp::mv<float>, n, A, d.p, Ad.p, 1.f, 0.f);
                SINGLE(pcg_dot, n, d.p, Ad.p, nullptr, S.p, den);
                RUN(pcg_step, n, p, r.p, d.p, Ad.p, rho, den);
                if (j + 1 < o.pcg) {
                    SINGLE(pcg_dot, n, r.p, r.p, sd.p, S.p, next);
                    RUN(pcg_dir, n, r.p, d.p, sd.p, S.p, next, rho);
                    std::swap(rho, next);
                }
            }
        }
        RUN(gradient, 3 * n, h, p, t.p);
        RUN(smp::corr, n, x, t.p, sym.p, 1.f);
    }
};
