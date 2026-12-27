#pragma once
// Shared node interpolation. The numerical hierarchy stays on device except
// for the small pivoted terminal solve setup and optional validation reads.
struct Plan {
    int n, e, np, nt;
    const int *row, *col, *diag, *mask, *pr, *pc;
    const float *pv;
    const int *rr, *rc;
    const float *rv;
    const int *ptr, *src;
    const float *weight;
};
struct Grid {
    int n, e;
    const int *row, *col, *diag, *mask;
    float *mat;
};
struct Transfer {
    const int *r, *c;
    const float *v;
};
DEV bool active_dof(Grid g, int i, int a) { return g.mask[i] & (1 << a); }
K void galerkin(int count, Grid f, Grid c, const int *row_index, const int *ptr, const int *src,
                const float *weight) {
    LOOP(count) {
        int k = i % c.e, block = i / c.e, a = block / 4, b = block % 4;
        int I = row_index[k], J = c.col[k];
        if (!active_dof(c, I, a) || !active_dof(c, J, b)) {
            c.mat[i] = (I == J && a == b) ? (a == 3 ? -1.f : 1.f) : 0.f;
            continue;
        }
        double value = 0;
        for (int q = ptr[k]; q < ptr[k + 1]; q++) {
            int t = src[q];
            // Eliminated columns/rows are zero except artificial unit diagonals.
            if (a == b && !active_dof(f, f.col[t], a))
                continue;
            value += double(weight[q]) * f.mat[block * f.e + t];
        }
        c.mat[i] = float(value);
    }
}
K void do_transfer(int count, Grid from, Grid to, Transfer t, const float *x, float *y, bool add) {
    LOOP(count) {
        int a = i / to.n, j = i % to.n;
        float s = 0;
        if (active_dof(to, j, a)) {
            for (int k = t.r[j]; k < t.r[j + 1]; k++)
                if (active_dof(from, t.c[k], a))
                    s += t.v[k] * x[a * from.n + t.c[k]];
        }
        y[i] = add ? y[i] + s : s;
    }
}
DEV float row_action(Grid g, int r, int a, const float *x) {
    float s = 0;
    for (int k = g.row[r]; k < g.row[r + 1]; k++) {
        int j = g.col[k];
        for (int b = 0; b < 4; b++)
            s += g.mat[(4 * a + b) * g.e + k] * x[b * g.n + j];
    }
    return s;
}
K void level_residual(int count, Grid g, const float *b, const float *x, float *r) {
    LOOP(count) r[i] = b[i] - row_action(g, i % g.n, i / g.n, x);
}
DEV void mgfail(int *bad, int code) {
#ifdef __CUDACC__
    atomicMax(bad, code);
#else
    *bad = code;
#endif
}
K void inverse_diagonal(int n, Grid g, float *out, bool point, int *bad) {
    LOOP(n) {
        int k = g.diag[i];
        if (point) {
            for (int a = 0; a < 4; a++) {
                float v = 1.f / g.mat[5 * a * g.e + k];
                if (!smp::nb_finite(v))
                    mgfail(bad, 4);
                out[a * n + i] = v;
            }
            continue;
        }
        // Same-node pivoted Gauss-Jordan on the full signed block.
        float A[4][8];
        for (int a = 0; a < 4; a++)
            for (int b = 0; b < 4; b++) {
                A[a][b] = g.mat[(4 * a + b) * g.e + k];
                A[a][4 + b] = (a == b) ? 1.f : 0.f;
            }
        for (int j = 0; j < 4; j++) {
            int p = j;
            for (int l = j + 1; l < 4; l++)
                if (fabsf(A[l][j]) > fabsf(A[p][j]))
                    p = l;
            for (int l = 0; l < 8; l++) {
                float v = A[j][l];
                A[j][l] = A[p][l];
                A[p][l] = v;
            }
            float s = 1.f / A[j][j];
            if (!smp::nb_finite(s))
                mgfail(bad, 5);
            for (int l = 0; l < 8; l++)
                A[j][l] *= s;
            for (int a = 0; a < 4; a++)
                if (a != j) {
                    float f = A[a][j];
                    for (int l = 0; l < 8; l++)
                        A[a][l] -= f * A[j][l];
                }
        }
        for (int a = 0; a < 4; a++)
            for (int b = 0; b < 4; b++) {
                float v = A[a][4 + b];
                if (!smp::nb_finite(v))
                    mgfail(bad, 6);
                out[(4 * a + b) * n + i] = v;
            }
    }
}
K void point_step(int count, Grid g, const float *d, const float *b, const float *x, float *y,
                  float omega, bool first) {
    LOOP(count) {
        float r = first ? b[i] : b[i] - row_action(g, i % g.n, i / g.n, x);
        y[i] = (first ? 0.f : x[i]) + omega * d[i] * r;
    }
}
K void block_step(int n, Grid g, const float *d, const float *b, const float *x, float *y, float omega,
                  bool first) {
    LOOP(n) {
        float r[4];
        for (int a = 0; a < 4; a++)
            r[a] = b[a * n + i];
        if (!first)
            for (int k = g.row[i]; k < g.row[i + 1]; k++) {
                int j = g.col[k];
                for (int l = 0; l < 4; l++) {
                    float v = x[l * n + j];
                    for (int a = 0; a < 4; a++)
                        r[a] -= g.mat[(4 * a + l) * g.e + k] * v;
                }
            }
        for (int a = 0; a < 4; a++) {
            float v = 0;
            for (int l = 0; l < 4; l++)
                v += d[(4 * a + l) * n + i] * r[l];
            y[a * n + i] = (first ? 0.f : x[a * n + i]) + omega * v;
        }
    }
}
K void coarse_apply(int n, const float *inv, const float *b, float *x) {
    LOOP(n) {
        double v = 0;
        for (int j = 0; j < n; j++)
            v += double(inv[j * n + i]) * b[j];
        x[i] = float(v);
    }
}
struct MonoLevel {
    Plan p;
    Buf<int> row, col, diag, mask, er, pr, pc, rr, rc, ptr, src;
    Buf<float> mat, pv, rv, weight, id, b, x, tmp, r, inv;
    Grid g;
    Transfer P, R;
    MonoLevel(Plan p, int nc, int ec, float *fine)
        : p(p), row(p.n + 1, p.row), col(p.e, p.col), diag(p.n, p.diag), mask(p.n, p.mask), er(p.e),
          pr(nc ? p.n + 1 : 0, p.pr), pc(p.np, p.pc), rr(nc ? nc + 1 : 0, p.rr), rc(p.np, p.rc),
          ptr(nc ? ec + 1 : 0, p.ptr), src(p.nt, p.src), mat(fine ? 0 : 16 * p.e), pv(p.np, p.pv),
          rv(p.np, p.rv), weight(p.nt, p.weight), id(nc ? 16 * p.n : 0), b(4 * p.n), x(4 * p.n),
          tmp(4 * p.n), r(4 * p.n), inv(nc ? 0 : 16 * p.n * p.n),
          g{p.n, p.e, row.p, col.p, diag.p, mask.p, fine ? fine : mat.p}, P{pr.p, pc.p, pv.p},
          R{rr.p, rc.p, rv.p} {
        std::vector<int> indices(p.e);
        for (int i = 0; i < p.n; i++)
            std::fill(indices.begin() + p.row[i], indices.begin() + p.row[i + 1], i);
        er.set(indices.data());
    }
    // Invert the tiny signed terminal matrix via partial-pivot LU in FP64.
    // The inverse is stored column-major so consecutive GPU rows read together.
    void factor() {
        int n = p.n, N = 4 * n;
        std::vector<float> vals(mat.n), inverse(N * N);
        mat.get(vals.data());
        std::vector<double> a(N * N, 0.), rhs(N * N, 0.);
        for (int i = 0; i < n; i++)
            for (int k = p.row[i]; k < p.row[i + 1]; k++)
                for (int u = 0; u < 4; u++)
                    for (int v = 0; v < 4; v++)
                        a[(u * n + i) * N + v * n + p.col[k]] = vals[(4 * u + v) * p.e + k];
        for (int i = 0; i < N; i++)
            rhs[i * N + i] = 1;
        for (int k = 0; k < N; k++) {
            int pivot = k;
            for (int i = k + 1; i < N; i++)
                if (std::abs(a[i * N + k]) > std::abs(a[pivot * N + k]))
                    pivot = i;
            if (!(std::abs(a[pivot * N + k]) > 1.e-24))
                throw std::runtime_error("singular terminal matrix");
            if (pivot != k)
                for (int j = 0; j < N; j++) {
                    std::swap(a[k * N + j], a[pivot * N + j]);
                    std::swap(rhs[k * N + j], rhs[pivot * N + j]);
                }
            for (int i = k + 1; i < N; i++) {
                double l = a[i * N + k] / a[k * N + k];
                a[i * N + k] = l;
                for (int j = k + 1; j < N; j++)
                    a[i * N + j] -= l * a[k * N + j];
                for (int j = 0; j < N; j++)
                    rhs[i * N + j] -= l * rhs[k * N + j];
            }
        }
        for (int i = N - 1; i >= 0; i--) {
            for (int k = i + 1; k < N; k++)
                for (int j = 0; j < N; j++)
                    rhs[i * N + j] -= a[i * N + k] * rhs[k * N + j];
            for (int j = 0; j < N; j++) {
                rhs[i * N + j] /= a[i * N + i];
                inverse[j * N + i] = float(rhs[i * N + j]);
                if (!std::isfinite(inverse[j * N + i]))
                    throw std::runtime_error("terminal inverse overflow");
            }
        }
        inv.set(inverse.data());
    }
};
#include "cell_asm.hpp"
struct Mono {
    std::unique_ptr<Patches> patches;
    Options o;
    std::vector<std::unique_ptr<MonoLevel>> levels;
    Buf<int> bad;
    int calls = 0, builds = 0;
    Mono(Options o, int count, const Plan *plan, float *matrix, Mesh m, const Cell *cells)
        : o(o), bad(1) {
        if (o.mode == 3)
            patches = std::make_unique<Patches>(m, cells);
        if (count < 2)
            throw std::runtime_error("empty AMG hierarchy");
        printf("Coupled hierarchy");
        for (int l = 0; l < count; l++) {
            int n = l + 1 < count ? plan[l + 1].n : 0, e = n ? plan[l + 1].e : 0;
            levels.emplace_back(new MonoLevel(plan[l], n, e, l == 0 ? matrix : nullptr));
            printf(" %s%d", l ? "-> " : "", plan[l].n);
        }
        printf(" nodes | terminal %d dofs | pressure PCG off\n", 4 * plan[count - 1].n);
        fflush(stdout);
    }
    void setup(bool new_order) {
        bool refresh = new_order || calls == 0 || (o.refresh > 0 && calls % o.refresh == 0);
        calls++;
        for (size_t j = 0; j + 1 < levels.size(); j++) {
            auto &l = *levels[j];
            auto &c = *levels[j + 1];
            if (!refresh && j)
                break;
            if (patches && j == 0) {
                if (refresh)
                    patches->setup(l.g, bad.p);
            } else {
                RUN(inverse_diagonal, l.g.n, l.g, l.id.p, o.mode == 1, bad.p);
            }
            if (refresh) {
                RUN(galerkin, 16 * c.g.e, l.g, c.g, c.er.p, l.ptr.p, l.src.p, l.weight.p);
            }
        }
        if (refresh) {
            levels.back()->factor();
            builds++;
            if (o.audit)
                audit();
        }
        int error;
#ifdef __CUDACC__
        ck(cudaMemcpy(&error, bad.p, sizeof(int), cudaMemcpyDeviceToHost));
#else
        error = *bad.p;
#endif
        if (error)
            throw std::runtime_error("invalid smoother pivot or inverse " + std::to_string(error));
    }
    void audit();
    float *cycle(int index, const float *b) {
        auto &l = *levels[index];
        int n = l.p.n;
        if (index + 1 == (int)levels.size()) {
            RUN(coarse_apply, 4 * n, l.inv.p, b, l.x.p);
            return l.x.p;
        }
        auto &c = *levels[index + 1];
        float *x = l.x.p, *y = l.tmp.p;
        for (int j = 0; j < o.pre + o.post; j++) {
            if (j == o.pre) {
                RUN(level_residual, 4 * n, l.g, b, x, l.r.p);
                RUN(do_transfer, 4 * c.p.n, l.g, c.g, l.R, l.r.p, c.b.p, false);
                float *xc = cycle(index + 1, c.b.p);
                RUN(do_transfer, 4 * n, c.g, l.g, l.P, xc, x, true);
            }
            if (patches && index == 0) {
                patches->step(l.g, b, x, y, l.r.p, o.patch_omega, j == 0);
            } else if (o.mode == 1) {
                RUN(point_step, 4 * n, l.g, l.id.p, b, x, y, o.omega, j == 0);
            } else {
                RUN(block_step, n, l.g, l.id.p, b, x, y, o.omega, j == 0);
            }
            std::swap(x, y);
        }
        return x;
    }
    void apply(const float *b, float *x) {
        auto result = cycle(0, b);
        RUN(smp::assign<float>, 4 * levels[0]->p.n, x, result);
    }
};
// Test with all four components active. Compare the stored coarse product
// to a sequence of three independent actions, including boundary projection.
inline void Mono::audit() {
    if (patches) {
        RUN(patch_check, 16 * patches->ne, levels[0]->g, patches->cells, patches->inv.p, bad.p);
    }
    for (int j = 0; j + 1 < (int)levels.size(); j++) {
        auto &l = *levels[j];
        auto &c = *levels[j + 1];
        int N = 4 * c.p.n;
        std::vector<float> probe(N), a(N), b(N);
        for (int k = 0; k < N; k++)
            if (c.p.mask[k % c.p.n] & (1 << (k / c.p.n)))
                probe[k] = float(std::sin(.731 * (k + 1)) + .3 * std::cos(.271 * (k + 1)));
        c.x.set(probe.data());
        RUN(smp::zero<float>, 4 * l.p.n, l.b.p);
        RUN(smp::zero<float>, N, c.b.p);
        RUN(do_transfer, 4 * l.p.n, c.g, l.g, l.P, c.x.p, l.x.p, false);
        RUN(level_residual, 4 * l.p.n, l.g, l.b.p, l.x.p, l.r.p);
        RUN(do_transfer, N, l.g, c.g, l.R, l.r.p, c.tmp.p, false);
        RUN(level_residual, N, c.g, c.b.p, c.x.p, c.r.p);
        c.tmp.get(a.data());
        c.r.get(b.data());
        double worst = 0;
        for (int u = 0; u < 4; u++) {
            double delta = 0, base = 0;
            for (int k = u * c.p.n; k < (u + 1) * c.p.n; k++) {
                delta += double(a[k] - b[k]) * (a[k] - b[k]);
                base += double(a[k]) * a[k];
            }
            if (!std::isfinite(delta + base))
                throw std::runtime_error("nonfinite RAP audit");
            worst = std::max(worst, std::sqrt(delta / std::max(base, 1.e-25)));
        }
        if (builds == 1)
            printf("RAP level %d max field relative error %.3e\n", j + 1, worst);
        if (worst > 5.e-5)
            throw std::runtime_error("RAP action audit failed");
        if (j + 2 == (int)levels.size()) {
            RUN(coarse_apply, N, c.inv.p, c.r.p, c.tmp.p);
            c.tmp.get(a.data());
            double err = 0, base = 0;
            for (int i = 0; i < N; i++) {
                err += std::pow(a[i] + probe[i], 2);
                base += std::pow(probe[i], 2);
            }
            double rel = sqrt(err / base);
            if (builds == 1)
                printf("Terminal recovery relative error %.3e\n", rel);
            if (!(rel < .005))
                throw std::runtime_error("terminal inverse audit failed");
        }
    }
    fflush(stdout);
}
struct Preconditioner : Simple {
    std::unique_ptr<Mono> coupled;
    Preconditioner(Mesh m, Options o, int count, Plan *plan, const Cell *cells) : Simple(m, o) {
        if (o.mode)
            coupled = std::make_unique<Mono>(o, count, plan, mat.p, m, cells);
    }
    void setup(bool new_order) {
        if (coupled)
            coupled->setup(new_order);
        else
            Simple::setup();
    }
    void apply(const float *b, float *x) {
        if (coupled)
            coupled->apply(b, x);
        else
            Simple::apply(b, x);
    }
};
