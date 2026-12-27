#pragma once
// Residual-based mixed-precision Picard refinement. Evaluate the signed
// weak defect b-K(x)x directly, avoiding cancellation of assembled mass
// terms and the loss of small corrections added to an O(1) velocity.
DEV void add_defect(double *a, double s) {
#ifdef __CUDACC__
    atomicAdd(a, s);
#else
    *a += s;
#endif
}
K void initialize_wind(int n, const double *state, float *wind) { LOOP(n) wind[i] = float(state[i]); }
K void step_update(int n, double *state, float *wind, const float *dx) {
    LOOP(n) {
        state[i] += double(dx[i]);
        wind[i] = float(state[i]);
    }
}
K void step_change(int n, const double *state, const double *prev, float *dx) {
    LOOP(n) dx[i] = float(state[i] - prev[i]);
}
K void defect_rhs(int n, const float *load, double *r) { LOOP(n) r[i] = load[i]; }
K void defect_vector(int n, const double *r, float *out, bool periodic) {
    LOOP(n) out[i] = (periodic && i == 3 * (n / 4)) ? 0.f : float(r[i]);
}
K void weak_defect(int ne, int n, const Cell *cells, const int *mask, Physics p, const double *x,
                   const double *old, const double *older, double *r) {
    LOOP(ne) {
        const Cell &c = cells[i];
        const Geo &g = c.g;
        // Compute differences before interpolation, using the same affine
        // gradients and metric as the FP32 Oseen operator.
        double du[3][3] = {}, dp[3] = {}, pbar = 0;
        for (int j = 0; j < 4; j++) {
            int id = c.id[j];
            pbar += .25 * x[3 * n + id];
            if (j == 0)
                continue;
            for (int b = 0; b < 3; b++) {
                double gj = g.g[j][b];
                dp[b] += gj * (x[3 * n + id] - x[3 * n + c.id[0]]);
                for (int a = 0; a < 3; a++)
                    du[a][b] += gj * (x[a * n + id] - x[a * n + c.id[0]]);
            }
        }
        double div = du[0][0] + du[1][1] + du[2][2];
        double tcm = 0, rm[4][3] = {}, ps[3] = {};
        for (int q = 0; q < 4; q++) {
            double wind[3] = {}, material[3] = {}, strong[3];
            // Standard degree-two tetrahedron rule, normalized to unit volume.
            constexpr double lo = .13819660112501051518, hi = .58541019662496845446;
            for (int j = 0; j < 4; j++)
                for (int a = 0; a < 3; a++) {
                    int id = a * n + c.id[j];
                    double phi = q == j ? hi : lo;
                    wind[a] += phi * x[id];
                    // BDF2 in difference form, with BDF1 on step 1.
                    material[a] += phi * (p.mass * (x[id] - old[id]) - p.lag * (old[id] - older[id]));
                }
            double den = 36. * p.nu * p.nu * g.m2 + 4. * p.invdt * p.invdt;
            for (int a = 0; a < 3; a++) {
                for (int b = 0; b < 3; b++) {
                    material[a] += du[a][b] * wind[b];
                    den += wind[a] * g.metric[a][b] * wind[b];
                }
                strong[a] = material[a] + dp[a];
            }
            double tau = 1. / sqrt(den);
            tcm += .25 / (tau * g.g2);
            for (int a = 0; a < 3; a++)
                ps[a] += .25 * tau * strong[a];
            for (int j = 0; j < 4; j++) {
                double adv = 0;
                for (int b = 0; b < 3; b++)
                    adv += g.g[j][b] * wind[b];
                for (int a = 0; a < 3; a++)
                    rm[j][a] +=
                        .25 * ((q == j ? hi : lo) * material[a] + p.supg * tau * adv * strong[a]);
            }
        }
        for (int j = 0; j < 4; j++) {
            int id = c.id[j];
            double continuity = .25 * div;
            for (int a = 0; a < 3; a++) {
                continuity += p.pspg * g.g[j][a] * ps[a];
                if (!(mask[id] & (1 << a)))
                    continue;
                double s = rm[j][a] + g.g[j][a] * (p.gd * tcm * div - pbar);
                for (int b = 0; b < 3; b++)
                    s += p.nu * g.g[j][b] * (du[a][b] + du[b][a] - (a == b ? (2. / 3.) * div : 0.));
                add_defect(r + a * n + id, -g.vol * s);
            }
            add_defect(r + 3 * n + id, g.vol * continuity);
        }
    }
}
