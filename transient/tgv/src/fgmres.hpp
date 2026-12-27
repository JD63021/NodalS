// Restarted flexible right GMRES. Z stores the actual preconditioner outputs.
// Two batched classical Gram-Schmidt passes, one small host transfer/column.
K void dots(int n, int count, const float *V, const float *w, double *H) {
#ifdef __CUDACC__
    int j = blockIdx.x;
#else
    for (int j = 0; j < count; j++)
#endif
    {
        double s = 0;
#ifdef __CUDACC__
        for (int i = threadIdx.x; i < n; i += blockDim.x)
#else
        for (int i = 0; i < n; i++)
#endif
            s += double(V[j * n + i]) * w[i];
#ifdef __CUDACC__
        s = sum128(s);
        if (threadIdx.x == 0)
#endif
            H[j] = s;
    }
}
#ifdef __CUDACC__
#define DOTS(n, k, V, w, H)                                                                             \
    do {                                                                                                \
        dots<<<k, 128>>>(n, k, V, w, H);                                                                \
        ck(cudaGetLastError());                                                                         \
    } while (0)
#else
#define DOTS(n, k, V, w, H) dots(n, k, V, w, H)
#endif
K void combine(int n, int count, const float *V, float *x, const double *h, float sign) {
    LOOP(n) {
        double v = 0;
        for (int j = 0; j < count; j++)
            v += V[j * n + i] * h[j];
        x[i] = float(x[i] + sign * v);
    }
}
K void scale(int n, const float *x, float *y, float f) { LOOP(n) y[i] = f * x[i]; }
K void sub_vec(int n, const float *x, const float *y, float *z) { LOOP(n) z[i] = x[i] - y[i]; }
struct Norms {
    double mom, cont;
    double total() const { return std::hypot(mom, cont); }
};
struct Krylov {
    Preconditioner &pc;
    int N, m;
    Buf<float> V, Z, w, a, z;
    Buf<double> column;
    std::vector<double> H, h, c, s, g;
#ifdef __CUDACC__
    cudaGraphExec_t executable = nullptr;
    ~Krylov() {
        if (executable)
            cudaGraphExecDestroy(executable);
    }
#endif
    Krylov(Preconditioner &p)
        : pc(p), N(4 * p.n), m(p.o.restart), V(N * (m + 1)), Z(N * m), w(N), a(N), z(N),
          column(2 * m + 1), H(m * (m + 1)), h(2 * m + 1), c(m), s(m), g(m + 1) {}
    Norms norms(const float *x) {
        int k = 3 * pc.n;
        SINGLE(pcg_dot, k, x, x, nullptr, nullptr, column.p);
        SINGLE(pcg_dot, pc.n, x + k, x + k, nullptr, nullptr, column.p + 1);
        double v[2];
#ifdef __CUDACC__
        ck(cudaMemcpy(v, column.p, sizeof(v), cudaMemcpyDeviceToHost));
#else
        std::copy_n(column.p, 2, v);
#endif
        if (!std::isfinite(v[0] + v[1]))
            throw std::runtime_error("nonfinite residual");
        return {sqrt(v[0]), sqrt(v[1])};
    }
    Norms residual(const float *b, const float *x) {
        RUN(apply_op, N, pc.h, x, w.p);
        RUN(sub_vec, N, b, w.p, w.p);
        return norms(w.p);
    }
    void precondition_and_apply() {
        pc.apply(a.p, z.p);
        RUN(apply_op, N, pc.h, z.p, w.p);
    }
    void action(int j) {
        RUN(smp::assign<float>, N, a.p, V.p + j * N);
#ifdef __CUDACC__
        if (pc.o.graph) {
            // Compiled with --default-stream per-thread. Capture once using
            // fixed workspace addresses. Matrix values may change in place.
            if (!executable) {
                cudaGraph_t graph;
                ck(cudaStreamBeginCapture(cudaStreamPerThread, cudaStreamCaptureModeThreadLocal));
                precondition_and_apply();
                ck(cudaStreamEndCapture(cudaStreamPerThread, &graph));
                ck(cudaGraphInstantiate(&executable, graph, 0));
                ck(cudaGraphDestroy(graph));
            }
            ck(cudaGraphLaunch(executable, cudaStreamPerThread));
        } else
#endif
            precondition_and_apply();
        RUN(smp::assign<float>, N, Z.p + j * N, z.p);
    }
    // b is the frozen nonlinear defect. Solve for an increment from zero.
    int solve(const float *b, float *dx, double beta, double &rel) {
        int count = 0;
        double b0 = beta, tol = b0 * pc.o.linear_tol;
        RUN(smp::zero<float>, N, dx);
        RUN(smp::assign<float>, N, w.p, b);
        while (beta > tol && count < pc.o.cap) {
            RUN(scale, N, w.p, V.p, float(1. / beta));
            std::fill(g.begin(), g.end(), 0.);
            g[0] = beta;
            int used = 0;
            for (int j = 0; j < m && count < pc.o.cap; j++) {
                action(j);
                for (int pass = 0; pass < 2; pass++) {
                    double *dst = column.p + pass * m;
                    DOTS(N, j + 1, V.p, w.p, dst);
                    RUN(combine, N, j + 1, V.p, w.p, dst, -1.f);
                }
                SINGLE(pcg_dot, N, w.p, w.p, nullptr, nullptr, column.p + 2 * m);
                column.get(h.data());
                double *r = H.data() + j * (m + 1);
                for (int i = 0; i <= j; i++)
                    r[i] = h[i] + h[m + i];
                double sub = r[j + 1] = sqrt(h[2 * m]);
                for (int i = 0; i < j; i++) {
                    double t = c[i] * r[i] + s[i] * r[i + 1];
                    r[i + 1] = c[i] * r[i + 1] - s[i] * r[i];
                    r[i] = t;
                }
                double hyp = std::hypot(r[j], sub);
                if (!(hyp > 0 && std::isfinite(hyp)))
                    throw std::runtime_error("FGMRES breakdown");
                c[j] = r[j] / hyp;
                s[j] = sub / hyp;
                r[j] = hyp;
                r[j + 1] = 0;
                g[j + 1] = -s[j] * g[j];
                g[j] *= c[j];
                used = j + 1;
                count++;
                if (std::abs(g[j + 1]) <= tol || sub <= 1.e-30)
                    break;
                if (j + 1 < m) {
                    RUN(scale, N, w.p, V.p + (j + 1) * N, float(1. / sub));
                }
            }
            for (int i = used - 1; i >= 0; i--) {
                for (int j = i + 1; j < used; j++)
                    g[i] -= H[j * (m + 1) + i] * g[j];
                g[i] /= H[i * (m + 1) + i];
            }
            std::copy_n(g.data(), used, h.data());
            column.set(h.data());
            RUN(combine, N, used, Z.p, dx, column.p, 1.f);
            beta = residual(b, dx).total(); // true linear residual, every restart
        }
        rel = beta / b0;
        return count;
    }
};
