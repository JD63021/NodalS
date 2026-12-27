#include <string>
#ifdef __CUDACC__
#include <cuda_runtime.h>
#ifdef SMP_PMIS
#include "pmis_adapter.hpp"
#endif
#endif
#include "buffers.hpp"
#include "block_schur.hpp"
#include "blocks.hpp"
#include "geometry.hpp"
#include "assembly.hpp"
#include "defect.hpp"
#include "simple.hpp"
#include "monolithic.hpp"
#include "fgmres.hpp"

using Trace = int (*)(int, int, double, double, double, int, double);
using Report = int (*)(int, const double *, const double *);
static std::vector<Cell> build_cells(Mesh m) {
    std::vector<Cell> cells(m.ne);
    for (int e = 0; e < m.ne; e++) {
        Cell &c = cells[e];
        V xyz[4];
        for (int i = 0; i < 4; i++) {
            c.id[i] = m.tet[e * 4 + i];
            for (int j = 0; j < 3; j++)
                xyz[i][j] = m.xyz[3 * c.id[i] + j];
            c.id[i] = m.dof[c.id[i]]; // merge opposite faces, edges and corners after geometry lookup
        }
        if (!tet::geometry(xyz, c.g))
            throw std::runtime_error("inverted or flat tetrahedron");
        std::copy_n(m.slot + 16 * e, 16, c.slot);
    }
    return cells;
}
static void build(const Mesh &m, Simple &pc, const Cell *cells, Physics phys, const float *x) {
    RUN(smp::zero<float>, pc.mat.n, pc.mat.p);
    RUN(smp::zero<float>, pc.B.n, pc.B.p);
#ifdef __CUDACC__
    assemble<<<(m.ne + 7) / 8, 128>>>(m.ne, cells, pc.h, phys, x);
    ck(cudaGetLastError());
#else
    assemble(m.ne, cells, pc.h, phys, x);
#endif
    if (pc.o.periodic) {
        RUN(pin_pressure, m.n, pc.h);
    }
    RUN(finalize, m.n, pc.h, pc.raw.p, pc.sym.p, pc.bad.p);
}
extern "C" int tgv_run(Mesh m, Options o, int count, Plan *plan, Report report, Trace trace,
                       char *message, int length) {
    try {
#ifndef SMP_PMIS
        if (o.pmis)
            throw std::runtime_error("PMIS requires CUDA PMIS build");
#endif
        smp::peak_bytes = smp::live_bytes;
        int N = 4 * m.n;
        Buf<Cell> cells(m.ne, build_cells(m).data());
        Buf<float> x(N), load(N, m.load), defect(N), dx(N);
        std::vector<double> state(N);
        Buf<double> precise(N, m.initial), previous(N), older(N), res(N);
        RUN(initialize_wind, N, precise.p, x.p);
        Preconditioner pc(m, o, count, plan, cells.p);
        Krylov solver(pc);
#ifdef __CUDACC__
        auto report_memory = [](const char *stage) {
            size_t remaining, capacity;
            ck(cudaMemGetInfo(&remaining, &capacity));
            printf("CUDA %s | solver buffers %.1f MiB | device used %.1f MiB | free %.1f MiB\n",
                   stage, smp::live_bytes / 1048576., (capacity - remaining) / 1048576.,
                   remaining / 1048576.);
            fflush(stdout);
        };
        report_memory("after allocation");
#endif
        Physics phys{o.nu, 1.f / o.dt, o.supg, o.pspg, o.gd, 1.f / o.dt, 0.f};
        double norm0 = solver.norms(load.p).total();

        bool upgrade = false;
        for (int step = 1; step <= o.steps; step++) {
            auto start = smp::Clock::now();
            // Both history levels stay immutable during all Picard corrections.
            // The loop advances only after acceptance. The history buffers
            // are outside the captured preconditioner graph.
            std::swap(older.p, previous.p);
            RUN(smp::assign<double>, N, previous.p, precise.p);
            if (o.order == 2 && step == 2) {
                phys.mass = 1.5f * phys.invdt;
                phys.lag = .5f * phys.invdt;
                upgrade = true;
            }
            int j = 0, iterations = 0;
            Norms r{};
            double worst = 0, start_norm = 0, ratio = 0;
            int last_it = 0;
            double last_rel = 0;
            for (;; j++) {
                RUN(defect_rhs, N, load.p, res.p);
                RUN(weak_defect, m.ne, m.n, cells.p, pc.mask.p, phys, precise.p, previous.p, older.p,
                    res.p);
                RUN(defect_vector, N, res.p, defect.p, bool(o.periodic));
                r = solver.norms(defect.p);
                if (j == 0)
                    start_norm = r.total();
                // The unforced periodic problem has zero external load. Scale the
                // two reporting columns by the initial defect of step one.
                if (step == 1 && j == 0 && norm0 == 0) {
                    norm0 = start_norm;
                    if (!(norm0 > 0))
                        throw std::runtime_error("zero load and initial defect");
                }
                ratio = start_norm > 0 ? r.total() / start_norm : 0.;
                if (trace(step, j, r.mom / norm0, r.cont / norm0, ratio, last_it, last_rel))
                    throw std::runtime_error("iteration callback stopped run");
                if (ratio <= o.picard_rtol)
                    break;
                if (j >= o.picard)
                    throw std::runtime_error("Picard cap at step " + std::to_string(step) +
                                             " (step not accepted), step rtol achieved " +
                                             std::to_string(ratio));
                build(m, pc, cells.p, phys, x.p);
                pc.setup(upgrade);
                upgrade = false;
                double rel;
                int it = solver.solve(defect.p, dx.p, r.total(), rel);
                last_it = it;
                last_rel = rel;
                iterations += it;
                worst = std::max(worst, rel);
                if (o.verbose || (m.n == 128 * 128 * 128 && step <= 2)) {
                    printf("  step %d Picard %d  mom %.3e  cont %.3e  before_rel %.3e  FGMRES %d  "
                           "true_rel %.3e\n",
                           step, j + 1, r.mom / norm0, r.cont / norm0, ratio, it, rel);
                    fflush(stdout);
                }
                if (rel > o.linear_tol)
                    throw std::runtime_error("FGMRES cap at step " + std::to_string(step) +
                                             ", true relative residual " + std::to_string(rel));
                RUN(step_update, N, precise.p, x.p, dx.p);
            }
            RUN(step_change, N, precise.p, previous.p, dx.p);
            double change = solver.norms(dx.p).mom / std::max(solver.norms(x.p).mom, 1.e-30);
            auto seconds = smp::elapsed(start);
            precise.get(state.data());
#ifdef __CUDACC__
            if (step == 2)
                report_memory("after step 2");
#endif
            double stats[] = {double(j),
                              double(iterations),
                              worst,
                              r.mom / norm0,
                              r.cont / norm0,
                              change,
                              seconds,
                              smp::peak_bytes / (1024. * 1024.),
                              pc.coupled ? double(pc.coupled->builds) : 0.,
                              pc.coupled ? double(pc.coupled->calls) : 0.,
                              start_norm,
                              r.total(),
                              ratio};
            if (report(step, state.data(), stats))
                throw std::runtime_error("output callback failed");
        }
        return 0;
    } catch (const std::exception &e) {
        snprintf(message, length, "%s", e.what());
        return 1;
    }
}
