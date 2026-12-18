// Included inside namespace smp. All measured work uses the default stream.
// Boundaries are recorded in order. No synchronization is inserted between stages.
// Collect only after the original end-of-SIMPLE synchronization.
struct Perf6Trace {
    enum Stage { Predictor, Sweeps, PressureRhs, VCycle, SchurMv, PcgVectors,
                 PcgReductions, TruePressure, Correction, FinalNorms, Count };
#ifdef __CUDACC__
    using Stamp = cudaEvent_t;
#else
    using Stamp = Clock::time_point;
#endif
    std::vector<Stamp> stamps;
    std::vector<int> stage;
    size_t used=0;
    void clear() {
#ifdef __CUDACC__
        for (auto p: stamps) if (p) cudaEventDestroy(p);
#endif
        stamps.clear(); stage.clear(); used=0;
    }
    ~Perf6Trace(){clear();}
    // This solver configuration runs one SIMPLE pass per outer iteration.
    void configure(int cap) {
        clear();
        if(cap<0) throw std::runtime_error("Invalid PERF6 PCG cap");
        if(cap==0) return;
        const size_t n=16+size_t(cap)*7;
        stamps.resize(n); stage.resize(n);
#ifdef __CUDACC__
        for(auto &p: stamps) ck(cudaEventCreate(&p));
#endif
    }
    void stamp(int section) {
        if(stamps.empty()) return;
        if(used>=stamps.size()) throw std::runtime_error("PERF6 event capacity exceeded");
        stage[used]=section;
#ifdef __CUDACC__
        ck(cudaEventRecord(stamps[used],0));
#else
        stamps[used]=Clock::now();
#endif
        ++used;
    }
    void begin(){used=0;stamp(-1);}
    void collect(double *out,int len) {
        if(!out || len!=Count || used<2) throw std::runtime_error("Missing PERF6 timing data");
        std::fill_n(out,Count,0.);
        for(size_t i=1;i<used;i++) {
#ifdef __CUDACC__
            float ms=0;
            ck(cudaEventElapsedTime(&ms,stamps[i-1],stamps[i]));
            out[stage[i]]+=.001*ms;
#else
            out[stage[i]]+=std::chrono::duration<double>(stamps[i]-stamps[i-1]).count();
#endif
        }
    }
};
static Perf6Trace p6trace;
