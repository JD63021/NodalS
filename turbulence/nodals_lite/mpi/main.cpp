#include "solver.hpp"
#include <iomanip>
#include <fstream>
#include <filesystem>
#include <sstream>
#include <sys/resource.h>

namespace dist {
struct Record {
    std::ostringstream out;
    Record() {out<<std::setprecision(16)<<"{";}
    template<class T> void put(const char* name,T x) {
        require(std::isfinite(double(x)),"nonfinite diagnostic");
        if(out.tellp()>1) out<<',';
        out<<'"'<<name<<"\":"<<x;
    }
    void finish() {if(!rank) std::cout<<"STEP "<<out.str()<<"}"<<std::endl;}
};

void diagnostics(const Mesh& h,const Options& cfg,Record& log) {
    double stats[17]={};
    for(int i=0;i<h.n;i++) for(int port=0;port<2;port++) {
        const double* a=&h.ports[8*i+4*port];
        for(int d=0;d<3;d++) stats[port]+=a[d]*h.u[d*h.m+i];
        stats[2+port]+=h.p[i]*a[3];
        stats[4+port]+=a[3];
    }
    for(size_t q=0;q<h.faces.size();q++) {
        const auto& face=h.faces[q];
        double area=face.area*((face.i<h.n)+(face.j<h.n)+(face.k<h.n))/3.;
        stats[6]+=area;
        stats[7]+=area*h.ws[q].yp;
        stats[8]+=area*h.ws[q].fr*h.ws[q].fr;
        if(cfg.length>0) {
            double shear=0,z=0;
            for(int d=0;d<3;d++) {
                shear+=h.ws[q].beta*h.ws[q].ut[d]*cfg.axis[d];
                z+=cfg.axis[d]*(h.points[face.i][d]+h.points[face.j][d]+h.points[face.k][d])/3.;
            }
            int quarter=std::clamp(int(4*(z-cfg.origin)/cfg.length),0,3);
            stats[9+quarter]+=area;
            stats[13+quarter]+=area*shear;
        }
    }
    reduce(stats,cfg.length>0?17:9);
    require(stats[0]<0,"expected inward net inlet flow");
    log.put("inlet_flux",stats[0]);
    log.put("outlet_flux",stats[1]);
    log.put("outlet_flux_error_pct",100*(stats[1]/(-stats[0])-1));
    log.put("dp",stats[2]/stats[4]-stats[3]/stats[5]);
    log.put("yp",stats[7]/stats[6]);
    log.put("wall_model_shear_kinematic",stats[8]/stats[6]);
    if(cfg.length>0) {
        double u=-stats[0]/stats[4],sum=0;
        for(int q=0;q<4;q++) {
            sum+=stats[13+q];
            if(stats[9+q]>0)
                log.put(("f_wall_q"+std::to_string(q+1)).c_str(),8*stats[13+q]/(u*u*stats[9+q]));
        }
        log.put("f_wall",8*sum/(u*u*stats[6]));
    }
}

void snapshot(const Mesh& h,const std::string& dir,int it) {
    using Fields=std::array<double,7>;
    vector<Fields> local(h.n),all(rank?0:h.nodes.total);
    for(int i=0;i<h.n;i++) local[i]={h.u[i],h.u[i+h.m],h.u[i+2*h.m],h.p[i],h.k[i],h.tau[i],h.nut[i]};
    Ids count(size);
    for(int r=0;r<size;r++) count[r]=h.nodes.begin[r+1]-h.nodes.begin[r];
    MPI_Datatype field;
    MPI_Type_contiguous(7,MPI_DOUBLE,&field);
    MPI_Type_commit(&field);
    MPI_Gatherv(local.data(),h.n,field,all.data(),count.data(),h.nodes.begin.data(),field,0,MPI_COMM_WORLD);
    MPI_Type_free(&field);
    if(!rank) {
        std::string path=dir+"/state"+std::to_string(it);
        std::ofstream file(path+".tmp",std::ios::binary);
        file.exceptions(std::ios::failbit|std::ios::badbit);
        file.write(reinterpret_cast<const char*>(all.data()),all.size()*sizeof(Fields));
        file.close();
        std::filesystem::rename(path+".tmp",path);
    }
}

// Synchronized snapshots outside setup and production timers. PSS counts
// a proportional share of shared mappings. Summed RSS can double-count them.
void memory_sample(const char* phase) {
    MPI_Barrier(MPI_COMM_WORLD);
    long long rss=-1,pss=-1;
    std::string line;
    std::ifstream in("/proc/self/smaps_rollup");
    while(std::getline(in,line)) {
        if(line.rfind("Rss:",0)==0) std::istringstream(line.substr(4))>>rss;
        if(line.rfind("Pss:",0)==0) std::istringstream(line.substr(4))>>pss;
    }
    if(rss<0) {
        std::ifstream status("/proc/self/status");
        while(std::getline(status,line))
            if(line.rfind("VmRSS:",0)==0) std::istringstream(line.substr(6))>>rss;
    }
    struct rusage usage{};
    getrusage(RUSAGE_SELF,&usage);
    long long peak=usage.ru_maxrss;
#ifdef __APPLE__
    peak/=1024;
#endif
    // Rank peaks may occur at different times. Report their sum separately.
    long long local[]={rss,pss,peak,rss<0,pss<0},total[5]{},largest=0;
    MPI_Reduce(local,total,5,MPI_LONG_LONG_INT,MPI_SUM,0,MPI_COMM_WORLD);
    MPI_Reduce(&peak,&largest,1,MPI_LONG_LONG_INT,MPI_MAX,0,MPI_COMM_WORLD);
    if(!rank)
        std::cout<<"MEMORY "<<phase<<" "<<(total[3]?-1:total[0])<<" "
                 <<(total[4]?-1:total[1])<<" "<<total[2]<<" "<<largest<<std::endl;
    MPI_Barrier(MPI_COMM_WORLD);
}

// One batched sum AFTER the production timers. Rank means keep nested
// timings comparable. The existing stage maxima remain available separately.
void pressure_report(Record& log,const Level& root,const PressureStats& stats,
                     double pcg,double correction,bool first) {
    log.put("pr_dot_batches",stats.dot_batches);
    Vec values{pcg,correction,stats.cycle,stats.spmv,stats.check,stats.post,
               stats.wait,stats.dots,stats.coarse_mpi,stats.correction_mpi};
    for(auto l=&root;l;l=l->coarse.get()) {
        values.push_back(l->self_seconds);
        values.push_back(l->wait_seconds);
        if(first) {
            values.push_back(double(l->A.val.size()));
            double stored=double(l->A.val.size());
            if(l->coarse && compact_amg(l->mode))
                stored=double(l->packed.local_count()+l->packed.remote_cols.size()+l->fp64.diag.size());
            values.push_back(stored);
            values.push_back(double(l->A.halo.ghosts.size()));
            values.push_back(double(l->P.val.size()));
            values.push_back(double(l->packed.cols16.size()));
        }
    }
    reduce(values.data(),int(values.size()));
    const char* labels[]={"pr_pcg_s","pr_correction_s","pr_cycle_s","pr_spmv_s","pr_check_s",
                          "pr_post_s","pr_wait_s","pr_dots_s","pr_coarse_mpi_s","pr_corr_mpi_s"};
    size_t i=0;
    for(auto name:labels) log.put(name,values[i++]/size);
    int depth=0;
    for(auto l=&root;l;l=l->coarse.get()) {
        std::string key="pr_l"+std::to_string(depth++);
        log.put((key+"_s").c_str(),values[i++]/size);
        log.put((key+"_wait_s").c_str(),values[i++]/size);
        if(first) {
            log.put((key+"_nnz").c_str(),values[i++]);
            log.put((key+"_stored").c_str(),values[i++]);
            log.put((key+"_ghosts").c_str(),values[i++]);
            log.put((key+"_p_nnz").c_str(),values[i++]);
            log.put((key+"_index16").c_str(),values[i++]);
        }
    }
}

int run(const std::string& dir,bool memory,PressureMode mode,bool profile,int interp_max,
        bool auto_indices,bool batch_dots) {
    if(memory) memory_sample("mpi_init");
    double start=MPI_Wtime();
    Mesh h;
    Options cfg;
    std::ifstream config(dir+"/config");
    cfg.read(config,h.physics);
    h.input(dir+"/rank"+std::to_string(rank),cfg.local);
    Simple solver;
    Transport transport;
    solver.pcg.root.mode=mode;
    solver.pcg.root.interp_max=interp_max;
    solver.pcg.root.packed.auto_indices=auto_indices;
    solver.pcg.batch_dots=batch_dots;
    solver.init(h,cfg);
    if(!cfg.restart) h.project(1.);
    auto& pressure=solver.pcg;
    auto& schur=solver.schur;
    std::array<double,2> base{};
    double setup=global(MPI_Wtime()-start,MPI_MAX);
#ifdef NODALS_MPI_AVX2
    constexpr int avx2=1;
#else
    constexpr int avx2=0;
#endif
    if(!rank) std::cout<<(avx2?"AVX2 assembly (4 SST / 8 BF3 cells)":"Portable assembly")<<std::endl;
    if(!rank) std::cout<<"SETUP "<<setup<<std::endl;
    if(memory) memory_sample("setup");
    for(int step=1;step<=cfg.steps;step++) {
        Record log;
        log.put("it",step);
        double start=MPI_Wtime();
        bool update=(step-1)%cfg.momentum_interval==0;
        h.assemble(false,update,update && cfg.momentum_interval>1);
        h.wall_tau();
        if(step==1) {
            base=h.norms();
            for(auto& b:base) b=std::max(1.e-14,b);
            log.put("base_mom",base[0]);
            log.put("base_cont",base[1]);
        }
        double a=MPI_Wtime();
        schur.update(h);
        solver.predict(h,cfg);
        double b=MPI_Wtime();
        bool refresh=(step-1)%cfg.interval==0;
        if(refresh) pressure.refresh(schur.S,h.orig,step==1);
        else if(cfg.refresh_fine) pressure.refresh_fine(schur.S);
        PressureStats detail;
        PressureStats* stats=profile?&detail:nullptr;
        double c=MPI_Wtime();
        auto ps=pressure.solve(schur.S,solver.rhs,solver.dp,cfg.ptol,cfg.pcap,
                               stats,refresh || cfg.refresh_fine);
        double solved=MPI_Wtime();
        double flow=solver.correct(h,cfg,stats);
        double d=MPI_Wtime();
        h.scalar(0);
        double k_assembled=MPI_Wtime();
        auto ks=transport.solve(h,0,cfg,solver.links);
        double k_solved=MPI_Wtime();
        double kc=transport.change;
        int negk=transport.negative;
        h.scalar(1);
        double tau_assembled=MPI_Wtime();
        auto ts=transport.solve(h,1,cfg,solver.links);
        double tc=transport.change;
        double e=MPI_Wtime();
        h.project(cfg.ur,true);
        double end=MPI_Wtime();
        double timing[]={end-start,a-start,b-a,c-b,d-c,e-d,end-e,
                         k_assembled-d,k_solved-k_assembled,tau_assembled-k_solved,e-tau_assembled,
                         h.bulk_seconds,h.wall_seconds,solved-c,d-solved};
        constexpr int nt=sizeof(timing)/sizeof(timing[0]);
        reduce(timing,nt,MPI_MAX);
        const char* labels[]={"production_seconds","assembly_s","schur_predictor_s","amg_setup_s",
                              "pressure_correction_s","transport_s","projection_s",
                              "k_assembly_s","k_solve_s","tau_assembly_s","tau_solve_s",
                              "bulk_assembly_s","wall_assembly_s","pcg_s","correction_s"};
        static_assert(sizeof(labels)/sizeof(labels[0])==nt);
        for(int j=0;j<nt;j++) log.put(labels[j],timing[j]);
        if(profile) pressure_report(log,pressure.root,detail,solved-c,d-solved,step==1);
        log.put("assembly_avx2",avx2);
        log.put("momentum_refresh",int(update));
        log.put("amg_refresh",int(refresh));
        log.put("amg_interp_max",interp_max);
        log.put("auto_indices",int(auto_indices));
        log.put("batch_dots",int(batch_dots));
        log.put("amg_fp32",int(mode==PressureMode::mixed && bool(pressure.root.coarse)));
        log.put("schur_packed",int(compact_schur(mode) && bool(pressure.root.coarse)));
        log.put("amg_fine_only",int(!refresh && cfg.refresh_fine));
        log.put("momentum_sweeps",cfg.sweeps);
        if(step==1 && !rank) {
            std::cout<<"LEVELS";
            for(auto l=&pressure.root;l;l=l->coarse.get()) std::cout<<" "<<l->A.rows.total;
            std::cout<<std::endl;
        }
        log.put("pcg",ps.it);
        log.put("pressure_true_rtol",ps.rel);
        log.put("k_iterations",ks.it);
        log.put("tau_iterations",ts.it);
        log.put("k_true_rtol",ks.rel);
        log.put("tau_true_rtol",ts.rel);
        log.put("negative_k",negk);
        log.put("negative_tau",transport.negative);
        log.put("tau_limited",transport.limited);
        log.put("flow_change",flow);
        log.put("k_change",kc);
        log.put("tau_change",tc);
        bool candidate=!cfg.fixed && update && step>=20 && std::max({flow,kc,tc})<cfg.outer;
        bool converged=false;
        if(step==1 || step%cfg.report==0 || step==cfg.steps || candidate) {
            double before=MPI_Wtime();
            h.assemble();
            auto norms=h.norms();
            log.put("nonlinear_mom_abs",norms[0]);
            log.put("nonlinear_cont_abs",norms[1]);
            log.put("nonlinear_mom",norms[0]/base[0]);
            log.put("nonlinear_cont",norms[1]/base[1]);
            diagnostics(h,cfg,log);
            log.put("diagnostic_seconds",global(MPI_Wtime()-before,MPI_MAX));
            converged=candidate && (cfg.global_tol<0 ||
                std::max(norms[0]/base[0],norms[1]/base[1])<=cfg.global_tol);
        }
        bool last=converged || step==cfg.steps;
        bool save=last || (cfg.checkpoint && step%cfg.checkpoint==0);
        bool vtu=cfg.vtu && (last || step%cfg.vtu==0);
        if(memory && step==1) memory_sample("first_step");
        if(memory && last) memory_sample("last_step");
        if(save || vtu) snapshot(h,dir,step);
        if(memory && last) memory_sample("after_output");
        log.put("checkpoint",int(save));
        log.put("vtu",int(vtu));
        log.put("converged",int(converged));
        if(last) {
            struct rusage usage{};
            getrusage(RUSAGE_SELF,&usage);
            log.put("max_rank_rss_kib",global(usage.ru_maxrss,MPI_MAX));
        }
        log.finish();
        if(last) break;
    }
    return 0;
}
} // namespace dist

int main(int argc,char** argv) {
    MPI_Init(&argc,&argv);
    MPI_Comm_size(MPI_COMM_WORLD,&dist::size);
    MPI_Comm_rank(MPI_COMM_WORLD,&dist::rank);
    try {
        dist::require(argc>=2,"expected prepared partition directory");
        bool memory=false,profile=false,auto_indices=false,batch_dots=false;
        auto mode=dist::PressureMode::baseline;
        int interp_max=4;
        for(int i=2;i<argc;i++) {
            std::string arg=argv[i];
            if(arg=="--memory") memory=true;
            else if(arg=="--pressure-profile") profile=true;
            else if(arg=="--auto-indices") auto_indices=true;
            else if(arg=="--batch-dots") batch_dots=true;
            else if(arg=="--amg-interp-max" && i+1<argc) {
                std::string value=argv[++i];
                dist::require(value.size()==1 && value[0]>='1' && value[0]<='4',
                              "expected AMG interpolation cap between 1 and 4");
                interp_max=value[0]-'0';
            } else if(arg=="--pressure-mode" && i+1<argc) {
                std::string choice=argv[++i];
                if(choice=="baseline") mode=dist::PressureMode::baseline;
                else if(choice=="overlap") mode=dist::PressureMode::overlap;
                else if(choice=="compact") mode=dist::PressureMode::compact;
                else if(choice=="schur") mode=dist::PressureMode::schur;
                else if(choice=="mixed") mode=dist::PressureMode::mixed;
                else throw std::runtime_error("unknown pressure mode");
            } else throw std::runtime_error("unknown worker argument "+arg);
        }
        dist::require(!auto_indices || dist::compact_amg(mode),
                      "automatic packed indices require compact, schur or mixed");
        dist::run(argv[1],memory,mode,profile,interp_max,auto_indices,batch_dots);
    } catch(const std::exception& e) {
        std::cerr<<"NodalS MPI rank "<<dist::rank<<": "<<e.what()<<std::endl;
        MPI_Abort(MPI_COMM_WORLD,1);
        return 1;
    }
    MPI_Finalize();
    return 0;
}
