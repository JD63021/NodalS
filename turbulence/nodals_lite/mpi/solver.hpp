#pragma once
#include "fem.hpp"

namespace dist {
struct Options {
    bool local,refresh_fine;
    int k_sweeps,tau_sweeps,momentum_interval;
    int steps,fixed,sweeps,pcap,scap,interval,smoothing,report,checkpoint,vtu,restart;
    double ur,flow,damp,alpha,ptol,stol,outer,global_tol,omega;
    double origin=0,length=0;
    Triple axis{};
    void read(std::ifstream& in,tet::Params& p) {
        std::string version;
        in >> version >> local >> k_sweeps >> tau_sweeps >> refresh_fine >> momentum_interval;
        require(in && version=="MPI3" && momentum_interval>=1 && ((k_sweeps==0 && tau_sweeps==0) ||
                (k_sweeps>0 && tau_sweeps>0)),"incompatible MPI case or sweep counts");
        in >> steps >> fixed >> sweeps >> pcap >> scap >> interval >> smoothing
           >> report >> checkpoint >> vtu >> restart
           >> ur >> flow >> damp >> alpha >> ptol >> stol >> outer >> global_tol >> omega
           >> p.nu >> p.gd >> p.supg >> p.pspg >> p.formulation
           >> origin >> length >> axis[0] >> axis[1] >> axis[2];
        p.bf=1;
        require(bool(in) && interval>0 && report>0 && steps>0,"bad configuration");
    }
};

// Exchange changed interface nodes after one local pass or one global color.
struct ColorSync {
    Ids from,to;
    vector<Triple> send,recv;
    Vec scalar_send,scalar_recv;
    Exchange plan;
    ColorSync(const Mesh& h,int color) {
        Ids ns(size),nr(size);
        auto& a=h.halo;
        for(int p=0;p<size;p++) {
            for(int q=a.plan.send[p];q<a.plan.send[p+1];q++) {
                int i=a.export_ids[q];
                if(h.color[i]==color) {from.push_back(i);ns[p]++;}
            }
            for(int q=a.plan.recv[p];q<a.plan.recv[p+1];q++) {
                int i=h.n+q;
                if(h.color[i]==color) {to.push_back(i);nr[p]++;}
            }
        }
        send.resize(from.size());
        recv.resize(to.size());
        scalar_send.resize(from.size());
        scalar_recv.resize(to.size());
        plan=Exchange(ns,nr);
    }
    void sync(Mesh& h) {
        for(size_t j=0;j<from.size();j++) for(int d=0;d<3;d++)
            send[j][d]=h.u[d*h.m+from[j]];
        plan.move(send.data(),recv.data());
        for(size_t j=0;j<to.size();j++) for(int d=0;d<3;d++)
            h.u[d*h.m+to[j]]=recv[j][d];
    }
    void sync(Vec& field) {
        for(size_t j=0;j<from.size();j++) scalar_send[j]=field[from[j]];
        plan.move(scalar_send.data(),scalar_recv.data());
        for(size_t j=0;j<to.size();j++) field[to[j]]=scalar_recv[j];
    }
};

struct Simple {
    Schur schur;
    Pressure pcg;
    vector<ColorSync> links;
    Vec u0,p0,forcing,rhs,dp;
    Ids correction_index;
    using FlowNode=std::array<double,4>;
    vector<FlowNode> flow_send,flow_recv;
    void init(Mesh& h,const Options& cfg) {
        h.assemble(true);
        h.scalar(3);
        schur.build(h);
        if(pcg.root.mode!=PressureMode::baseline) {
            // Every pressure neighbor belongs to the wider Schur stencil.
            // Use its halo mapping, not a prefix of the Schur ghost list.
            correction_index.resize(h.m);
            for(int j=0;j<h.m;j++) correction_index[j]=schur.S.halo.local(h.halo.gid(j));
            flow_send.resize(h.halo.export_ids.size());
            flow_recv.resize(h.halo.ghosts.size());
        }
        pcg.root.sweeps=cfg.smoothing;
        pcg.root.omega=cfg.omega;
        for(int i=0;i<int(h.colors.size());i++) links.emplace_back(h,i);
        forcing.resize(3*h.m);
        rhs.resize(h.n);
    }
    void predict(Mesh& h,const Options& cfg) {
        u0=h.u;
        p0=h.p;
        for(int i=0;i<3*h.m;i++) forcing[i]=h.f[i]-h.G.apply(i,h.p);
        for(int sweep=0;sweep<cfg.sweeps;sweep++) {
            for(size_t c=0;c<h.colors.size();c++) {
                for(int i:h.colors[c]) {
                    Triple r;
                    for(int a=0;a<3;a++) {
                        int j=a*h.m+i;
                        r[a]=forcing[j]-h.A.apply(j,h.u);
                    }
                    for(int a=0;a<3;a++) {
                        double v=0;
                        for(int d=0;d<3;d++) v+=schur.raw[i][3*a+d]*r[d];
                        h.u[a*h.m+i]+=cfg.damp*v;
                    }
                }
                links[c].sync(h);
            }
        }
        // Inlet columns remain in the operators. Prescribed velocities never
        // change, so the boundary actions enter the residual exactly once.
        for(int i=0;i<h.n;i++) rhs[i]=h.D.apply(i,h.u)-h.C.apply(i,h.p);
    }
    void sync_flow(Mesh& h) {
        for(size_t q=0;q<flow_send.size();q++) {
            int i=h.halo.export_ids[q];
            flow_send[q]={h.u[i],h.u[h.m+i],h.u[2*h.m+i],h.p[i]};
        }
        h.halo.plan.move(flow_send.data(),flow_recv.data());
        for(size_t q=0;q<flow_recv.size();q++) {
            int i=h.n+int(q);
            for(int a=0;a<3;a++) h.u[a*h.m+i]=flow_recv[q][a];
            h.p[i]=flow_recv[q][3];
        }
    }
    double correct(Mesh& h,const Options& cfg,PressureStats* stats=nullptr) {
        bool fast=pcg.root.mode!=PressureMode::baseline;
        if(!fast) {
            double t=stats?MPI_Wtime():0.;
            h.halo.sync(dp);
            if(stats) stats->correction_mpi+=MPI_Wtime()-t;
        }
        double sums[2]={};
        for(int i=0;i<h.n;i++) {
            if(!h.inlet[i]) {
                Triple t{};
                if(fast) {
                    // bt contains the same static gradient components in
                    // scalar graph order. Load each corrected pressure once.
                    for(int q=h.C.row[i];q<h.C.row[i+1];q++) {
                        double value=dp[correction_index[h.C.col[q]]];
                        for(int a=0;a<3;a++) t[a]+=schur.bt[q][a]*value;
                    }
                } else {
                    for(int a=0;a<3;a++) {
                        int r=a*h.m+i;
                        for(int q=h.G.row[r];q<h.G.row[r+1];q++)
                            t[a]+=h.staticG[q]*dp[h.G.col[q]];
                    }
                }
                for(int a=0;a<3;a++) {
                    double v=0;
                    for(int d=0;d<3;d++) v+=schur.Q[i][3*a+d]*t[d];
                    h.u[a*h.m+i]-=cfg.alpha*v;
                }
            }
            h.p[i]+=cfg.alpha*dp[i];
            auto relax=[&](double& y,double old) {
                double change=y-old;
                sums[0]+=change*change;
                sums[1]+=y*y;
                y=old+cfg.flow*change;
            };
            for(int a=0;a<3;a++) relax(h.u[a*h.m+i],u0[a*h.m+i]);
            relax(h.p[i],p0[i]);
        }
        double t=stats?MPI_Wtime():0.;
        if(fast) sync_flow(h);
        else {
            for(auto& link:links) link.sync(h);
            h.halo.sync(h.p);
        }
        reduce(sums,2);
        if(stats) stats->correction_mpi+=MPI_Wtime()-t;
        return std::sqrt(sums[0]/std::max(sums[1],1.e-60));
    }
};

struct Transport {
    Vec r,r0,v,p,s,t,ph,sh,y,inv;
    double change=0;
    int negative=0,limited=0;
    // Corrections are zero at essential nodes. Initial and final residuals
    // use the full matrix acting on the field, including prescribed values.
    SolveInfo solve(Mesh& h,int mode,const Options& cfg,vector<ColorSync>& links) {
        int n=h.n;
        int passes=mode?cfg.tau_sweeps:cfg.k_sweeps;
        auto& old=mode?h.tau:h.k;
        y=old;
        inv.assign(n,0.);
        if(!passes) for(Vec* x:{&r,&r0,&v,&p,&s,&t,&ph,&sh}) x->assign(n,0.);
        double initial=0;
        for(int i=0;i<n;i++) if(!h.inlet[i] && !(mode && h.wall[i])) {
            double d=h.M.v[h.diagonal[i]];
            require(d>0 && std::isfinite(d),"invalid transport diagonal");
            inv[i]=1./d;
            double residual=h.load[i]-h.M.apply(i,y);
            initial+=residual*residual;
            if(!passes) r0[i]=r[i]=residual;
        }
        int it=0;
        if(passes) {
            // In-place forward GS on owned rows. In local order, remote
            // values stay frozen for one pass, then all ranks exchange.
            for(;it<passes;it++) for(size_t c=0;c<h.colors.size();c++) {
                for(int i:h.colors[c]) if(inv[i])
                    y[i]+=inv[i]*(h.load[i]-h.M.apply(i,y));
                links[c].sync(y);
            }
        } else {
            it=bicgstab(h,cfg,global(initial));
            h.halo.sync(y);
        }
        return finish(h,mode,cfg,it,initial);
    }
    int bicgstab(Mesh& h,const Options& cfg,double b2) {
        int n=h.n;
        auto apply=[&](Vec& x,Vec& z) {
            h.halo.sync(x);
            for(int i=0;i<n;i++) z[i]=inv[i]?h.M.apply(i,x):0.;
        };
        double threshold=cfg.stol*cfg.stol*b2;
        double rho=b2,prev=1,alpha=1,w=1;
        int it=0;
        while(it<cfg.scap && std::abs(rho)>1.e-300) {
            double beta=it?(rho/prev)*(alpha/w):0.;
            for(int i=0;i<n;i++) {
                p[i]=r[i]+beta*(p[i]-w*v[i]);
                ph[i]=p[i]*inv[i];
            }
            apply(ph,v);
            double d=dot(r0,v,n);
            if(std::abs(d)<1.e-300) break;
            alpha=rho/d;
            for(int i=0;i<n;i++) {
                s[i]=r[i]-alpha*v[i];
                sh[i]=s[i]*inv[i];
                y[i]+=alpha*ph[i];
            }
            it++;
            if(dot(s,s,n)<=threshold) break;
            apply(sh,t);
            double a[2]={};
            for(int i=0;i<n;i++) {a[0]+=s[i]*t[i];a[1]+=t[i]*t[i];}
            reduce(a,2);
            if(a[1]<1.e-300) break;
            w=a[0]/a[1];
            if(std::abs(w)<1.e-300) break;
            double b[2]={};
            for(int i=0;i<n;i++) {
                y[i]+=w*sh[i];
                r[i]=s[i]-w*t[i];
                b[0]+=r[i]*r[i];
                b[1]+=r0[i]*r[i];
            }
            reduce(b,2);
            if(b[0]<=threshold) break;
            prev=rho;
            rho=b[1];
        }
        return it;
    }
    SolveInfo finish(Mesh& h,int mode,const Options& cfg,int it,double initial) {
        int n=h.n;
        auto& old=mode?h.tau:h.k;
        double sums[6]={};
        sums[5]=initial;
        for(int i=0;i<n;i++) {
            if(inv[i]) {
                double residual=h.load[i]-h.M.apply(i,y);
                sums[0]+=residual*residual;
            }
        }
        // Measure the true linear residual before any candidate is limited.
        for(int i=0;i<n;i++) {
            if(inv[i]) {
                sums[3]+=y[i]<(mode?1.e-8:1.e-12);
                if(mode) {
                    double lo=std::max(1.e-8,old[i]*.5),hi=std::min(1.e4,old[i]*2);
                    sums[4]+=y[i]<lo || y[i]>hi;
                    y[i]=std::min(hi,std::max(lo,y[i]));
                } else y[i]=std::max(1.e-12,y[i]);
            }
            double diff=y[i]-old[i];
            sums[1]+=diff*diff;
            sums[2]+=old[i]*old[i];
            old[i]+=cfg.ur*diff;
        }
        h.halo.sync(old);
        reduce(sums,6);
        change=std::sqrt(sums[1]/sums[2]);
        negative=int(sums[3]);
        limited=int(sums[4]);
        return {it,sums[5]?std::sqrt(sums[0]/sums[5]):0.};
    }
};
} // namespace dist
