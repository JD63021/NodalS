#pragma once
#include "pressure_ops.hpp"

namespace dist {
// Deterministic priorities use the original mesh IDs, including on coarse grids.
inline uint32_t priority(uint32_t x) {
    x+=0x9e3779b9u;
    x=(x^(x>>16))*0x7feb352du;
    x=(x^(x>>15))*0x846ca68bu;
    return x^(x>>16);
}

template<class T> struct CycleData {
    vector<T> diag,weight,b,x,residual,tmp;
    PackedValues<T> coeff;
    void resize(int n) {
        b.resize(n);
        x.resize(n);
        residual.resize(n);
    }
};

struct Level {
    Matrix A,P,R,AP;
    PressureMode mode=PressureMode::baseline;
    PressureRows rows,prolong,restrict_rows;
    SymmetricSweep packed;
    double self_seconds=0,wait_seconds=0;
    Product ap,rap;
    CycleData<double> fp64;
    CycleData<float> fp32;
    vector<float> p32,r32;
    Vec dense,work;
    bool finest=true;
    int interp_max=4;
    std::unique_ptr<Level> coarse;
    int sweeps=2;
    double omega=1;

    // Parallel maximal independent set on the symmetric strength graph.
    // Non-seeds join their strongest adjacent seed, including remote ones.
    Ids interpolation(Ids ids) {
        const auto& diag=fp64.diag;
        const auto& weight=fp64.weight;
        require(interp_max>=1 && interp_max<=4,"invalid AMG interpolation cap");
        int n=A.rows.n;
        A.halo.sync_items(ids);
        Vec peak(n);
        for(int i=0;i<n;i++) for(int k=A.ptr[i];k<A.ptr[i+1];k++)
            if(A.col[k]!=i) peak[i]=std::max(peak[i],std::abs(A.val[k]));
        A.halo.sync(peak);
        vector<Ids> graph(n);
        for(int i=0;i<n;i++) for(int k=A.ptr[i];k<A.ptr[i+1];k++) {
            int j=A.col[k];
            if(j!=i && std::abs(A.val[k])>=0.15*std::min(peak[i],peak[j]))
                graph[i].push_back(k);
        }
        Ids state(A.halo.width()),selected;
        for(;;) {
            selected.clear();
            for(int i=0;i<n;i++) if(!state[i]) {
                bool winner=true;
                for(int k:graph[i]) {
                    int j=A.col[k];
                    if(!state[j] && priority(ids[j])>priority(ids[i])) {
                        winner=false;
                        break;
                    }
                }
                if(winner) selected.push_back(i);
            }
            for(int i:selected) state[i]=1;
            A.halo.sync_items(state);
            int left=0;
            for(int i=0;i<n;i++) if(!state[i]) {
                for(int k:graph[i]) if(state[A.col[k]]==1) {state[i]=-1;break;}
                if(!state[i]) left++;
            }
            if(!global(left)) break;
            A.halo.sync_items(state);
        }
        Ids seeds,group(n,-1),key=ids;
        for(int i=0;i<n;i++) if(state[i]==1) {
            group[i]=seeds.size();
            seeds.push_back(ids[i]);
        }
        Layout c(seeds.size());
        require(c.total>0 && c.total<A.rows.total,"AMG coarsening stalled");
        for(int& g:group) if(g>=0) g+=c.first;
        A.halo.sync_items(group);
        for(int i=0;i<n;i++) if(state[i]<0) {
            double best=-1;
            int pick=-1;
            for(int k:graph[i]) {
                int j=A.col[k];
                double strength=std::abs(A.val[k]);
                if(state[j]==1 && (strength>best || (strength==best && ids[j]<ids[pick]))) {
                    pick=j;
                    best=strength;
                }
            }
            require(pick>=0,"uncovered aggregate");
            group[i]=group[pick];
            key[i]=ids[pick];
        }
        A.halo.sync_items(group);

        A.halo.sync_items(key);

        // One damped Jacobi smoothing of the tentative indicator functions.
        // Limit fill and put the discarded row sum back on the home aggregate.
        double bound=0;
        for(int i=0;i<n;i++) bound=std::max(bound,omega/(weight[i]*diag[i]));
        double damping=.9/global(bound,MPI_MAX);
        // Use original seed IDs for tie breaks. A partition renumbers coarse
        // variables, which must not affect truncation on symmetric meshes.
        struct Pair {int first; double second; int id;};
        vector<Pair> entries;
        for(int i=0;i<n;i++) {
            entries.clear();
            for(int k=A.ptr[i];k<A.ptr[i+1];k++)
                entries.push_back({group[A.col[k]],-damping*A.val[k]/diag[i],key[A.col[k]]});
            std::sort(entries.begin(),entries.end(),[](Pair a,Pair b) {
                return a.id!=b.id?a.id<b.id:a.second<b.second;
            });
            int used=0;
            double home=1.;
            for(auto e:entries) {
                if(e.first==group[i]) home+=e.second;
                else if(used && entries[used-1].first==e.first) entries[used-1].second+=e.second;
                else entries[used++]=e;
            }
            int keep=std::min(interp_max-1,used);
            std::partial_sort(entries.begin(),entries.begin()+keep,entries.begin()+used,
                [](Pair a,Pair b) {
                    auto v=std::abs(a.second),w=std::abs(b.second);
                    return v!=w?v>w:a.id<b.id;
                });
            for(int j=0;j<used;j++) {
                if(j<keep && std::abs(entries[j].second)>1e-5) {
                    P.col.push_back(entries[j].first);
                    P.val.push_back(entries[j].second);
                } else home+=entries[j].second;
            }
            P.col.push_back(group[i]);
            P.val.push_back(home);
            P.ptr.push_back(P.col.size());
        }
        P.finish(A.rows,c);
        return seeds;
    }

    // Only this bounded terminal matrix is replicated. Cholesky is cached
    // until the next numeric refresh. No gather of a fine matrix or field.
    void factor() {
        int m=A.rows.total;
        dense.assign(m*m,0.);
        work.resize(m);
        for(int i=0;i<A.rows.n;i++) for(int k=A.ptr[i];k<A.ptr[i+1];k++)
            dense[(i+A.rows.first)*m+A.halo.gid(A.col[k])]=A.val[k];
        reduce(dense.data(),m*m);
        for(int i=0;i<m;i++) for(int j=0;j<=i;j++) {
            double v=dense[i*m+j];
            for(int k=0;k<j;k++) v-=dense[i*m+k]*dense[j*m+k];
            if(i==j) require(v>0,"AMG coarse matrix is not positive definite");
            dense[i*m+j]=i==j?std::sqrt(v):v/dense[j*m+j];
        }
    }
    void update_smoother(bool build=false) {
        const int n=A.rows.n;
        const bool mixed=mode==PressureMode::mixed;
        auto& diag=fp64.diag;
        auto& weight=fp64.weight;
        diag.resize(n);
        weight.resize(n);
        if(!mixed || finest) fp64.resize(n);
        if(mixed) fp32.resize(n);
        for(int i=0;i<n;i++) {
            double d=0,l1=0;
            for(int k=A.ptr[i];k<A.ptr[i+1];k++) {
                if(A.col[k]==i) d=A.val[k];
                l1+=std::abs(A.val[k]);
            }
            require(d>0 && std::isfinite(l1),"invalid AMG diagonal");
            diag[i]=d;
            weight[i]=omega/l1;
        }
        if(build && mode!=PressureMode::baseline) rows.build(A);
        if(A.rows.total<=80) {factor();return;}
        if(!compact_amg(mode)) return;
        // Mixed mode shares the fine index graph with the FP64 PCG product.
        // Coarse smoothers only need one packed copy, in their cycle precision.
        if(!mixed || finest) packed.update(A,build,fp64.coeff);
        if(mixed) {
            fp32.diag.assign(diag.begin(),diag.end());
            fp32.weight.assign(weight.begin(),weight.end());
            for(int i=0;i<n;i++)
                require(fp32.diag[i]>0 && std::isfinite(fp32.diag[i]) &&
                        fp32.weight[i]>0 && std::isfinite(fp32.weight[i]),
                        "AMG scale outside FP32 range, use schur mode");
            if(finest) {
                const auto& v=fp64.coeff;
                fp32.coeff.local.assign(v.local.begin(),v.local.end());
                fp32.coeff.remote.assign(v.remote.begin(),v.remote.end());
            } else packed.update(A,build,fp32.coeff);
        }
    }
    void update(bool build,const Ids& original={}) {
        update_smoother(build);
        if(A.rows.total<=80) return;
        Ids seeds;
        if(build) {
            seeds=interpolation(original);
            R=transpose(P);
            if(mode!=PressureMode::baseline) {
                prolong.build(P);
                restrict_rows.build(R);
            }
            if(mode==PressureMode::mixed) {
                // Transfers are frozen across numeric refreshes. P and its
                // transpose are cast once from matching FP64 entries.
                p32.assign(P.val.begin(),P.val.end());
                r32.assign(R.val.begin(),R.val.end());
            }
            coarse=std::make_unique<Level>();
            coarse->finest=false;
            coarse->interp_max=interp_max;
            coarse->packed.auto_indices=packed.auto_indices;
            coarse->mode=mode;
            coarse->sweeps=sweeps;
            coarse->omega=omega;
            ap.build(A,P,AP);
            rap.build(R,AP,coarse->A);
        }
        ap.update(A,P,AP);
        rap.update(R,AP,coarse->A);
        coarse->update(build,seeds);
    }
    template<class T> CycleData<T>& data() {
        if constexpr(std::is_same_v<T,float>) return fp32;
        else return fp64;
    }
    template<class T>
    void apply(vector<T>& in,vector<T>& out,PressureStats* stats) {
        auto& buf=data<T>();
        if constexpr(std::is_same_v<T,float>) {
            packed.mul(A,buf.coeff,buf.diag,in,out,stats);
        } else {
            if(compact_amg(mode)) packed.mul(A,buf.coeff,buf.diag,in,out,stats);
            else rows.mul(A,in,out,mode==PressureMode::overlap,stats);
        }
    }
    // Convert only at the boundary of a V-cycle. All outer residuals,
    // reductions and directions remain double. A terminal root stays FP64.
    void cycle(PressureStats* stats=nullptr) {
        if(mode==PressureMode::mixed && coarse) {
            std::copy_n(fp64.b.begin(),A.rows.n,fp32.b.begin());
            cycle_impl<float>(stats);
            std::copy_n(fp32.x.begin(),A.rows.n,fp64.x.begin());
        } else cycle_impl<double>(stats);
    }
    template<class T> void cycle_impl(PressureStats* stats) {
        auto& buf=data<T>();
        auto& b=buf.b;
        auto& x=buf.x;
        auto& weight=buf.weight;
        auto& residual=buf.residual;
        auto& tmp=buf.tmp;
        int n=A.rows.n;
        const bool overlap=mode!=PressureMode::baseline;
        double start=stats?MPI_Wtime():0.,wait_before=stats?stats->wait:0.;
        if(!coarse) {
            int m=A.rows.total;
            std::fill(work.begin(),work.end(),0.);
            std::copy_n(b.begin(),n,work.begin()+A.rows.first);
            double t=stats?MPI_Wtime():0.;
            reduce(work.data(),m);
            if(stats) stats->coarse_mpi+=MPI_Wtime()-t;
            for(int i=0;i<m;i++) {
                for(int j=0;j<i;j++) work[i]-=dense[i*m+j]*work[j];
                work[i]/=dense[i*m+i];
            }
            for(int i=m-1;i>=0;i--) {
                for(int j=i+1;j<m;j++) work[i]-=dense[j*m+i]*work[j];
                work[i]/=dense[i*m+i];
            }
            std::copy_n(work.begin()+A.rows.first,n,x.begin());
            if(stats) self_seconds+=MPI_Wtime()-start;
            return;
        }
        for(int i=0;i<n;i++) x[i]=weight[i]*b[i];
        for(int pass=1;pass<=sweeps;pass++) {
            apply(x,residual,stats);
            for(int i=0;i<n;i++) {
                residual[i]=b[i]-residual[i];
                if(pass<sweeps) x[i]+=weight[i]*residual[i];
            }
        }
        auto& child=coarse->data<T>();
        if constexpr(std::is_same_v<T,float>)
            restrict_rows.mul(R,r32,residual,child.b,true,stats);
        else restrict_rows.mul(R,residual,child.b,overlap,stats);
        if(stats) {
            self_seconds+=MPI_Wtime()-start;
            wait_seconds+=stats->wait-wait_before;
        }
        coarse->cycle_impl<T>(stats);
        if(stats) {start=MPI_Wtime();wait_before=stats->wait;}
        if constexpr(std::is_same_v<T,float>)
            prolong.mul(P,p32,child.x,tmp,true,stats);
        else prolong.mul(P,child.x,tmp,overlap,stats);
        for(int i=0;i<n;i++) x[i]+=tmp[i];
        for(int pass=0;pass<sweeps;pass++) {
            apply(x,tmp,stats);
            for(int i=0;i<n;i++) x[i]+=weight[i]*(b[i]-tmp[i]);
        }
        if(stats) {
            self_seconds+=MPI_Wtime()-start;
            wait_seconds+=stats->wait-wait_before;
        }
    }
};

struct SolveInfo {int it=0; double rel=0;};
// One collective can supply both the curvature and the residual norm
// estimate. Pack the inner products of r, z=M^-1 r, w=S z and the previous
// q and v=S q. Keep both cross terms, even if roundoff breaks conjugacy.
struct KrylovDots {
    enum Term {rz,zw,cross,qv,rr,rw,rv,ww,wv,vv,count};
    double d[count]={};
    void accumulate(int n,const Vec& r,const Vec& z,const Vec& w,const Vec& q,const Vec& v) {
        for(int i=0;i<n;i++) {
            const double a=r[i],b=z[i],c=w[i],p=q[i],s=v[i];
            d[rz]+=a*b;
            d[zw]+=b*c;
            d[cross]+=b*s+p*c;
            d[qv]+=p*s;
            d[rr]+=a*a;
            d[rw]+=a*c;
            d[rv]+=a*s;
            d[ww]+=c*c;
            d[wv]+=c*s;
            d[vv]+=s*s;
        }
    }
    double curvature(double beta) const {
        return d[zw]+beta*(d[cross]+beta*d[qv]);
    }
    // Use a direct product if the expanded curvature loses precision.
    bool reliable(double den,double beta) const {
        double scale=std::abs(d[zw])+std::abs(beta*d[cross])+std::abs(beta*beta*d[qv]);
        return std::isfinite(den) && den>1.e-8*scale;
    }
    bool check_norm(double beta,double alpha,double target) const {
        // ||r - alpha (w + beta v)||^2. Only skip a direct norm if
        // comfortably above target. Never stop on this estimate alone.
        double rap=d[rw]+beta*d[rv];
        double ap2=d[ww]+beta*(2*d[wv]+beta*d[vv]);
        double estimate=d[rr]-2*alpha*rap+alpha*alpha*ap2;
        double scale=d[rr]+alpha*alpha*(d[ww]+beta*beta*d[vv]);
        return !std::isfinite(estimate) || estimate<=1.000001*target+1.e-10*scale;
    }
};

struct Pressure {
    Level root;
    bool batch_dots=false;
    Vec r,q,aq,az;
    // When the fine AMG operator is lagged, only its index graph is
    // reusable in PCG. These buffers stay empty for per-step refresh.
    PackedValues<double> current_coeff;
    Vec current_diag;
    void refresh(const Matrix& s,const Ids& indices,bool build) {
        if(build) root.A=s;
        else root.A.val=s.val;
        root.update(build,indices);
    }
    void refresh_fine(const Matrix& s) {
        // Freeze transfers and coarse operators between Galerkin updates.
        // The smoother and both legs of the fine cycle use the current S.
        root.A.val=s.val;
        root.update_smoother();
    }
    SolveInfo solve(const Matrix& s,const Vec& rhs,Vec& dp,double tol,int cap,
                    PressureStats* stats=nullptr,bool fine_current=false) {
        const bool fast=root.mode!=PressureMode::baseline;
        const bool packed=compact_schur(root.mode) && bool(root.coarse);
        const int n=s.rows.n;
        if(stats) {
            *stats={};
            for(Level* l=&root;l;l=l->coarse.get()) l->self_seconds=l->wait_seconds=0.;
        }
        // The hierarchy owns its RHS throughout the cycle. The optimized
        // path updates it in place and avoids copying it on every iteration.
        Vec& residual=fast?root.fp64.b:r;
        residual=rhs;
        dp.assign(n,0.);
        auto sum_batch=[&](double* values,int count) {
            double t=stats?MPI_Wtime():0.;
            reduce(values,count);
            if(stats) {
                stats->dots+=MPI_Wtime()-t;
                stats->dot_batches+=size>1;
            }
        };
        auto sum=[&](double local) {
            sum_batch(&local,1);
            return local;
        };
        auto inner=[&](const Vec& a,const Vec& b) {
            double v=0;
            for(int i=0;i<n;i++) v+=a[i]*b[i];
            return sum(v);
        };
        double b2=inner(residual,residual),old=0;
        require(std::isfinite(b2),"nonfinite pressure RHS");
        if(!b2) {
            // The correction also reads ghost entries in the optimized path.
            if(fast) dp.resize(s.halo.width(),0.);
            return {};
        }
        if(packed && !fine_current)
            root.packed.update(s,false,current_coeff,&current_diag);
        const auto& coeff=fine_current?root.fp64.coeff:current_coeff;
        const auto& diag=fine_current?root.fp64.diag:current_diag;
        auto multiply=[&](Vec& in,Vec& out) {
            double t=stats?MPI_Wtime():0.;
            if(packed) root.packed.mul(s,coeff,diag,in,out,stats);
            else root.rows.mul(s,in,out,fast,stats);
            if(stats) stats->spmv+=MPI_Wtime()-t;
        };
        int it=0;
        if(batch_dots) {
            q.assign(n,0.);
            aq.assign(n,0.);
        }
        while(it<cap) {
            double t=stats?MPI_Wtime():0.;
            if(!fast) root.fp64.b=residual;
            root.cycle(stats);
            if(stats) stats->cycle+=MPI_Wtime()-t;
            if(batch_dots) {
                // S(q_new) = S(z) + beta S(q_old). One current Schur
                // multiply, one batch of FP64 dots and no speculative cycle.
                auto& z=root.fp64.x;
                multiply(z,az);
                KrylovDots g;
                g.accumulate(n,residual,z,az,q,aq);
                sum_batch(g.d,KrylovDots::count);
                double rho=g.d[KrylovDots::rz];
                require(rho>0 && std::isfinite(rho),"nonpositive batched PCG inner product");
                double beta=it?rho/old:0.;
                double den=g.curvature(beta);
                for(int i=0;i<n;i++) {
                    q[i]=z[i]+beta*q[i];
                    aq[i]=az[i]+beta*aq[i];
                }
                if(!g.reliable(den,beta)) den=inner(q,aq);
                require(den>0 && std::isfinite(den),"nonpositive batched pressure curvature");
                double alpha=rho/den;
                for(int i=0;i<n;i++) {
                    dp[i]+=alpha*q[i];
                    residual[i]-=alpha*aq[i];
                }
                old=rho;
                it++;
                const double target=tol*tol*b2;
                if(g.check_norm(beta,alpha,target) && inner(residual,residual)<=target) break;
                continue;
            }
            double rho=inner(residual,root.fp64.x);
            require(rho>0 && std::isfinite(rho),"nonpositive AMG-PCG inner product");
            if(!it && fast) {
                q.resize(n);
                std::copy_n(root.fp64.x.begin(),n,q.begin());
            } else {
                if(!it) q.assign(n,0.);
                double beta=it?rho/old:0;
                for(int i=0;i<n;i++) q[i]=root.fp64.x[i]+beta*q[i];
            }
            multiply(q,aq);
            double den=inner(q,aq);
            require(den>0 && std::isfinite(den),"nonpositive pressure curvature");
            double alpha=rho/den;
            double norm2=0;
            if(fast) {
                for(int i=0;i<n;i++) {
                    dp[i]+=alpha*q[i];
                    residual[i]-=alpha*aq[i];
                    norm2+=residual[i]*residual[i];
                }
                norm2=sum(norm2);
            } else {
                for(int i=0;i<n;i++) {dp[i]+=alpha*q[i];residual[i]-=alpha*aq[i];}
                norm2=inner(residual,residual);
            }
            old=rho;
            it++;
            if(norm2<=tol*tol*b2) break;
        }
        // The full CSR check also leaves dp in Schur halo order.
        double t=stats?MPI_Wtime():0.;
        root.rows.mul(s,dp,aq,fast,stats);
        for(int i=0;i<n;i++) residual[i]=rhs[i]-aq[i];
        double rel=std::sqrt(inner(residual,residual)/b2);
        if(stats) stats->check+=MPI_Wtime()-t;
        return {it,rel};
    }
};
} // namespace dist
