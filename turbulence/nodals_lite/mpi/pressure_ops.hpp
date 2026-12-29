#pragma once
#include "distributed.hpp"

namespace dist {
enum class PressureMode { baseline, overlap, compact };

// Rank-local times are accumulated without introducing synchronization
// inside the V-cycle. Post includes resizing, packing and posting requests.
struct PressureStats {
    double cycle=0,spmv=0,dots=0,check=0;
    double post=0,wait=0,coarse_mpi=0,correction_mpi=0;
};
inline int post_pressure(const Halo& h,Vec& x,PressureStats* stats) {
    double t=stats?MPI_Wtime():0.;
    int count=h.post(x);
    if(stats) stats->post+=MPI_Wtime()-t;
    return count;
}
inline void wait_pressure(const Halo& h,int count,PressureStats* stats) {
    double t=stats?MPI_Wtime():0.;
    h.plan.wait(count);
    if(stats) stats->wait+=MPI_Wtime()-t;
}

// Fixed CSR pattern. At most one outstanding exchange on this schedule.
// Only the owned prefix of x is read while MPI writes the ghost suffix.
struct PressureRows {
    Ids interior,boundary;
    void build(const Matrix& a) {
        interior.clear();
        boundary.clear();
        for(int i=0;i<a.rows.n;i++) {
            bool local=true;
            for(int k=a.ptr[i];k<a.ptr[i+1];k++)
                if(a.col[k]>=a.halo.own.n) {local=false;break;}
            (local?interior:boundary).push_back(i);
        }
    }
    void mul(const Matrix& a,Vec& x,Vec& y,bool overlap,PressureStats* stats) const {
        if(!overlap && !stats) {a.mul(x,y);return;}
        int count=post_pressure(a.halo,x,stats);
        y.resize(a.rows.n);
        auto apply=[&](int i) {
            double sum=0;
            for(int k=a.ptr[i];k<a.ptr[i+1];k++) sum+=a.val[k]*x[a.col[k]];
            y[i]=sum;
        };
        if(overlap) for(int i:interior) apply(i);
        wait_pressure(a.halo,count,stats);
        if(overlap) {
            for(int i:boundary) apply(i);
        } else {
            for(int i=0;i<a.rows.n;i++) apply(i);
        }
    }
};

// Only the AMG smoother uses this representation. The Schur and Galerkin
// matrices are symmetric by construction. Mirror each owned upper entry
// within this rank, retaining every off-rank coefficient in its original row.
// All arithmetic remains FP64. PCG and the true residual use full CSR.
struct SymmetricSweep {
    Ids ptr,cols,remote_ptr,remote_cols;
    Vec values,remote_values;
    void update(const Matrix& a,bool build) {
        const int n=a.rows.n;
        if(build) {
            ptr.assign(n+1,0);
            remote_ptr.assign(n+1,0);
            for(int i=0;i<n;i++) {
                int local=0,remote=0;
                for(int k=a.ptr[i];k<a.ptr[i+1];k++) {
                    int j=a.col[k];
                    if(j>=n) remote++;
                    else if(j>i) local++;
                }
                ptr[i+1]=ptr[i]+local;
                remote_ptr[i+1]=remote_ptr[i]+remote;
            }
            cols.resize(ptr.back()); values.resize(ptr.back());
            remote_cols.resize(remote_ptr.back()); remote_values.resize(remote_ptr.back());
        }
        int l=0,r=0;
        for(int i=0;i<n;i++) for(int k=a.ptr[i];k<a.ptr[i+1];k++) {
            int j=a.col[k];
            if(j>=n) {
                if(build) remote_cols[r]=j;
                remote_values[r++]=a.val[k];
            } else if(j>i) {
                if(build) cols[l]=j;
                values[l++]=a.val[k];
            }
        }
    }
    void mul(const Matrix& a,const Vec& diag,Vec& x,Vec& y,PressureStats* stats) const {
        const int n=a.rows.n;
        int count=post_pressure(a.halo,x,stats);
        y.resize(n);
        for(int i=0;i<n;i++) y[i]=diag[i]*x[i];
        for(int i=0;i<n;i++) {
            double sum=y[i],xi=x[i];
            for(int k=ptr[i];k<ptr[i+1];k++) {
                int j=cols[k];
                double v=values[k];
                sum+=v*x[j];
                y[j]+=v*xi;
            }
            y[i]=sum;
        }
        wait_pressure(a.halo,count,stats);
        if(!remote_values.empty()) for(int i=0;i<n;i++) {
            double sum=y[i];
            for(int k=remote_ptr[i];k<remote_ptr[i+1];k++) sum+=remote_values[k]*x[remote_cols[k]];
            y[i]=sum;
        }
    }
};
} // namespace dist
