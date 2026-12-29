#pragma once
#include "distributed.hpp"

namespace dist {
enum class PressureMode { baseline, overlap, compact, schur, mixed };
inline bool compact_schur(PressureMode mode) {
    return mode==PressureMode::schur || mode==PressureMode::mixed;
}
inline bool compact_amg(PressureMode mode) {
    return mode==PressureMode::compact || compact_schur(mode);
}

// Rank-local times are accumulated without introducing synchronization
// inside the V-cycle. Post includes resizing, packing and posting requests.
struct PressureStats {
    double cycle=0,spmv=0,dots=0,check=0;
    int dot_batches=0;
    double post=0,wait=0,coarse_mpi=0,correction_mpi=0;
};
template<class T>
inline int post_pressure(const Halo& h,vector<T>& x,PressureStats* stats) {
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
        mul(a,a.val,x,y,overlap,stats);
    }
    template<class T>
    void mul(const Matrix& a,const vector<T>& values,vector<T>& x,vector<T>& y,
             bool overlap,PressureStats* stats) const {
        int count=post_pressure(a.halo,x,stats);
        y.resize(a.rows.n);
        auto apply=[&](int i) {
            T sum=0;
            for(int k=a.ptr[i];k<a.ptr[i+1];k++) sum+=values[k]*x[a.col[k]];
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

// A single index pattern serves both the FP64 Krylov product and the
// smoother. Mirror local upper entries only. Keep every off-rank entry.
template<class T> struct PackedValues {
    vector<T> local,remote;
};
struct SymmetricSweep {
    Ids ptr,cols,remote_ptr,remote_cols;
    // Owned column IDs are rank local. Never narrow the global graph,
    // row pointers or remote indices. Pick the width once per level/rank.
    bool auto_indices=false;
    vector<uint16_t> cols16;
    Ids remote_rows;
    size_t local_count() const {return cols.size()+cols16.size();}
    bool narrow(int n) const {return auto_indices && n<=65536;}
    template<class T>
    void update(const Matrix& a,bool build,PackedValues<T>& v,Vec* diagonal=nullptr) {
        auto& values=v.local;
        auto& remote_values=v.remote;
        const int n=a.rows.n;
        if(build) {
            ptr.assign(n+1,0);
            remote_ptr.assign(n+1,0);
            remote_rows.clear();
            for(int i=0;i<n;i++) {
                int local=0,remote=0;
                for(int k=a.ptr[i];k<a.ptr[i+1];k++) {
                    int j=a.col[k];
                    if(j>=n) remote++;
                    else if(j>i) local++;
                }
                ptr[i+1]=ptr[i]+local;
                remote_ptr[i+1]=remote_ptr[i]+remote;
                if(auto_indices && remote) remote_rows.push_back(i);
            }
            cols.resize(narrow(n)?0:ptr.back());
            cols16.resize(narrow(n)?ptr.back():0);
            remote_cols.resize(remote_ptr.back());
        }
        values.resize(ptr.back());
        remote_values.resize(remote_ptr.back());
        if(diagonal) diagonal->resize(n);
        int l=0,r=0;
        for(int i=0;i<n;i++) for(int k=a.ptr[i];k<a.ptr[i+1];k++) {
            int j=a.col[k];
            if(j>=n) {
                if(build) remote_cols[r]=j;
                remote_values[r++]=a.val[k];
            } else if(j>i) {
                if(build) {
                    if(narrow(n)) cols16[l]=static_cast<uint16_t>(j);
                    else cols[l]=j;
                }
                values[l++]=a.val[k];
            } else if(diagonal) (*diagonal)[i]=a.val[k];
        }
    }
    template<class T,class Index>
    void local_product(int n,const vector<Index>& columns,const vector<T>& values,
                       const vector<T>& x,vector<T>& y) const {
        for(int i=0;i<n;i++) {
            T sum=y[i],xi=x[i];
            for(int k=ptr[i];k<ptr[i+1];k++) {
                int j=columns[k];
                T coeff=values[k];
                sum+=coeff*x[j];
                y[j]+=coeff*xi;
            }
            y[i]=sum;
        }
    }
    template<class T>
    void mul(const Matrix& a,const PackedValues<T>& v,const vector<T>& diag,
             vector<T>& x,vector<T>& y,PressureStats* stats) const {
        const int n=a.rows.n;
        int count=post_pressure(a.halo,x,stats);
        y.resize(n);
        for(int i=0;i<n;i++) y[i]=diag[i]*x[i];
        if(narrow(n)) local_product(n,cols16,v.local,x,y);
        else local_product(n,cols,v.local,x,y);
        wait_pressure(a.halo,count,stats);
        if(v.remote.empty()) return;
        auto finish_row=[&](int i) {
            T sum=y[i];
            for(int k=remote_ptr[i];k<remote_ptr[i+1];k++) sum+=v.remote[k]*x[remote_cols[k]];
            y[i]=sum;
        };
        if(auto_indices) {
            for(int i:remote_rows) finish_row(i);
        } else {
            for(int i=0;i<n;i++) finish_row(i);
        }
    }
};
} // namespace dist
