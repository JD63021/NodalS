#pragma once
#define OMPI_SKIP_MPICXX 1
#include <mpi.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <numeric>
#include <memory>
#include <stdexcept>
#include <vector>
#include <type_traits>

namespace dist {
using std::vector;
using Vec = vector<double>;
using Ids = vector<int>;
inline int rank, size;
inline void require(bool ok, const char *msg) {
    if (!ok) throw std::runtime_error(msg);
}
inline void reduce(double *x, int count, MPI_Op op=MPI_SUM) {
    if (size>1) MPI_Allreduce(MPI_IN_PLACE,x,count,MPI_DOUBLE,op,MPI_COMM_WORLD);
}
inline double global(double x, MPI_Op op=MPI_SUM) {
    reduce(&x,1,op);
    return x;
}
inline double dot(const Vec& x,const Vec& y,int n) {
    double s=0;
    for(int i=0;i<n;i++) s+=x[i]*y[i];
    return global(s);
}
inline Ids prefix(const Ids& counts) {
    Ids offsets(1,0);
    for(int n:counts) {
        require(n>=0 && n<=INT32_MAX-offsets.back(),"32-bit index overflow");
        offsets.push_back(offsets.back()+n);
    }
    return offsets;
}
inline void unique_sort(Ids& a) {
    std::sort(a.begin(),a.end());
    a.erase(std::unique(a.begin(),a.end()),a.end());
}

// Owned row IDs form a contiguous interval. Coarse levels may have empty ranks.
struct Layout {
    Ids begin;
    int n=0, first=0, total=0;
    Layout()=default;
    explicit Layout(int count):n(count) {
        Ids counts(size);
        MPI_Allgather(&n,1,MPI_INT,counts.data(),1,MPI_INT,MPI_COMM_WORLD);
        begin=prefix(counts);
        first=begin[rank];
        total=begin.back();
    }
    bool owns(int i) const {return i>=first && i<first+n;}
    int owner(int i) const {
        require(i>=0 && i<total,"global index outside layout");
        return std::upper_bound(begin.begin(),begin.end(),i)-begin.begin()-1;
    }
};

// Establish a sparse point-to-point schedule once. Only setup uses Alltoall.
struct Exchange {
    Ids send, recv, peers;
    mutable vector<MPI_Request> requests;
    Exchange()=default;
    Exchange(const Ids& ns,const Ids& nr):send(prefix(ns)),recv(prefix(nr)) {
        for(int p=0;p<size;p++) if(ns[p]||nr[p]) peers.push_back(p);
        requests.resize(2*peers.size());
    }
    template<class T> int post(const T *from,T *to) const {
        static_assert(std::is_trivially_copyable_v<T>);
        int q=0;
        for(int p:peers) if(recv[p+1]!=recv[p]) {
            auto bytes=(recv[p+1]-recv[p])*sizeof(T);
            require(bytes<=INT32_MAX,"receive exceeds MPI count");
            MPI_Irecv(to+recv[p],int(bytes),MPI_BYTE,p,13,MPI_COMM_WORLD,&requests[q++]);
        }
        for(int p:peers) if(send[p+1]!=send[p]) {
            auto bytes=(send[p+1]-send[p])*sizeof(T);
            require(bytes<=INT32_MAX,"send exceeds MPI count");
            MPI_Isend(from+send[p],int(bytes),MPI_BYTE,p,13,MPI_COMM_WORLD,&requests[q++]);
        }
        return q;
    }
    void wait(int count) const {
        if(count) MPI_Waitall(count,requests.data(),MPI_STATUSES_IGNORE);
    }
    template<class T> void move(const T *from,T *to) const {
        wait(post(from,to));
    }
};

struct Halo {
    Layout own;
    Ids ghosts, export_ids;
    Exchange plan;
    mutable Vec buf;
    mutable vector<float> buf32;
    Halo()=default;
    Halo(Layout l,const Ids& global_columns):own(l) {
        for(int g:global_columns) if(!l.owns(g)) ghosts.push_back(g);
        unique_sort(ghosts);
        Ids nr(size),ns(size);
        for(int g:ghosts) nr[l.owner(g)]++;
        MPI_Alltoall(nr.data(),1,MPI_INT,ns.data(),1,MPI_INT,MPI_COMM_WORLD);
        plan=Exchange(ns,nr);
        export_ids.resize(plan.send.back());
        Exchange(nr,ns).move(ghosts.data(),export_ids.data());
        for(int& g:export_ids) {
            require(l.owns(g),"halo owner mismatch");
            g-=l.first;
        }
        buf.resize(export_ids.size());
    }
    int width() const {return own.n+int(ghosts.size());}
    int local(int g) const {
        if(own.owns(g)) return g-own.first;
        auto it=std::lower_bound(ghosts.begin(),ghosts.end(),g);
        require(it!=ghosts.end() && *it==g,"missing ghost");
        return own.n+int(it-ghosts.begin());
    }
    int gid(int j) const {return j<own.n?own.first+j:ghosts[j-own.n];}
    // x storage is [owned, ghost]. Reuse send buffers on every Krylov step.
    template<class T> int pack_and_post(vector<T>& x,vector<T>& send) const {
        x.resize(width());
        for(size_t j=0;j<export_ids.size();j++) send[j]=x[export_ids[j]];
        return plan.post(send.data(),ghosts.empty()?nullptr:x.data()+own.n);
    }
    int post(Vec& x) const {return pack_and_post(x,buf);}
    int post(vector<float>& x) const {
        buf32.resize(export_ids.size());
        return pack_and_post(x,buf32);
    }
    void sync(Vec& x) const {
        plan.wait(post(x));
    }
    template<class T> void sync_items(vector<T>& x) const {
        x.resize(width());
        vector<T> b(export_ids.size());
        for(size_t j=0;j<b.size();j++) b[j]=x[export_ids[j]];
        plan.move(b.data(),ghosts.empty()?nullptr:x.data()+own.n);
    }
};

// Before finish(), col contains global IDs. Afterwards it indexes the halo.
struct Matrix {
    Layout rows;
    Halo halo;
    Ids ptr{0},col;
    Vec val;
    void finish(Layout r,Layout c) {
        require(int(ptr.size())==r.n+1 && ptr.back()==int(col.size()),"CSR dimensions");
        rows=r;
        halo=Halo(c,col);
        for(int& j:col) j=halo.local(j);
        val.resize(col.size());
    }
    void mul(Vec& x,Vec& y) const {
        halo.sync(x);
        y.resize(rows.n);
        for(int i=0;i<rows.n;i++) {
            double s=0;
            for(int k=ptr[i];k<ptr[i+1];k++) s+=val[k]*x[col[k]];
            y[i]=s;
        }
    }
};

// Copy only the remote rows needed by the left factor of a sparse product.
// The same schedule also imports B^T stencils across subdomain boundaries.
struct ImportRows {
    Exchange plan;
    Ids send_slots,ptr{0},cols;
    int local_nnz=0;
    template<class T> void refresh(const vector<T>& local,vector<T>& remote) const {
        vector<T> pack(send_slots.size());
        for(size_t k=0;k<pack.size();k++) pack[k]=local[send_slots[k]];
        remote.resize(plan.recv.back());
        plan.move(pack.data(),remote.data());
    }
    void build(const Halo& need,const Ids& rowptr,const Ids& global_cols) {
        int n=need.own.n;
        local_nnz=rowptr[n];
        Ids lengths(n);
        for(int i=0;i<n;i++) lengths[i]=rowptr[i+1]-rowptr[i];
        need.sync_items(lengths);
        ptr=prefix(lengths);
        Ids nsend(size),nrecv(size);
        for(int p=0;p<size;p++) {
            nrecv[p]=ptr[n+need.plan.recv[p+1]]-ptr[n+need.plan.recv[p]];
            for(int q=need.plan.send[p];q<need.plan.send[p+1];q++) {
                int r=need.export_ids[q];
                nsend[p]+=lengths[r];
                for(int k= rowptr[r];k<rowptr[r+1];k++) send_slots.push_back(k);
            }
        }
        plan=Exchange(nsend,nrecv);
        Ids remote;
        refresh(global_cols,remote);
        cols.assign(global_cols.begin(),global_cols.begin()+local_nnz);
        cols.insert(cols.end(),remote.begin(),remote.end());
    }
};

inline Ids global_columns(const Matrix& a) {
    Ids ids;
    ids.reserve(a.col.size());
    for(int j:a.col) ids.push_back(a.halo.gid(j));
    return ids;
}

// Cached symbolic SpGEMM. The row accumulator uses local column indices.
// Storage is proportional to sparse stencils, not the count of scalar products.
struct Product {
    ImportRows b;
    Ids slot;
    Vec remote;
    void build(const Matrix& a,const Matrix& right,Matrix& out) {
        b.build(a.halo,right.ptr,global_columns(right));
        Ids entries;
        for(int i=0;i<a.rows.n;i++) {
            entries.clear();
            for(int k=a.ptr[i];k<a.ptr[i+1];k++) {
                int j=a.col[k];
                entries.insert(entries.end(),b.cols.begin()+b.ptr[j],b.cols.begin()+b.ptr[j+1]);
            }
            unique_sort(entries);
            out.col.insert(out.col.end(),entries.begin(),entries.end());
            out.ptr.push_back(out.col.size());
        }
        out.finish(a.rows,right.halo.own);
        // An owned right-hand row can be absent from every local row of
        // the left factor, notably on ranks with no coarse seeds.
        Ids used(a.halo.width());
        for(int j:a.col) used[j]=1;
        for(int i=0;i<int(used.size());i++) if(used[i])
            for(int k=b.ptr[i];k<b.ptr[i+1];k++) b.cols[k]=out.halo.local(b.cols[k]);
        slot.resize(out.halo.width());
    }
    void update(const Matrix& a,const Matrix& right,Matrix& out) {
        b.refresh(right.val,remote);
        std::fill(out.val.begin(),out.val.end(),0.);
        for(int i=0;i<a.rows.n;i++) {
            for(int q=out.ptr[i];q<out.ptr[i+1];q++) slot[out.col[q]]=q;
            for(int k=a.ptr[i];k<a.ptr[i+1];k++) {
                int j=a.col[k];
                double v=a.val[k];
                for(int q=b.ptr[j];q<b.ptr[j+1];q++) {
                    double w=q<b.local_nnz?right.val[q]:remote[q-b.local_nnz];
                    out.val[slot[b.cols[q]]]+=v*w;
                }
            }
        }
    }
};

inline Matrix transpose(const Matrix& p) {
    struct Entry {int i,j; double x;};
    Layout coarse=p.halo.own;
    vector<vector<Entry>> bins(size);
    for(int i=0;i<p.rows.n;i++) for(int k=p.ptr[i];k<p.ptr[i+1];k++) {
        int j=p.halo.gid(p.col[k]);
        bins[coarse.owner(j)].push_back({j-coarse.first,i+p.rows.first,p.val[k]});
    }
    Ids ns(size),nr(size);
    vector<Entry> send;
    for(int r=0;r<size;r++) {
        ns[r]=bins[r].size();
        for(auto e:bins[r]) {
            e.i+=coarse.first-coarse.begin[r];
            send.push_back(e);
        }
    }
    MPI_Alltoall(ns.data(),1,MPI_INT,nr.data(),1,MPI_INT,MPI_COMM_WORLD);
    Exchange ex(ns,nr);
    vector<Entry> recv(ex.recv.back());
    ex.move(send.data(),recv.data());
    Matrix t;
    Ids counts(coarse.n);
    for(auto e:recv) counts[e.i]++;
    t.ptr=prefix(counts);
    t.col.resize(recv.size());
    t.val.resize(recv.size());
    Ids pos=t.ptr;
    for(auto e:recv) {
        int k=pos[e.i]++;
        t.col[k]=e.j;
        t.val[k]=e.x;
    }
    t.finish(coarse,p.rows);
    return t;
}
} // namespace dist
