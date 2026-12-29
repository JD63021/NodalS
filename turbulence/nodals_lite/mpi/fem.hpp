#pragma once
#include "amg.hpp"
// Use the actual M5 element implementations directly, avoiding host ABI copies.
#include "../src/rans_native.cpp"
#include "../src/nodal_blocks.hpp"
#include "assembly.hpp"
#include "simd_sst.hpp"
#include "simd_bf3.hpp"
#include <fstream>
#include <iostream>

namespace dist {
using Triple=std::array<double,3>;
using Block=std::array<double,9>;
struct Graph {
    Ids row{0},col;
    Vec v;
    void make(const vector<Ids>& adjacent,int height=1,int width=1) {
        int n=adjacent.size();
        for(int a=0;a<height;a++) for(const auto& ids:adjacent) {
            for(int d=0;d<width;d++) for(int j:ids) col.push_back(d*n+j);
            require(col.size()<=INT32_MAX,"CSR index overflow");
            row.push_back(col.size());
        }
        v.resize(col.size());
    }
    tet::CSR csr(int m) {
        return {int(row.size())-1,m,row.data(),col.data(),v.data()};
    }
    double apply(int i,const Vec& x) const {
        double sum=0;
        for(int k=row[i];k<row[i+1];k++) sum+=v[k]*x[col[k]];
        return sum;
    }
};

struct Mesh {
    int n,m,ne; // owned nodes, local nodes including ghosts, incident cells
    Layout nodes;
    Halo halo;
    Ids orig,inlet,wall,color,off,woff,diagonal;
    vector<tet::V> points;
    vector<tet::Cell> cells;
    vector<tet::WallState> ws;
    struct Boundary {int i,j,k; double area;};
    vector<Boundary> faces;
    Vec u,p,k,tau,nut,dist,ports;
    tet::Params physics{};
    Graph A,B,D,G,C,M;
    Vec f,staticA,staticG,staticM,den,num,load;
    int err=0;
    vector<Ids> colors;
    template<class T> static void read(std::ifstream& in,vector<T>& v,int count) {
        v.resize(count);
        in.read(reinterpret_cast<char*>(v.data()),sizeof(T)*v.size());
    }
    void input(const std::string& filename,bool local_sweeps) {
        std::ifstream in(filename,std::ios::binary);
        in.exceptions(std::ios::failbit|std::ios::badbit);
        Ids header,gids;
        read(in,header,7);
        require(header[0]==19052 && header[1]==size,"partition header mismatch");
        n=header[2];m=header[3];ne=header[4];
        require(n>0 && n<=m && ne>0,"empty mesh partition");
        nodes=Layout(n);
        read(in,gids,m);
        halo=Halo(nodes,gids);
        require(halo.width()==m,"invalid halo width");
        for(int i=0;i<m;i++) require(halo.gid(i)==gids[i],"partition order");
        read(in,orig,n);
        read(in,color,m);
        read(in,inlet,m);
        read(in,wall,m);
        read(in,points,m);
        read(in,cells,ne);
        read(in,off,ne+1);
        read(in,dist,header[5]);
        read(in,ports,8*n);
        read(in,u,3*m);
        read(in,p,m);
        read(in,k,m);
        read(in,tau,m);
        read(in,nut,m);
        colors.resize(header[6]);
        require(!local_sweeps || colors.size()==1,"invalid local sweep groups");
        for(int i=0;i<n;i++) if(!inlet[i]) colors.at(color[i]).push_back(i);
        vector<Ids> adj(m);
        woff.push_back(0);
        for(auto& c:cells) {
            tet::V x[4];
            for(int j=0;j<4;j++) {
                int i=c.node[j];
                x[j]=points.at(i);
                for(int l:c.node) adj[i].push_back(l);
            }
            for(int j=0;j<4;j++) if(c.mask&(1<<j)) {
                tet::Face face;
                require(tet::face_geometry(x,j,face),"invalid wall face");
                faces.push_back({c.node[face.local[0]],c.node[face.local[1]],
                                 c.node[face.local[2]],face.area});
            }
            woff.push_back(faces.size());
        }
        ws.resize(faces.size());
        for(int i=0;i<m;i++) {
            unique_sort(adj[i]);
            require(!adj[i].empty(),"unused node");
            if(!local_sweeps) for(int j:adj[i]) if(i!=j && !inlet[i] && !inlet[j])
                require(color[i]!=color[j],"MCGS coloring conflict");
        }
        A.make(adj,3,3);
        B.make(adj,1,3);
        D.make(adj,1,3);
        G.make(adj,3,1);
        C.make(adj);
        M.make(adj);
        for(int i=0;i<m;i++) {
            int pos=std::lower_bound(adj[i].begin(),adj[i].end(),i)-adj[i].begin();
            diagonal.push_back(C.row[i]+pos);
        }
        f.resize(3*m);
        load.resize(m);
        num.resize(m);
    }
    tet::Request request() {
        return {ne,m,cells.data(),points.data(),u.data(),nut.data(),k.data(),physics,
                A.csr(3*m),B.csr(3*m),D.csr(3*m),G.csr(m),C.csr(m),
                f.data(),ws.data(),&err};
    }
    // The scalar nodal graph and scatter offsets serve all components and
    // both scalar equations. Only owned rows receive volume contributions.
    vector<std::array<int,16>> slots;
    Ids wall_cells,interior;
    Vec transport;
    double bulk_seconds=0,wall_seconds=0;
    struct Frozen { Vec a,d,g,c; } frozen;

    template<bool refresh>
    void bulk_cell(const tet::Request& r,int e) {
        tet::Work w;
        require(tet::load(r,e,w),"invalid tetrahedron");
        const auto& g=w.g;
        TransportPair shared(w);
        tet::MomentQuad z[4];
        double tm=0,tc=0,adv_tm[4]={},strong[4][3][3];
        if constexpr(refresh) {
            tet::V gn{};
            for(int q=0;q<4;q++) {
                require(tet::moment_q(r,w,q,z[q]),"invalid momentum moments");
                tm+=z[q].tm;
                tc+=z[q].tc;
                for(int a=0;a<3;a++) gn[a]+=w.nut[q]*g.g[q][a];
                for(int i=0;i<4;i++) adv_tm[i]+=z[q].tm*z[q].adv[i];
            }
            // The viscosity-gradient part of the strong residual only
            // depends on the trial function. Share it between SUPG and PSPG.
            for(int j=0;j<4;j++) {
                auto gj=g.g[j];
                double v=tet::dot(gn,gj);
                for(int a=0;a<3;a++) for(int b=0;b<3;b++)
                    strong[j][a][b]=-(a==b?v:0.)-gn[b]*gj[a]+2./3*gn[a]*gj[b];
            }
        }
        for(int i=0;i<4;i++) {
            int row=w.pn[i];
            if(row>=n) continue;
            int start=C.row[row],width=C.row[row+1]-start;
            auto gi=g.g[i];
            for(int j=0;j<4;j++) {
                int offset=slots[e][4*i+j],pos=start+offset;
                auto gj=g.g[j];
                double gg=tet::dot(gi,gj);
                transport[pos]+=shared.value(g,i,j,gg);
                if constexpr(refresh) {
                    double streamline=0;
                    for(int q=0;q<4;q++) streamline+=z[q].tm*z[q].adv[i]*z[q].adv[j];
                    streamline*=physics.supg;
                    C.v[pos]+=physics.pspg*tm*gg;
                    double supg=physics.supg*adv_tm[i];
                    for(int a=0;a<3;a++) {
                        double visc=0;
                        for(int b=0;b<3;b++) visc+=gi[b]*strong[j][b][a];
                        D.v[D.row[row]+a*width+offset]-=physics.pspg*(gi[a]*adv_tm[j]+tm*visc);
                        int urow=a*m+row;
                        G.v[G.row[urow]+offset]+=supg*gj[a];
                        double* dest=A.v.data()+A.row[urow]+offset;
                        for(int b=0;b<3;b++) {
                            double cross=gi[b]*gj[a]-2./3*gi[a]*gj[b];
                            dest[b*width]+=shared.viscosity*cross+(a==b?streamline:0.)
                                +physics.gd*tc*gi[a]*gj[b]+supg*strong[j][a][b];
                        }
                    }
                }
            }
        }
    }
    void wall_cell(const tet::Request& r,int e) {
        tet::Work w;
        require(tet::load(r,e,w),"invalid wall tetrahedron");
        double sum[tet::entries];
        require(w.nf==1?single_wall(r,w,sum):tet::lr_cpu(r,w,sum),"invalid BF3 operator");
        scatter_wall(r,e,w,[&](int j){return sum[j];});
    }
    template<class Entry>
    void scatter_wall(const tet::Request& r,int e,tet::Work& w,Entry get) {
        for(int i=0;i<4;i++) {
            int node=w.pn[i];
            if(node>=n) continue;
            int width=C.row[node+1]-C.row[node];
            for(int j=0;j<4;j++) {
                int pos=slots[e][4*i+j];
                C.v[C.row[node]+pos]+=get(288+4*i+j);
                for(int a=0;a<3;a++) {
                    int row=a*m+node;
                    int local=4*a+i;
                    D.v[D.row[node]+a*width+pos]+=get(192+12*i+4*a+j);
                    G.v[G.row[row]+pos]+=get(240+4*local+j);
                    for(int b=0;b<3;b++)
                        A.v[A.row[row]+b*width+pos]+=get(12*local+4*b+j);
                }
            }
        }
        std::copy_n(slots[e].data(),16,w.slot);
        for(int face=0;face<w.nf;face++)
            tet::wall_apply(r,w,face,tet::wall_evaluate(r,w,e,face));
    }

    // A diagnostic assembly always uses current fields. The cache only
    // changes on scheduled production refreshes, independent of reporting.
    void assemble(bool init=false,bool refresh=true,bool save=false) {
        auto r=request();
        r.fast_interior=2;
        r.variant=init?2:1;
        r.wall_offsets=woff.data();
        if(!init) {
            const double start=MPI_Wtime();
            std::fill(transport.begin(),transport.end(),0.);
            std::fill(f.begin(),f.end(),0.);
            if(refresh) {
                // Keep the CSR pointers held by r valid during wall scatter.
                std::copy(staticA.begin(),staticA.end(),A.v.begin());
                std::copy(B.v.begin(),B.v.end(),D.v.begin());
                std::copy(staticG.begin(),staticG.end(),G.v.begin());
                std::fill(C.v.begin(),C.v.end(),0.);
                for(int e:interior) bulk_cell<true>(r,e);
                if(save) {
                    frozen.a=A.v;
                    frozen.d=D.v;
                    frozen.g=G.v;
                    frozen.c=C.v;
                }
            } else {
                require(!frozen.a.empty(),"missing momentum cache");
                std::copy(frozen.a.begin(),frozen.a.end(),A.v.begin());
                std::copy(frozen.d.begin(),frozen.d.end(),D.v.begin());
                std::copy(frozen.g.begin(),frozen.g.end(),G.v.begin());
                std::copy(frozen.c.begin(),frozen.c.end(),C.v.begin());
                for(int e:interior) bulk_cell<false>(r,e);
            }
            for(int i=0;i<n;i++) {
                int start=C.row[i],width=C.row[i+1]-start;
                for(int a=0;a<3;a++) {
                    double* diagonal=A.v.data()+A.row[a*m+i]+a*width;
                    for(int j=0;j<width;j++) diagonal[j]+=transport[start+j];
                }
            }
            const double split=MPI_Wtime();
#ifdef NODALS_MPI_AVX2
            batched_wall(r);
#else
            for(int e:wall_cells) wall_cell(r,e);
#endif
            bulk_seconds=split-start;
            wall_seconds=MPI_Wtime()-split;
            require(!err,"flow assembly failed");
        } else {
            transport.resize(C.row[n]);
            for(int e=0;e<ne;e++) (cells[e].mask?wall_cells:interior).push_back(e);
            tet::assemble_cpu(r);
            require(!err,"static assembly failed");
            slots.resize(ne);
            for(int e=0;e<ne;e++) for(int a=0;a<4;a++) {
                int i=cells[e].node[a];
                for(int b=0;b<4;b++) {
                    int j=cells[e].node[b];
                    int pos=tet::lookup(r.C,i,j);
                    require(pos>=0,"missing assembly slot");
                    slots[e][4*a+b]=pos-C.row[i];
                }
            }
#ifdef NODALS_MPI_AVX2
            init_batches(r);
#endif
            staticA=A.v;
            staticG.resize(G.v.size());
            for(int i=0;i<n;i++) {
                for(int q=C.row[i];q<C.row[i+1];q++) {
                    int j=C.col[q];
                    auto it=std::lower_bound(C.col.begin()+C.row[j],C.col.begin()+C.row[j+1],i);
                    int offset=it-C.col.begin()-C.row[j];
                    int w=C.row[j+1]-C.row[j];
                    for(int a=0;a<3;a++)
                        staticG[a*C.row.back()+q]=B.v[B.row[j]+a*w+offset];
                }
            }
        }
    }
#ifdef NODALS_MPI_AVX2
    simd::Rule rule;
    simd::Group bulk,faces_by_corner[4];
    Ids multi_wall,wall_groups[4];
    void batched_wall(const tet::Request& r) {
        for(int corner=0;corner<4;corner++) {
            const Ids& ids=wall_groups[corner];
            size_t i=0;
            for(;i+8<=ids.size();i+=8) {
                tet::Work w[8];
                for(int l=0;l<8;l++)
                    require(tet::load(r,ids[i+l],w[l]),"invalid wall tetrahedron");
                simd::WallOperator op;
                op.build(r,w,corner);
                for(int l=0;l<8;l++)
                    scatter_wall(r,ids[i+l],w[l],[&](int j){return op.entries[j][l];});
            }
            for(;i<ids.size();i++) wall_cell(r,ids[i]);
        }
        for(int e:multi_wall) wall_cell(r,e);
    }
    void init_batches(const tet::Request& r) {
        rule=simd::Rule(physics.formulation);
        bulk.init(r,interior,-1,1);
        for(int e:wall_cells) {
            int mask=cells[e].mask;
            if(mask&(mask-1)) multi_wall.push_back(e);
            else wall_groups[__builtin_ctz(mask)].push_back(e);
        }
        for(int j=0;j<4;j++) faces_by_corner[j].init(r,wall_groups[j],j,rule.count);
    }
    template<int mode>
    void batched_sst(const rn::ScalarRequest& s) {
        auto leftover=[&](int e,bool wall) {
            if constexpr(mode==2) {
                rn::NutRequest p{m,cells.data(),points.data(),u.data(),k.data(),tau.data(),
                                 dist.data(),off.data(),physics,1,num.data(),nullptr,&err};
                rn::nut_element(p,e);
            } else if(wall) rn::element_direct<1,mode>(s,e,slots[e].data(),n);
            else rn::element_direct<0,mode>(s,e,slots[e].data(),n);
        };
        simd::evaluate<mode,false>(bulk,rule,s,slots,n);
        for(int e:bulk.tail) leftover(e,false);
        for(auto& group:faces_by_corner) {
            simd::evaluate<mode,true>(group,rule,s,slots,n);
            for(int e:group.tail) leftover(e,true);
        }
        for(int e:multi_wall) leftover(e,true);
    }
#endif
    template<int mode>
    void assemble_scalar(const rn::ScalarRequest& s) {
#ifdef NODALS_MPI_AVX2
        batched_sst<mode>(s);
#else
        for(int e:interior) rn::element_direct<0,mode>(s,e,slots[e].data(),n);
        for(int e:wall_cells) rn::element_direct<1,mode>(s,e,slots[e].data(),n);
#endif
    }
    void scalar(int mode) {
        if(mode!=3) M.v=staticM;
        std::fill(load.begin(),load.end(),0.);
        rn::ScalarRequest s{request(),tau.data(),dist.data(),M.csr(m),load.data(),
                            nullptr,nullptr,mode,1,off.data()};
        if(mode==3) for(int e=0;e<ne;e++) rn::element(s,e);
        else if(mode==0) assemble_scalar<0>(s);
        else assemble_scalar<1>(s);
        require(!err,"SST assembly failed");
        if(mode==3) staticM=M.v;
    }
    void project(double relax,bool after_scalars=false) {
        bool first=den.empty();
        if(first) den.resize(m);
        std::fill(num.begin(),num.end(),0.);
        rn::NutRequest r{m,cells.data(),points.data(),u.data(),k.data(),tau.data(),
                         dist.data(),off.data(),physics,1,num.data(),first?den.data():nullptr,&err};
#ifdef NODALS_MPI_AVX2
        if(after_scalars && !first) {
            rn::ScalarRequest s{request(),tau.data(),dist.data(),M.csr(m),nullptr,
                                num.data(),nullptr,2,1,off.data()};
            batched_sst<2>(s);
        } else
#endif
        rn::nut_kernel(ne,r);
        require(!err,"viscosity projection failed");
        for(int i=0;i<n;i++) {
            require(den[i]>0,"zero lumped mass");
            nut[i]+=relax*(num[i]/den[i]-nut[i]);
        }
        halo.sync(nut);
    }
    void wall_tau() {
        std::fill(num.begin(),num.end(),0.);
        std::fill(load.begin(),load.end(),0.);
        for(size_t q=0;q<faces.size();q++) {
            const auto& face=faces[q];
            double v=std::log(std::max(ws[q].omega,1.e-8));
            for(int i:{face.i,face.j,face.k}) if(i<n) {
                num[i]+=face.area*v;
                load[i]+=face.area;
            }
        }
        for(int i=0;i<n;i++) if(!inlet[i] && wall[i]) {
            require(load[i]>0,"no wall contribution");
            tau[i]=std::exp(-num[i]/load[i]);
        }
        halo.sync(tau);
    }
    std::array<double,2> norms() const {
        double values[2]={};
        for(int i=0;i<n;i++) {
            if(!inlet[i]) for(int a=0;a<3;a++) {
                int j=a*m+i;
                double v=f[j]-A.apply(j,u)-G.apply(j,p);
                values[0]+=v*v;
            }
            double v=D.apply(i,u)-C.apply(i,p);
            values[1]+=v*v;
        }
        reduce(values,2);
        return {std::sqrt(values[0]),std::sqrt(values[1])};
    }
};

// Schur S = C + B Q B^T, with Q the inverse symmetric part of each
// free 3x3 velocity block. Import complete B^T rows once (two-hop stencil).
struct Schur {
    Matrix S;
    vector<Block> raw,Q;
    vector<Triple> bt;
    Ids ptr,slot,cslot;
    void build(Mesh& h) {
        auto& c=h.C;
        int n=h.n;
        raw.resize(n);
        Q.resize(n);
        Ids global_ids;
        for(int j=0;j<c.row[n];j++) global_ids.push_back(h.halo.gid(c.col[j]));
        bt.resize(c.row[n]);
        for(int j=0;j<c.row[n];j++) for(int a=0;a<3;a++) bt[j][a]=h.staticG[a*c.row.back()+j];
        ImportRows imported;
        imported.build(h.halo,c.row,global_ids);
        vector<Triple> remote;
        imported.refresh(bt,remote);
        bt.insert(bt.end(),remote.begin(),remote.end());
        ptr=imported.ptr;
        Ids entries;
        for(int i=0;i<n;i++) {
            entries.assign(global_ids.begin()+c.row[i],global_ids.begin()+c.row[i+1]);
            for(int q=c.row[i];q<c.row[i+1];q++) {
                int j=c.col[q];
                if(!h.inlet[j]) entries.insert(entries.end(),imported.cols.begin()+ptr[j],
                                               imported.cols.begin()+ptr[j+1]);
            }
            unique_sort(entries);
            S.col.insert(S.col.end(),entries.begin(),entries.end());
            S.ptr.push_back(S.col.size());
        }
        S.finish(h.nodes,h.nodes);
        Ids idx(S.halo.width());
        // A prescribed velocity contributes no Q block. Its imported ghost
        // row can contain two-hop columns that do not exist in S.
        for(int i=0;i<h.m;i++) if(i<n || !h.inlet[i])
            for(int q=ptr[i];q<ptr[i+1];q++) imported.cols[q]=S.halo.local(imported.cols[q]);
        for(int i=0;i<n;i++) {
            for(int t=S.ptr[i];t<S.ptr[i+1];t++) idx[S.col[t]]=t;
            for(int q=c.row[i];q<c.row[i+1];q++) {
                int j=c.col[q];
                cslot.push_back(idx[imported.cols[q]]);
                if(!h.inlet[j]) for(int t=ptr[j];t<ptr[j+1];t++)
                    slot.push_back(idx[imported.cols[t]]);
            }
        }
    }
    void update(const Mesh& h) {
        auto& c=h.C;
        for(int i=0;i<h.n;i++) if(!h.inlet[i]) {
            Block block;
            int width=c.row[i+1]-c.row[i];
            for(int a=0;a<3;a++) for(int b=0;b<3;b++)
                block[3*a+b]=h.A.v[h.A.row[a*h.m+i]+b*width+h.diagonal[i]-c.row[i]];
            require(!smp::invert_nodal_one(block.data(),raw[i].data(),Q[i].data()),
                    "invalid momentum diagonal");
        }
        h.halo.sync_items(Q);
        std::fill(S.val.begin(),S.val.end(),0.);
        size_t s=0;
        for(int i=0;i<h.n;i++) {
            int width=c.row[i+1]-c.row[i];
            for(int q=c.row[i];q<c.row[i+1];q++) {
                S.val[cslot[q]]+=c.v[q];
                int j=c.col[q];
                if(h.inlet[j]) continue;
                Triple v{};
                for(int a=0;a<3;a++) {
                    double b=h.B.v[h.B.row[i]+a*width+q-c.row[i]];
                    for(int d=0;d<3;d++) v[d]+=b*Q[j][3*a+d];
                }
                for(int t=ptr[j];t<ptr[j+1];t++) {
                    const auto& w=bt[t];
                    S.val[slot[s++]]+=v[0]*w[0]+v[1]*w[1]+v[2]*w[2];
                }
            }
        }
    }
};
} // namespace dist
