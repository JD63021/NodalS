// Validate both orderings against a serial reference on a tridiagonal
// system with four owned nodes per rank. Node 0 is a prescribed inlet.
// Node 2 models a fixed wall tau but has a free k equation.
#include "solver.hpp"
#include <iostream>
namespace dist {
// Compare every flow block and wall load on a skew tet. Exercise each
// possible single wall orientation and the multi-face fallback.
void test_assembly(int mask,int formulation) {
    Mesh h;
    h.n=h.m=4;
    h.ne=1;
    h.physics={1.e-5,.7,.9,.8,1,formulation};
    h.points={{{0,0,0}},{{.9,.3,-.1}},{{.1,.6,.2}},{{-.1,.1,.8}}};
    h.cells={{{0,1,2,3},mask}};
    h.u={.8,.4,.6,.7,.1,-.3,.2,-.1,-.1,.2,.12,-.22};
    h.nut={.001,.0001,.003,.0012};
    h.k={.01,.02,.003,.009};
    h.ws.resize(4);
    h.woff={0};
    h.f.resize(12);
    vector<Ids> graph(4,Ids{0,1,2,3});
    h.A.make(graph,3,3);
    h.B.make(graph,1,3);
    h.D.make(graph,1,3);
    h.G.make(graph,3,1);
    h.C.make(graph);
    h.assemble(true);
    h.D.v=h.B.v;
    h.G.v=h.staticG;
    auto r=h.request();
    r.fast_interior=2;
    r.variant=1;
    r.wall_offsets=h.woff.data();
    tet::assemble_cpu(r);
    require(!h.err,"reference assembly failed");
    Vec a=h.A.v,d=h.D.v,g=h.G.v,c=h.C.v,f=h.f;
    auto check=[](const Vec& x,const Vec& y) {
        for(size_t i=0;i<x.size();i++)
            require(std::abs(x[i]-y[i])<2.e-13*(1.+std::abs(x[i])),"element assembly mismatch");
    };
    h.assemble(false,true,true);
    for(int pass=0;pass<2;pass++) {
        if(pass) h.assemble(false,false);
        check(a,h.A.v); check(d,h.D.v); check(g,h.G.v); check(c,h.C.v); check(f,h.f);
    }
    if(!mask) {
        // A uniform wind increment du in x and a viscosity increment dnu
        // have an analytic Galerkin increment. Only the three diagonal
        // blocks should change when the stabilization is held fixed.
        double du=.31,dnu=.002;
        tet::Geo geo;
        require(tet::geometry(h.points.data(),geo,formulation),"bad test geometry");
        for(int i=0;i<4;i++) {
            h.u[i]+=du;
            h.nut[i]+=dnu;
            for(int j=0;j<4;j++) {
                double delta=geo.vol*(du*.25*geo.g[j][0]+dnu*tet::dot(geo.g[i],geo.g[j]));
                for(int axis=0;axis<3;axis++) a[12*(4*axis+i)+4*axis+j]+=delta;
            }
        }
        h.assemble(false,false);
        check(a,h.A.v); check(d,h.D.v); check(g,h.G.v); check(c,h.C.v);
    }
}

// Nine distinct cells exercise two complete scalar batches, a complete
// wall batch, and the scalar tails. Vary the new fields between phases.
void test_batches(int mask,int formulation) {
    Mesh h;
    h.ne=9;
    h.n=h.m=4*h.ne;
    h.physics={1.e-5,.7,.9,.8,1,formulation};
    h.u.resize(3*h.m);
    h.ws.resize(4*h.ne);
    h.f.resize(3*h.m);
    h.load.resize(h.m); h.num.resize(h.m);
    vector<Ids> graph(h.m);
    for(int e=0;e<h.ne;e++) {
        int i=4*e;
        h.cells.push_back({{i,i+1,i+2,i+3},mask});
        h.woff.push_back(i);
        h.points.push_back({{0,0,0}});
        h.points.push_back({{.9+.1*e,.3,-.1}});
        h.points.push_back({{.1,.6,.2-.01*e}});
        h.points.push_back({{-.1,.1,.8}});
        h.off.push_back(h.dist.size());
        for(int q=0;q<(mask?27:4);q++) h.dist.push_back(.001+.01*q+.007*e);
        for(int j=i;j<i+4;j++) {
            graph[j]={i,i+1,i+2,i+3};
            h.nut.push_back(.001+.00003*j);
            h.k.push_back(.001+.01*(j%3));
            h.tau.push_back(.12+.02*(j%7));
            for(int a=0;a<3;a++) h.u[a*h.m+j]=std::cos(j*1.3+a);
        }
    }
    h.off.push_back(h.dist.size());
    h.A.make(graph,3,3); h.B.make(graph,1,3); h.D.make(graph,1,3);
    h.G.make(graph,3,1); h.C.make(graph); h.M.make(graph);
    h.assemble(true);
    h.D.v=h.B.v; h.G.v=h.staticG;
    auto r=h.request();
    r.fast_interior=2; r.variant=1; r.wall_offsets=h.woff.data();
    tet::assemble_cpu(r);
    require(!h.err,"invalid reference flow operator");
    Vec a=h.A.v,d=h.D.v,g=h.G.v,c=h.C.v,f=h.f;
    auto check=[](const Vec& reference,const Vec& actual,const char* name) {
        for(size_t i=0;i<reference.size();i++)
            require(std::abs(reference[i]-actual[i])<2.e-13*(1.+std::abs(reference[i])),name);
    };
    h.assemble();
    check(a,h.A.v,"batch A"); check(d,h.D.v,"batch D"); check(g,h.G.v,"batch G");
    check(c,h.C.v,"batch C"); check(f,h.f,"batch traction");
    h.scalar(3);
    for(int mode=0;mode<2;mode++) {
        h.scalar(mode);
        auto matrix=h.M.v,rhs=h.load;
        h.M.v=h.staticM;
        std::fill(h.load.begin(),h.load.end(),0.);
        rn::ScalarRequest s{h.request(),h.tau.data(),h.dist.data(),h.M.csr(h.m),h.load.data(),
                            nullptr,nullptr,mode,1,h.off.data()};
        for(int e=0;e<h.ne;e++) rn::element_direct(s,e);
        require(!h.err,"invalid reference scalar operator");
        check(h.M.v,matrix,"batch SST matrix"); check(h.load,rhs,"batch SST load");
        for(double& v:(mode?h.tau:h.k)) v*=1.17;
    }
    Vec ref(h.m);
    rn::NutRequest p{h.m,h.cells.data(),h.points.data(),h.u.data(),h.k.data(),h.tau.data(),
                     h.dist.data(),h.off.data(),h.physics,1,ref.data(),nullptr,&h.err};
    rn::nut_kernel(h.ne,p);
    require(!h.err,"invalid reference projection");
#ifdef NODALS_MPI_AVX2
    rn::ScalarRequest s{h.request(),h.tau.data(),h.dist.data(),h.M.csr(h.m),nullptr,
                        h.num.data(),nullptr,2,1,h.off.data()};
    h.batched_sst<2>(s);
    check(ref,h.num,"batch projection");
#endif
}

void test(bool local) {
    Mesh h;
    h.n=4;
    h.nodes=Layout(h.n);
    int total=h.nodes.total;
    Ids nodes(total);
    std::iota(nodes.begin(),nodes.end(),0);
    h.halo=Halo(h.nodes,nodes);
    h.m=h.halo.width();
    h.k.assign(total,1.);
    h.tau=h.k;
    h.load.assign(total,2.4);
    h.inlet.resize(total);
    h.wall.resize(total);
    h.color.resize(total);
    h.colors.resize(local?1:2);
    h.diagonal.resize(total);
    for(int i=0;i<total;i++){
        int g=h.halo.gid(i);
        h.inlet[i]=g==0;
        h.wall[i]=g==2;
        h.color[i]=!g?-1:(local?0:g%2);
        if(g && i<h.n) h.colors[h.color[i]].push_back(i);
        for(int j=g-1;j<=g+1;j++) if(j>=0 && j<total){
            if(j==g) h.diagonal[i]=h.M.v.size();
            h.M.v.push_back(j==g?4:-1);
            h.M.col.push_back(h.halo.local(j));
        }
        h.M.row.push_back(h.M.v.size());
    }
    Simple solver;
    for(int c=0;c<int(h.colors.size());c++) solver.links.emplace_back(h,c);
    Options cfg{};
    cfg.k_sweeps=2;
    cfg.tau_sweeps=3;
    cfg.ur=.5; cfg.damp=.9; cfg.sweeps=2;
    // Each rank computes the full expected vector independently. In the
    // local scheme, crossing a partition reads the previous sweep.
    auto oracle=[&](int passes,bool wall,double damp){
        Vec y(total,1.);
        for(int pass=0;pass<passes;pass++){
            Vec old=y;
            for(int c=0;c<(local?1:2);c++) for(int j=1;j<total;j++){
                if((wall && j==2)||(!local && j%2!=c)) continue;
                auto at=[&](int q){return q==total?0.:((local && j/4!=q/4)?old[q]:y[q]);};
                y[j]+=damp*((2.4+at(j-1)+at(j+1))/4-y[j]);
            }
        }
        return y;
    };
    for(int mode=0;mode<2;mode++){
        Transport tr;
        auto result=tr.solve(h,mode,cfg,solver.links);
        require(result.it==2+mode,"wrong scalar sweep count");
        Vec target=oracle(2+mode,mode,1.);
        double r=0,b=0;
        for(int g=1;g<total;g++) if(!mode||g!=2) {
            r+=std::pow(2.4-4*target[g]+target[g-1]+(g+1<total?target[g+1]:0),2);
            b+=std::pow(2.4-4+1+(g+1<total?1:0),2);
        }
        require(std::abs(result.rel-std::sqrt(r/b))<1.e-12,"bad true residual");
        for(int i=0;i<total;i++){
            double y=(mode?h.tau:h.k)[i];
            require(std::abs(y-(1.+target[h.halo.gid(i)])*.5)<1.e-12,"wrong scalar candidate");
        }
    }
    h.u.assign(3*total,1.); h.f.assign(3*total,2.4); h.p.assign(total,0.);
    h.G.row.resize(3*total+1,0); h.C.row.resize(total+1,0); h.D.row.resize(total+1,0);
    solver.forcing.resize(3*total); solver.rhs.resize(h.n);
    solver.schur.raw.assign(h.n, Block{.25,0,0,0,.25,0,0,0,.25});
    for(int d=0;d<3;d++) for(int i=0;i<total;i++){
        for(int q=h.M.row[i];q<h.M.row[i+1];q++){
            h.A.v.push_back(h.M.v[q]);
            h.A.col.push_back(d*total+h.M.col[q]);
        }
        h.A.row.push_back(h.A.v.size());
    }
    solver.predict(h,cfg);
    Vec target=oracle(2,false,.9);
    for(int d=0;d<3;d++) for(int i=0;i<total;i++)
        require(std::abs(h.u[d*total+i]-target[h.halo.gid(i)])<1.e-12,"wrong block sweep");
}
} // namespace dist

int main(int argc,char** argv) {
    MPI_Init(&argc,&argv);
    MPI_Comm_size(MPI_COMM_WORLD,&dist::size);
    MPI_Comm_rank(MPI_COMM_WORLD,&dist::rank);
    try {
        for(int mode:{0,tet::LEGACY_METRIC|tet::ALGEBRAIC_TAU|tet::LEGACY_QUADRATURE})
            for(int mask:{0,1,2,4,8,3}) {
                dist::test_assembly(mask,mode);
                dist::test_batches(mask,mode);
            }
        if(!dist::rank) std::cout<<"Flow and SST assembly match the native operators."<<std::endl;
        for(bool local:{false,true}) dist::test(local);
        if(!dist::rank) std::cout<<"Both sweep orders match the serial reference."<<std::endl;
    } catch(const std::exception& e) {
        std::cerr<<"Sweep test failed on rank "<<dist::rank<<" "<<e.what()<<std::endl;
        MPI_Abort(MPI_COMM_WORLD,1);
        return 1;
    }
    MPI_Finalize();
}
