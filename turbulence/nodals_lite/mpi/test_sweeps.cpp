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
            for(int mask:{0,1,2,4,8,3}) dist::test_assembly(mask,mode);
        if(!dist::rank) std::cout<<"Flow assembly matches the native operators."<<std::endl;
        for(bool local:{false,true}) dist::test(local);
        if(!dist::rank) std::cout<<"Both sweep orders match the serial reference."<<std::endl;
    } catch(const std::exception& e) {
        std::cerr<<"Sweep test failed on rank "<<dist::rank<<" "<<e.what()<<std::endl;
        MPI_Abort(MPI_COMM_WORLD,1);
        return 1;
    }
    MPI_Finalize();
}
