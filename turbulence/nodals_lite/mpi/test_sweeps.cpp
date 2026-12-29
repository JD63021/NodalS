// Validate both orderings against a serial reference on a tridiagonal
// system with four owned nodes per rank. Node 0 is a prescribed inlet.
// Node 2 models a fixed wall tau but has a free k equation.
#include "solver.hpp"
#include <iostream>
namespace dist {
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
        for(bool local:{false,true}) dist::test(local);
        if(!dist::rank) std::cout<<"Both sweep orders match the serial reference."<<std::endl;
    } catch(const std::exception& e) {
        std::cerr<<"Sweep test failed on rank "<<dist::rank<<" "<<e.what()<<std::endl;
        MPI_Abort(MPI_COMM_WORLD,1);
        return 1;
    }
    MPI_Finalize();
}
