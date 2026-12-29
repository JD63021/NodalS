// Exercise distributed transfer, Galerkin refresh and Krylov convergence
// independently of the RANS case. Includes a rank with zero fine rows.
#include "amg.hpp"
#include <iostream>

namespace dist {
void check(bool value,const char* msg) { require(value,msg); }

void test(int active) {
    const int m=521;
    Layout layout(rank>=active?0:((rank+1)*m/active-rank*m/active));
    Matrix a;
    Ids indices;
    Vec exact;
    for(int i=0;i<layout.n;i++) {
        int g=layout.first+i;
        indices.push_back(g);
        exact.push_back(std::sin(.017*g)+.04*std::cos(.3*g));
        double diagonal=.01;
        for(int d:{-23,-1,1,23}) if(g+d>=0 && g+d<m) {
            double v=std::abs(d)==1?1.:.13;
            a.col.push_back(g+d);
            a.val.push_back(-v);
            diagonal+=v;
        }
        a.col.push_back(g);
        a.val.push_back(diagonal);
        a.ptr.push_back(a.col.size());
    }
    a.finish(layout,layout);
    Pressure pcg;
    for(int pass=0;pass<4;pass++) {
        for(int i=0;i<layout.n;i++) a.val[a.ptr[i+1]-1]+=.002*pass;
        if(pass==2) {
            Vec old=pcg.root.coarse->A.val;
            pcg.refresh_fine(a);
            check(pcg.root.A.val==a.val,"fine matrix was not updated");
            check(pcg.root.coarse->A.val==old,"unexpected coarse refresh");
            for(int i=0;i<layout.n;i++)
                check(pcg.root.diag[i]==a.val[a.ptr[i+1]-1],"stale fine diagonal");
        } else if(pass!=1) pcg.refresh(a,indices,pass==0);
        // The first Galerkin product is intentionally lagged during pass 2.
        Level *first=pass==2?pcg.root.coarse.get():&pcg.root;
        for(Level *l=first;l->coarse;l=l->coarse.get()) {
            auto& c=l->coarse->A;
            Vec x(c.rows.n),px,apx,rapx,cx;
            for(int i=0;i<c.rows.n;i++) x[i]=std::cos(.17*(i+c.rows.first));
            l->P.mul(x,px);
            l->A.mul(px,apx);
            l->R.mul(apx,rapx);
            c.mul(x,cx);
            double mismatch=0;
            for(int i=0;i<c.rows.n;i++) mismatch=std::max(mismatch,std::abs(rapx[i]-cx[i]));
            check(global(mismatch,MPI_MAX)<1.e-11,"Galerkin product mismatch");
            double v=dot(px,apx,l->A.rows.n);
            check(std::abs(v-dot(x,rapx,c.rows.n))<1.e-10,"transfer transpose mismatch");
        }
        Vec rhs,x;
        a.mul(exact,rhs);
        SolveInfo z=pcg.solve(a,rhs,x,1.e-10,150);
        check(z.rel<1.01e-10,"true residual missed tolerance");
        for(int i=0;i<layout.n;i++) x[i]-=exact[i];
        check(std::sqrt(dot(x,x,layout.n)/dot(exact,exact,layout.n))<1.e-8,"solution mismatch");
        if(!rank) std::cout<<"active="<<active<<" pass="<<pass<<" pcg="<<z.it
                           <<" relative residual="<<z.rel<<std::endl;
    }
}
}

int main(int argc,char** argv) {
    MPI_Init(&argc,&argv);
    MPI_Comm_size(MPI_COMM_WORLD,&dist::size);
    MPI_Comm_rank(MPI_COMM_WORLD,&dist::rank);
    try {
        dist::test(dist::size);
        if(dist::size>1) dist::test(dist::size-1);
    } catch(const std::exception& e) {
        std::cerr<<"AMG verification failed on rank "<<dist::rank<<" "<<e.what()<<std::endl;
        MPI_Abort(MPI_COMM_WORLD,1);
        return 1;
    }
    MPI_Finalize();
}
