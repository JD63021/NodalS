// Exercise distributed transfer, Galerkin refresh and Krylov convergence
// independently of the RANS case. Includes a rank with zero fine rows.
#include "amg.hpp"
#include <iostream>

namespace dist {
void check(bool value,const char* msg) { require(value,msg); }

void check_index_limit() {
    // Zero-based index 65535 fits in uint16_t. The next one must stay wide.
    for(int n:{65536,65537}) {
        Matrix a;
        a.rows.n=n;
        a.ptr.assign(n+1,1);
        a.ptr[0]=0;
        a.ptr[n]=2;
        a.col={n-1,0};
        a.val={.25,.25};
        SymmetricSweep packed;
        packed.auto_indices=true;
        PackedValues<double> coeff;
        packed.update(a,true,coeff);
        check(packed.local_count()==1,"packed index count");
        if(n==65536)
            check(packed.cols16.size()==1 && packed.cols16[0]==65535,"16-bit index limit");
        else
            check(packed.cols.size()==1 && packed.cols[0]==65536,"32-bit index fallback");
    }
}

void test(int active,PressureMode mode,int cap=4,bool tune=false) {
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
    pcg.root.mode=mode;
    pcg.root.interp_max=cap;
    pcg.root.packed.auto_indices=tune;
    pcg.batch_dots=tune;
    for(int pass=0;pass<4;pass++) {
        // Vary off-diagonal values too, so using a lagged packed operator
        // in the Krylov product fails the full-precision residual check.
        if(pass) for(double& v:a.val) v*=1.003;
        for(int i=0;i<layout.n;i++) a.val[a.ptr[i+1]-1]+=.002*pass;
        if(pass==2) {
            Vec old=pcg.root.coarse->A.val;
            pcg.refresh_fine(a);
            check(pcg.root.A.val==a.val,"fine matrix was not updated");
            check(pcg.root.coarse->A.val==old,"unexpected coarse refresh");
            for(int i=0;i<layout.n;i++)
                check(pcg.root.fp64.diag[i]==a.val[a.ptr[i+1]-1],"stale fine diagonal");
        } else if(pass!=1) pcg.refresh(a,indices,pass==0);
        // Compare the smoother action with its own current full matrix on
        // every level, including the fine-only and fully lagged refreshes.
        for(Level* l=&pcg.root;l->coarse;l=l->coarse.get()) {
            if(tune) {
                check(l->packed.auto_indices && l->packed.cols.empty(),"missed narrow level");
                check(l->packed.cols16.size()==size_t(l->packed.ptr.back()),"local index count");
            }
            Vec input(l->A.rows.n),expected,actual;
            for(int i=0;i<l->A.rows.n;i++) input[i]=std::sin(.13*(l->A.rows.first+i));
            l->A.mul(input,expected);
            if(mode==PressureMode::mixed) {
                vector<float> single(input.begin(),input.begin()+l->A.rows.n),out;
                l->apply(single,out,nullptr);
                actual.assign(out.begin(),out.end());
                check(l->p32.size()==l->P.val.size() && l->r32.size()==l->R.val.size(),
                      "mixed transfer dimensions");
            } else l->apply(input,actual,nullptr);
            for(int i=0;i<l->P.rows.n;i++) {
                int width=l->P.ptr[i+1]-l->P.ptr[i];
                check(width>0 && width<=cap,"AMG row exceeds requested interpolation cap");
            }
            double error=0;
            for(int i=0;i<l->A.rows.n;i++) {
                check(std::isfinite(actual[i]),"nonfinite smoother action");
                error=std::max(error,std::abs(actual[i]-expected[i]));
            }
            double tolerance=mode==PressureMode::mixed?2.e-5:1.e-11;
            check(global(error,MPI_MAX)<tolerance,"smoother differs from full CSR");
        }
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
        PressureStats stats;
        SolveInfo z=pcg.solve(a,rhs,x,1.e-10,150,pass%2?&stats:nullptr,pass!=1);
        check(z.rel<1.01e-10,"true residual missed tolerance");
        if(pass%2) {
            if(size==1) check(stats.dot_batches==0,"unexpected serial reduction");
            else if(tune) check(stats.dot_batches>=z.it+2 && stats.dot_batches<3*z.it+2,
                               "unexpected batched reduction count");
            else check(stats.dot_batches==3*z.it+2,"unexpected standard reduction count");
        }
        // Correction reuses the halo left by the last true residual.
        Vec copy(x.begin(),x.begin()+layout.n);
        a.halo.sync(copy);
        check(copy==x,"stale pressure ghost values");
        Vec ax;
        a.mul(copy,ax);
        for(int i=0;i<layout.n;i++) ax[i]=rhs[i]-ax[i];
        double independent=std::sqrt(dot(ax,ax,layout.n)/dot(rhs,rhs,layout.n));
        check(std::abs(independent-z.rel)<1.e-14,"reported residual differs from FP64 CSR");
        if(compact_schur(mode)) {
            // Both the reused and separately refreshed products must match
            // the latest S, even when the preconditioner has older values.
            auto& d=pcg.root.fp64;
            pcg.root.packed.mul(a,pass==1?pcg.current_coeff:d.coeff,
                                pass==1?pcg.current_diag:d.diag,exact,ax,nullptr);
            for(int i=0;i<layout.n;i++)
                check(std::abs(ax[i]-rhs[i])<1.e-12,"packed Schur action mismatch");
        }
        for(int i=0;i<layout.n;i++) x[i]-=exact[i];
        check(std::sqrt(dot(x,x,layout.n)/dot(exact,exact,layout.n))<1.e-8,"solution mismatch");
        if(!rank) std::cout<<"mode="<<int(mode)<<" tuned="<<tune<<" cap="<<cap<<" active="<<active<<" pass="<<pass<<" pcg="<<z.it
                           <<" relative residual="<<z.rel<<std::endl;
    }
    Vec zero(layout.n),x(a.halo.width(),1.);
    auto z=pcg.solve(a,zero,x,1.e-10,150);
    check(!z.it && z.rel==0.,"zero pressure RHS should exit early");
    if(mode!=PressureMode::baseline) check(int(x.size())==a.halo.width(),"zero RHS ghost width");
    for(double v:x) check(v==0.,"zero RHS retained a correction");
}
}

int main(int argc,char** argv) {
    MPI_Init(&argc,&argv);
    MPI_Comm_size(MPI_COMM_WORLD,&dist::size);
    MPI_Comm_rank(MPI_COMM_WORLD,&dist::rank);
    try {
        using Mode=dist::PressureMode;
        dist::check_index_limit();
        for(Mode mode:{Mode::baseline,Mode::overlap,Mode::compact,Mode::schur,Mode::mixed}) {
            dist::test(dist::size,mode);
            if(dist::size>1) dist::test(dist::size-1,mode);
        }
        dist::test(dist::size,Mode::mixed,3);
        dist::test(dist::size,Mode::mixed,2);
        dist::test(dist::size,Mode::mixed,4,true);
        if(dist::size>1) dist::test(dist::size-1,Mode::mixed,4,true);
        if(!dist::rank) std::cout<<"All pressure modes passed."<<std::endl;
    } catch(const std::exception& e) {
        std::cerr<<"AMG verification failed on rank "<<dist::rank<<" "<<e.what()<<std::endl;
        MPI_Abort(MPI_COMM_WORLD,1);
        return 1;
    }
    MPI_Finalize();
}
