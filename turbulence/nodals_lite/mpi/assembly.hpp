#pragma once
// Included after the native tetrahedral operators. These specializations are
// local to the MPI worker and retain the upstream quadrature and wall model.
namespace dist {

// Common Galerkin convection and turbulent vector diffusion on P1 cells.
// The molecular part of the vector Laplacian is already in staticA.
// Each coefficient is evaluated once and used in all three velocity equations.
struct TransportPair {
    tet::V wind[4];
    double viscosity;
    explicit TransportPair(const tet::Work& w):viscosity(0) {
        for(int i=0;i<4;i++) {
            viscosity+=w.g.vol*.25*w.nut[i];
            for(int a=0;a<3;a++) {
                double u=w.u[4*a+i];
                for(int k=0;k<4;k++) u+=w.u[4*a+k];
                wind[i][a]=u;
            }
        }
    }
    double value(const tet::Geo& g,int i,int j,double gg) const {
        return g.vol/20*tet::dot(wind[i],g.g[j])+viscosity*gg;
    }
};

// One face accounts for most BF3 wall cells. The two P1/bubble Galerkin
// couplings share a viscous contraction. Visit each quadrature point once
// for all axes and both orientations. Keep distinct convection directions
// and the original FP32 order of accumulation, including the trace terms.
inline bool single_wall(const tet::Request& r,const tet::Work& w,double* values) {
    namespace bf=tet::lr32;
    bf::Work f;
    bf::convert(w,f);
    bf::Request p=bf::params(r);
    bf::LRData d;
    bf::LRStabData stab;
    bf::lr_coeff(f,d,0);
    for(int q=0;q<27;q++) if(!bf::lr_quad(p,f,d,q,d.q[q])) return false;
    for(int k=0;k<16;k++) bf::lr_moment(p,f,d,k);
    for(int i=0;i<4;i++) bf::lr_stab_moment(f,d,stab,i);
    const auto normal=f.f[0].n;
    for(int i=0;i<12;i++) {
        d.A[i][12]=bf::lr_stab_cross(p,f,d,stab,i,12);
        d.A[12][i]=bf::lr_stab_cross(p,f,d,stab,12,i);
        for(int j=0;j<12;j++) d.A[i][j]=bf::moment_entry(p,f,d.m,12*i+j);
    }
    for(const auto& z:d.q) {
        const auto& b=z.b[0];
        float div=bf::dot(normal,b.grad);
        for(int i=0;i<4;i++) {
            auto g=f.g.g[i];
            float product=bf::dot(g,b.grad), ng=bf::dot(normal,g);
            for(int a=0;a<3;a++) {
                int j=4*a+i;
                float common=normal[a]*product+b.grad[a]*ng;
                float left=common-2.f/3*g[a]*div;
                float right=common-2.f/3*div*g[a];
                d.A[j][12]+=z.w*((z.nu-p.p.nu)*left+normal[a]*z.N[i]*b.adv);
                d.A[12][j]+=z.w*((z.nu-p.p.nu)*right+normal[a]*b.val*z.adv[i]);
            }
        }
    }
    // Reuse the native bubble self interaction, pressure terms and basis map.
    for(int k=13*13-1;k<13*13+8*13;k++) bf::lr_aug(p,f,d,k,stab);
    for(int k=0;k<tet::entries;k++) {
        if(k>=144 && k<192) continue; // B is static.
        values[k]=bf::lr_final(p,f,d,k);
        if(!std::isfinite(values[k])) return false;
    }
    return true;
}
} // namespace dist
