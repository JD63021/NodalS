#pragma once
// Build with NATIVE=1 on AVX2 hosts. Each lane owns one tetrahedron.
// No horizontal reductions, relaxed floating point or external vector library.
#if defined(__AVX2__) && (defined(__GNUC__) || defined(__clang__)) && !defined(NODALS_MPI_NO_AVX2)
#define NODALS_MPI_AVX2
#include <immintrin.h>
namespace dist::simd {
using D=__m256d;
using F=__m256;
inline D dot3(const D* a,const D* b) { return a[0]*b[0]+a[1]*b[1]+a[2]*b[2]; }
inline F dot3(const F* a,const F* b) { return a[0]*b[0]+a[1]*b[1]+a[2]*b[2]; }
inline D lower(D x,double floor) { return _mm256_max_pd(_mm256_set1_pd(floor),x); }
inline D limit(D x) { return _mm256_min_pd(_mm256_set1_pd(10.),x); }
// Only nonnegative, clamped arguments. tanh(22) rounds to 1 in FP64.
inline D blend(D x) {
    D y;
    for(int l=0;l<4;l++) y[l]=x[l]>=22.?1.:std::tanh(x[l]);
    return y;
}
struct Rule {
    struct Point { double N[4],w; } bulk[4],wall[27]{};
    int count;
    explicit Rule(int mode=0):count(mode&tet::LEGACY_QUADRATURE?27:24) {
        for(int i=0;i<4;i++) tet::rule_light(i,bulk[i].N,bulk[i].w);
        for(int i=0;i<count;i++) tet::rule(i,wall[i].N,wall[i].w,mode);
    }
};
struct Strain { D magnitude,production; };
inline Strain strain(const D gu[3][3]) {
    D s{},div{};
    for(int a=0;a<3;a++) {
        div+=gu[a][a];
        for(int b=0;b<3;b++) {
            D v=gu[a][b]+gu[b][a];
            s+=.5*v*v;
        }
    }
    return {_mm256_sqrt_pd(s),lower(s-2./3*div*div,0.)};
}

// Static mesh data in lane order. Reuse the same geometry for the two
// equations. The symmetric velocity metric only needs six stored entries.
struct Cells {
    int e[4];
    D g[4][3],metric[6],vol,m2;
    void init(const tet::Request& r,const int* ids,D* normal) {
        for(int lane=0;lane<4;lane++) {
            e[lane]=ids[lane];
            tet::Work w;
            require(tet::load(r,ids[lane],w),"invalid SST cell");
            vol[lane]=w.g.vol;
            m2[lane]=w.g.m2;
            for(int a=0,k=0;a<3;a++) {
                for(int b=a;b<3;b++) metric[k++][lane]=w.g.metric[a][b];
                for(int i=0;i<4;i++) g[i][a][lane]=w.g.g[i][a];
                if(normal) normal[a][lane]=w.f[0].n[a];
            }
        }
    }
};
struct Wall { D normal[3]; };
struct Group {
    vector<Cells> cells;
    vector<Wall> walls;
    vector<Strain> rates;
    int face[3]{};
    Ids tail;
    void init(const tet::Request& r,const Ids& ids,int opposite,int nq) {
        for(int i=0,j=0;i<4;i++) if(opposite>=0 && i!=opposite) face[j++]=i;
        cells.resize(ids.size()/4);
        if(opposite>=0) walls.resize(cells.size());
        rates.resize(cells.size()*nq);
        for(size_t i=0;i<cells.size();i++)
            cells[i].init(r,ids.data()+4*i,opposite<0?nullptr:walls[i].normal);
        tail.assign(ids.begin()+4*cells.size(),ids.end());
    }
};

// mode 0 builds k, mode 1 builds tau with the NEW k, mode 2 projects
// viscosity with both new scalars. Strain is independent of k and tau.
// It is written by mode 0 after correction and consumed before u changes.
template<int mode,bool wall>
inline void evaluate(Group& group,const Rule& rule,const rn::ScalarRequest& s,
                     const vector<std::array<int,16>>& slots,int owned) {
    const auto& r=s.r;
    const int nq=wall?rule.count:4;
    const auto* points=wall?rule.wall:rule.bulk;
    const double nu=r.p.nu;
    for(size_t idx=0;idx<group.cells.size();idx++) {
        const Cells& c=group.cells[idx];
        Strain* rates=group.rates.data()+idx*(wall?nq:1);
        D K[4],T[4],U[4][3],gk[3]{},gt[3]{},gu[3][3]{},gg[4][4],amp[3];
        D A[4][4]{},rhs[4]{};
        const double* dist[4];
        for(int l=0;l<4;l++) {
            int e=c.e[l];
            dist[l]=s.dist+s.dist_offsets[e];
            for(int i=0;i<4;i++) {
                int n=r.cells[e].node[i];
                K[i][l]=r.k[n];
                T[i][l]=s.tau[n];
                if constexpr(mode!=2)
                    for(int a=0;a<3;a++) U[i][a][l]=r.u[a*r.np+n];
            }
        }
        if constexpr(mode!=2) {
            for(int i=0;i<4;i++) {
                for(int a=0;a<3;a++) {
                    gk[a]+=K[i]*c.g[i][a];
                    gt[a]+=T[i]*c.g[i][a];
                    if constexpr(mode==0)
                        for(int b=0;b<3;b++) gu[a][b]+=U[i][a]*c.g[i][b];
                }
                for(int j=0;j<4;j++) gg[i][j]=dot3(c.g[i],c.g[j]);
            }
            if constexpr(wall) {
                const auto& n=group.walls[idx].normal;
                D un{};
                for(int i:group.face) for(int a=0;a<3;a++) un+=U[i][a]*n[a];
                for(int a=0;a<3;a++) amp[a]=(-20./27*un)*n[a];
            } else if constexpr(mode==0) rates[0]=strain(gu);
        }
        for(int q=0;q<nq;q++) {
            const double* N=points[q].N;
            D wt=points[q].w*c.vol,k{},tau{},u[3]{};
            for(int i=0;i<4;i++) {
                k+=N[i]*K[i]; tau+=N[i]*T[i];
                if constexpr(mode!=2) for(int a=0;a<3;a++) u[a]+=N[i]*U[i][a];
            }
            Strain& rate=rates[wall?q:0];
            if constexpr(wall && mode!=2) {
                int i=group.face[0],j=group.face[1],m=group.face[2];
                double value=27*N[i]*N[j]*N[m];
                for(int a=0;a<3;a++) u[a]+=amp[a]*value;
                if constexpr(mode==0) {
                    D corrected[3][3];
                    for(int b=0;b<3;b++) {
                        D grad=27*N[j]*N[m]*c.g[i][b]+27*N[m]*N[i]*c.g[j][b]+27*N[i]*N[j]*c.g[m][b];
                        for(int a=0;a<3;a++) corrected[a][b]=gu[a][b]+amp[a]*grad;
                    }
                    rate=strain(corrected);
                }
            }
            k=lower(k,1.e-12);
            tau=lower(tau,1.e-8);
            D y=lower(_mm256_set_pd(dist[3][q],dist[2][q],dist[1][q],dist[0][q]),1.e-8);
            D y2=y*y,omega=1./tau;
            D a11=_mm256_sqrt_pd(k)/(.09*omega*y),a12=(500*nu)/(y2*omega);
            // F2 is bounded by one. Skip its evaluation when it cannot
            // activate the SST viscosity limiter in any of the four lanes.
            D denom=.31*omega;
            if(_mm256_movemask_pd(_mm256_cmp_pd(rate.magnitude,denom,_CMP_GT_OQ))) {
                D a2=limit(_mm256_max_pd(2.*a11,a12));
                denom=_mm256_max_pd(denom,rate.magnitude*blend(a2*a2));
            }
            D nut=.31*k/denom;
            if constexpr(mode==2) {
                for(int i=0;i<4;i++) rhs[i]+=wt*N[i]*nut;
            } else {
                D gw[3];
                for(int a=0;a<3;a++) gw[a]=-omega*omega*gt[a];
                D dk=dot3(gk,gw),CD=lower(2.*.856*dk/omega,1.e-10);
                D a1=limit(_mm256_min_pd(_mm256_max_pd(a11,a12),4.*.856*k/(CD*y2)));
                D F1=blend(a1*a1*a1*a1);
                D pk=_mm256_min_pd(nut*rate.production,.9*k*omega);
                D diff,react,src;
                if constexpr(mode==0) {
                    diff=nu+(.85*F1+1.-F1)*nut;
                    react=.09*omega;
                    src=pk;
                } else {
                    D gamma=5./9*F1+.44*(1.-F1);
                    D op=gamma*_mm256_blendv_pd(rate.production,pk/lower(nut,1.e-20),
                              _mm256_cmp_pd(nut,_mm256_set1_pd(1.e-12*nu),_CMP_GT_OQ));
                    D cross=2.*.856*(1.-F1)*dk/omega;
                    diff=nu+(.5*F1+.856*(1.-F1))*nut;
                    react=2.*diff*dot3(gw,gw)*tau*tau+(op+lower(cross,0.))*tau;
                    src=.075*F1+.0828*(1.-F1)+lower(-cross,0.)*tau*tau;
                }
                D metric{},adv[4];
                constexpr int index[3][3]={{0,1,2},{1,3,4},{2,4,5}};
                for(int a=0;a<3;a++) for(int b=0;b<3;b++)
                    metric+=u[a]*c.metric[index[a][b]]*u[b];
                D tm=(r.p.formulation&tet::ALGEBRAIC_TAU)
                    ?1./(_mm256_sqrt_pd(lower(metric,0.))+6.*diff*_mm256_sqrt_pd(c.m2)+react)
                    :1./_mm256_sqrt_pd(36.*diff*diff*c.m2+metric+react*react);
                for(int j=0;j<4;j++) adv[j]=dot3(u,c.g[j]);
                for(int i=0;i<4;i++) {
                    D test=N[i]+tm*adv[i];
                    rhs[i]+=wt*test*src;
                    for(int j=0;j<4;j++)
                        A[i][j]+=wt*((diff-nu)*gg[i][j]+test*(adv[j]+react*N[j]));
                }
            }
        }
        for(int l=0;l<4;l++) {
            int e=c.e[l];
            for(int i=0;i<4;i++) {
                int node=r.cells[e].node[i];
                if(node>=owned) continue;
                require(std::isfinite(rhs[i][l]),"nonfinite SST load");
                if constexpr(mode==2) s.num[node]+=rhs[i][l];
                else {
                    s.rhs[node]+=rhs[i][l];
                    double* dest=s.M.val+s.M.row[node];
                    for(int j=0;j<4;j++) {
                        require(std::isfinite(A[i][j][l]),"nonfinite SST matrix");
                        dest[slots[e][4*i+j]]+=A[i][j][l];
                    }
                }
            }
        }
    }
}
} // namespace dist::simd
#endif
