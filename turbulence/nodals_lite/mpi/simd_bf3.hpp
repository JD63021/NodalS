#pragma once
#ifdef NODALS_MPI_AVX2
namespace dist::simd {

// Eight single-face elements with the same local face. FP32 volume
// moments follow tet::lr32. Geometry, wall state and global scatter stay
// FP64. The 13th velocity basis is the scalar face bubble times its normal.
struct WallOperator {
    F entries[tet::entries];
    void build(const tet::Request& r,const tet::Work* w,int opposite) {
        namespace bf=tet::lr32;
        const auto p=bf::params(r).p;
        const int* face=w[0].f[0].local;
        F grad[4][3],vel[12],nt[4],n[3],vol,m2,g2,metric[3][3];
        for(int l=0;l<8;l++) {
            const auto& geo=w[l].g;
            vol[l]=geo.vol; m2[l]=geo.m2; g2[l]=geo.g2;
            for(int i=0;i<4;i++) {
                nt[i][l]=w[l].nut[i];
                for(int b=0;b<3;b++) {
                    grad[i][b][l]=geo.g[i][b];
                    vel[4*b+i][l]=w[l].u[4*b+i];
                }
            }
            for(int b=0;b<3;b++) {
                n[b][l]=w[l].f[0].n[b];
                for(int j=0;j<3;j++) metric[b][j][l]=geo.metric[b][j];
            }
        }
        F coeff[12],alpha{},gn[3]{},ng[4],gg[4][4];
        for(int i=0;i<12;i++) {
            coeff[i]=i%4==opposite?F{}:(-20.f/27)*n[i/4];
            alpha+=coeff[i]*vel[i];
        }
        for(int i=0;i<4;i++) {
            for(int b=0;b<3;b++) gn[b]+=nt[i]*grad[i][b];
            ng[i]=dot3(n,grad[i]);
            for(int j=0;j<4;j++) gg[i][j]=dot3(grad[i],grad[j]);
        }
        const F nn=dot3(n,n),gnn=dot3(gn,n);
        F viscosity{},tm{},tc{},conv[4][4]{},stream[4][4]{},advTm[4]{};
        F advBubble[4]{},advStrong[4][3]{},strong[3]{},bubbleAdv{},bubbleDiv{},self{};
        // Retain just the data needed for Galerkin cross terms. These
        // are accumulated AFTER stabilization to preserve rounding.
        struct Cross { F weight,nu,grad[3],adv,div,wind[4]; float N[4],value; } cross[27];
        int nq=p.formulation&tet::LEGACY_QUADRATURE?27:24;
        for(int q=0;q<nq;q++) {
            Cross& z=cross[q];
            float weight;
            auto& N=z.N;
            bf::rule(q,N,weight,p.formulation);
            z.weight=weight*vol;
            F wind[3]{},nu=_mm256_set1_ps(p.nu);
            for(int i=0;i<4;i++) {
                nu+=nt[i]*N[i];
                for(int b=0;b<3;b++) wind[b]+=N[i]*vel[4*b+i];
            }
            z.nu=nu-p.nu;
            z.value=27*N[face[0]]*N[face[1]]*N[face[2]];
            F lap{},hn[3]{};
            for(auto& value:z.grad) value=F{};
            for(int b=0;b<3;b++) {
                int i=face[b],j=face[(b+1)%3],k=face[(b+2)%3];
                float h=27*N[i];
                lap+=2*h*gg[j][k];
                for(int l=0;l<3;l++) {
                    z.grad[l]+=27*N[j]*N[k]*grad[i][l];
                    hn[l]+=h*(grad[j][l]*ng[k]+grad[k][l]*ng[j]);
                }
            }
            for(int b=0;b<3;b++) wind[b]+=alpha*z.value*n[b];
            bool algebraic=p.formulation&tet::ALGEBRAIC_TAU;
            F rate=algebraic?F{}:36.f*nu*nu*m2;
            for(int b=0;b<3;b++) for(int j=0;j<3;j++)
                rate+=wind[b]*metric[b][j]*wind[j];
            F tau=algebraic?1.f/(_mm256_sqrt_ps(_mm256_max_ps(F{},rate))+6.f*nu*_mm256_sqrt_ps(m2))
                           :1.f/_mm256_sqrt_ps(rate);
            require(_mm256_movemask_ps(_mm256_cmp_ps(nu,F{},_CMP_GT_OQ))==255,"invalid BF3 viscosity");
            F t=z.weight*tau,h=z.weight*(1.f/(tau*g2));
            z.div=dot3(n,z.grad);
            z.adv=dot3(wind,z.grad);
            F residual[3],gnGrad=dot3(gn,z.grad);
            for(int b=0;b<3;b++) {
                residual[b]=n[b]*(z.adv-gnGrad)-gnn*z.grad[b]
                           -nu*(n[b]*lap+hn[b]/3.f)+2.f/3*gn[b]*z.div;
                strong[b]+=t*residual[b];
            }
            tm+=t; tc+=h; viscosity+=z.weight*z.nu;
            bubbleDiv+=h*z.div; bubbleAdv+=t*z.adv;
            for(int i=0;i<4;i++) z.wind[i]=dot3(wind,grad[i]);
            for(int i=0;i<4;i++) {
                F adv=t*z.wind[i];
                advTm[i]+=adv;
                advBubble[i]+=adv*z.adv;
                for(int b=0;b<3;b++) advStrong[i][b]+=adv*residual[b];
                for(int j=0;j<4;j++) {
                    conv[i][j]+=z.weight*N[i]*z.wind[j];
                    stream[i][j]+=adv*z.wind[j];
                }
            }
            F visc=nn*dot3(z.grad,z.grad)+z.div*z.div-2.f/3*z.div*z.div;
            self+=z.weight*(z.nu*visc+nn*z.value*z.adv);
            self+=p.gd*h*z.div*z.div+p.supg*t*z.adv*dot3(n,residual);
        }
        // Strong viscosity-gradient residual shared by SUPG and PSPG.
        F visc[4][3][3],left[12],right[12];
        for(int i=0;i<4;i++) {
            F v=dot3(gn,grad[i]);
            for(int b=0;b<3;b++) for(int j=0;j<3;j++)
                visc[i][b][j]=-(b==j?v:F{})-gn[j]*grad[i][b]+2.f/3*gn[b]*grad[i][j];
            for(int b=0;b<3;b++) {
                int k=4*b+i;
                F v{};
                for(int j=0;j<3;j++) v+=n[j]*visc[i][j][b];
                left[k]=p.gd*grad[i][b]*bubbleDiv+p.supg*advStrong[i][b];
                right[k]=p.gd*bubbleDiv*grad[i][b]+p.supg*(n[b]*advBubble[i]+v*bubbleAdv);
            }
        }
        for(int q=0;q<nq;q++) {
            const auto& z=cross[q];
            for(int i=0;i<4;i++) {
                F product=dot3(grad[i],z.grad);
                for(int b=0;b<3;b++) {
                    int k=4*b+i;
                    F common=n[b]*product+z.grad[b]*ng[i];
                    left[k]+=z.weight*(z.nu*(common-2.f/3*grad[i][b]*z.div)+n[b]*z.N[i]*z.adv);
                    right[k]+=z.weight*(z.nu*(common-2.f/3*z.div*grad[i][b])+n[b]*z.value*z.wind[i]);
                }
            }
        }
        // Validate all eight lanes together, including ghost contributions.
        F invalid{};
        auto put=[&](int k,F x) {
            entries[k]=x;
            F absolute=_mm256_andnot_ps(_mm256_set1_ps(-0.f),x);
            invalid=_mm256_or_ps(invalid,_mm256_cmp_ps(absolute,_mm256_set1_ps(INFINITY),_CMP_NLT_UQ));
        };
        // Expand the bubble basis back into the 12 nodal velocities.
        for(int i=0;i<4;i++) for(int j=0;j<4;j++) {
            put(288+4*i+j,p.pspg*tm*gg[i][j]);
            F db=-p.pspg*dot3(grad[i],strong),gb=p.supg*bubbleAdv*ng[j];
            for(int b=0;b<3;b++) {
                int row=4*b+i;
                F v{};
                for(int l=0;l<3;l++) v+=grad[i][l]*visc[j][l][b];
                put(192+12*i+4*b+j,-p.pspg*(grad[i][b]*advTm[j]+tm*v)+db*coeff[4*b+j]);
                put(240+4*row+j,p.supg*advTm[i]*grad[j][b]+coeff[row]*gb);
                for(int l=0;l<3;l++) {
                    int col=4*l+j;
                    F vm=(b==l?gg[i][j]:F{})+grad[i][l]*grad[j][b]-2.f/3*grad[i][b]*grad[j][l];
                    F entry=viscosity*vm+(b==l?conv[i][j]+p.supg*stream[i][j]:F{})
                        +p.gd*tc*grad[i][b]*grad[j][l]+p.supg*advTm[i]*visc[j][b][l];
                    entry+=coeff[row]*right[col]+coeff[col]*left[row];
                    put(12*row+col,entry+coeff[row]*self*coeff[col]);
                }
            }
        }
        require(!_mm256_movemask_ps(invalid),"nonfinite BF3 operator");
    }
};
} // namespace dist::simd
#endif
