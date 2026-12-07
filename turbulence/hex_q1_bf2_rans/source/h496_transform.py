#!/usr/bin/env python3
from pathlib import Path
import sys
r=Path(sys.argv[1] if len(sys.argv)>1 else 'build_h496/source')
def patch(p,a,b):
 s=p.read_text();assert s.count(a)==1,(p,a,s.count(a));p.write_text(s.replace(a,b))
p=r/'h481_inlet.hpp'
# H485 header restored by build (90-degree tangent, not Choi's 180-degree tangent).
patch(p,'inline H481Inlet h481_inlet;','inline H481Inlet h481_inlet;\ninline double h496_target_flux=0.;')
patch(p,'p.scale=ub*area/raw;','p.scale=ub*area/raw;h496_target_flux=ub*area;')
patch(p,'(mapped?"mapped_p1":"power")','(mapped?"mapped_q1_zs":"power")')
patch(p,'(mapped?1./7.:p.exponent)','(mapped?.137:p.exponent)')
patch(p,'H485_MAPPED vertices=161 triangles=288 centerline=','H496_MAPPED_Q1 centerline=')
patch(p,'source=archived_P1','source=zs_power_nested_Q1')
patch(p,'H484 inlet quadrature outside archived P1 section','H496 inlet quadrature outside mapped Q1 section')
# Compute actual integrated inlet moments and velocity errors with the native geometry, independently of Python.
s=p.read_text();idx=s.index('inline V h481_start(')
s=s[:idx]+'''inline void h496_audit_inlet(const Mesh&m){
 const auto &p=h481_inlet;if(p.exponent>=0)throw std::runtime_error("H496 requires mapped Q1 inlet");double area=0,raw=0,Qm=0,ss=0,mx=0,minU=1e100,maxU=-1e100;int n=0;std::vector<double> a,w,u;
 for(auto f:m.f)if(f.tag==1){V X[8];for(int j=0;j<8;j++)X[j]=m.x[m.h[f.owner][j]];for(int i=0;i<3;i++)for(int j=0;j<3;j++){V r{};r[f.axis]=f.sign;r[(f.axis+1)%3]=gp[i];r[(f.axis+2)%3]=gp[j];Q q;if(!geometry(X,r,q))throw std::runtime_error("H496 geometry");V av{};for(int d=0;d<3;d++)av[d]=f.sign*q.det*q.I[f.axis][d];double wt=-dot(av,p.dir)*gw[i]*gw[j];V dr{};for(int d=0;d<3;d++)dr[d]=q.x[d]-p.center[d];double z=dot(dr,p.dir);for(int d=0;d<3;d++)dr[d]-=z*p.dir[d];double v=pow(fmax(0.,1.-sqrt(dot(dr,dr))/p.radius),.137),vv=dot(h481_velocity(p,q.x,p.dir),p.dir);if(!std::isfinite(vv)||vv<0)throw std::runtime_error("H496 invalid mapped speed");area+=wt;raw+=wt*v;Qm+=wt*vv;minU=fmin(minU,vv);maxU=fmax(maxU,vv);a.push_back(v);w.push_back(wt);u.push_back(vv);n++;}}
 double ub=h481_env("H481_BULK",1.),scale=ub*area/raw;for(int i=0;i<n;i++){double e=u[i]-scale*a[i];ss+=w[i]*e*e;mx=fmax(mx,fabs(e));}double rms=sqrt(ss/area)/ub;std::cout<<"H496_INLET_AUDIT points="<<n<<" area="<<area<<" target_flux="<<h496_target_flux<<" mapped_flux="<<Qm<<" rms_over_Ub="<<rms<<" max_error_over_Ub="<<mx/ub<<" minU="<<minU<<" maxU="<<maxU<<std::endl;if(fabs(Qm-h496_target_flux)>1e-10*h496_target_flux||rms>.01)throw std::runtime_error("H496 inlet audit failed; increase reference subdivisions or check mesh");
}
'''+s[idx:];p.write_text(s)
p=r/'pcd_export.cpp';patch(p,'h481_init_inlet(s.m,s.inletVelocity);','h481_init_inlet(s.m,s.inletVelocity);h496_audit_inlet(s.m);')
patch(p,'h492_stage("static_FE_and_persistent");','''h492_stage("static_FE_and_persistent");{auto g=P.g.get();double flux=0;for(double v:g)flux-=v;std::cout<<"H496_CONTINUITY_RHS flux="<<flux<<" target="<<h496_target_flux<<std::endl;if(fabs(flux-h496_target_flux)>1e-9*h496_target_flux)throw std::runtime_error("H496 assembled continuity flux mismatch");}''')
p=r/'h470c_aux.cpp';patch(p,'auto m=M.get(),k=K.get(),rb=R.get();','''auto m=M.get(),k=K.get(),rb=R.get();{double actual=0,expected=0;for(double v:rb)actual+=v;for(int e=0;e<h.nf;e++)for(int j=0;j<9;j++){H470CQuad z;if(!h470c_faceq(h,e,j,z))throw std::runtime_error("H496 host Robin quadrature failed");expected+=z.w;}std::cout<<"H496_PCD_ROBIN assembled_flux="<<actual<<" host_flux="<<expected<<" relative_error="<<fabs(actual-expected)/expected<<std::endl;if(!(expected>0)||fabs(actual-expected)>1e-9*expected)throw std::runtime_error("H496 PCD Robin flux mismatch");}''')
