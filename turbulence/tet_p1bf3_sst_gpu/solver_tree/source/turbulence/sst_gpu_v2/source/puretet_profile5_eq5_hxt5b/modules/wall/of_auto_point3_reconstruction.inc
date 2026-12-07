  // Reconstruct the P1+BF3 state and physical gradient at the SAME point
  // used in the wall-normal sampling cache. In state-space q1, the enriched
  // coefficients are explicitly zeroed by the outer solver.
  const double l[4]={pm.b[0],pm.b[1],pm.b[2],pm.b[3]};
  double ph[8],gr[8][3],gp[8][3];
  hxt2::tet_basis(l[0],l[1],l[2],l[3],ph,gr);
  hxt2::tet_phys_grad(gr,tg[pm.cell],gp);
  double px[8],gx[8][3];::nodals_mapped::axial(pm.cell,l,tg[pm.cell].invJ,px,gx);
  Real gu[9]={},gk[3]={},gw[3]={};
  Real kv=0,wv=0,us[3]={};
  for(int a=0;a<8;++a){
    const int g=pm.g[a];
    if(g<0){atomicAdd(bad,1ULL);return;}
    const Real ka=k[g],wa=omega[g],ua=u0[g],va=u1[g],za=u2[g];
    const Real pa=(Real)ph[a];
    kv+=ka*pa;wv+=wa*pa;
    us[0]+=ua*(Real)px[a];us[1]+=va*pa;us[2]+=za*pa;
    for(int d=0;d<3;++d){
      const Real gd=(Real)gp[a][d];
      gu[d]+=ua*(Real)gx[a][d];gu[3+d]+=va*gd;gu[6+d]+=za*gd;
      gk[d]+=ka*gd;gw[d]+=wa*gd;
    }
  }
  // Use the same frozen trial state as mapped SST volume transport. The
  // point is in a first-layer cell on y150, but may be in the P1 core on y50.
  double omegaPointTrial[4]={l[0],l[1],l[2],l[3]};
  const bool mappedOmegaPoint=(::nodals_mapped::deviceOmegaBlend>0);
  if(mappedOmegaPoint && ::nodals_mapped::mask(pm.cell)!=0){
    Real W[4];for(int a=0;a<4;++a)W[a]=omega[pm.g[a]];
    double omValue,omGrad[3];
    ::nodals_mapped::omega_point_state(l,gp,::nodals_mapped::mask(pm.cell),W,omegaFloor,::nodals_mapped::deviceOmegaBlend,omegaPointTrial,omValue,omGrad);
    if(!(isfinite(omValue)&&omValue>0.)){atomicAdd(bad,1ULL);return;}
    wv=(Real)omValue;for(int d=0;d<3;++d)gw[d]=(Real)omGrad[d];
  }
  double x=0.0,y=0.0;
  for(int a=0;a<4;++a){
    const auto X=pts[tc[pm.cell].v[a]];
    x+=l[a]*X.x;y+=l[a]*X.y;
  }
  tau_reconstruct_global(omega,pm.g,l,gp,(Real)omegaFloor,wv,gw);
  const LocalSST ss=local_sst((Real)x,(Real)y,(Real)radius,(Real)nu,
      gu,kv,wv,gk,gw,(Real)kFloor,(Real)omegaFloor,stage20_distance(tc,pm.cell,l));
