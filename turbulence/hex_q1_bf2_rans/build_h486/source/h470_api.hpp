#pragma once
// Included after h23 types and BF2 definitions; all pointers refer to host data.
struct H470Request {
 int ne,np,nv,nq,split,mode,hasNut,hasDirect,skew,nfaces; // mode 0: base, 1: base+SUPG, 2: SUPG only
 double nu,bulkScale,bulkGamma,wallScale,wallGamma;
 const Cell* cells; const V* points; const int* offsets; const hx::BF2Face* faces;
 const double *u,*nut,*direct;
 View A,D,C,G; int mixed=0; double tauScale=1.,pspgTauScale=1.;
};
