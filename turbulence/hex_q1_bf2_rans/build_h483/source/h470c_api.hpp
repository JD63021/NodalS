#pragma once
// Fixed geometry and pressure graph; full nodal velocity and projected nut.
struct H470CRequest {
 int ne,np,nf,nb,nnz,order;
 double nu; V inlet;
 const Hex* hex; const V* points; const Face* inletFaces;
 const int *offsets,*row,*col; const BF2Face* bubbles;
 const V* vel; const double* nut;
 double *M,*K,*R,*F; int mixed=0; H481Inlet profile{};
};
