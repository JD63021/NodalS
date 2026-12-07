#pragma once
struct H471ARequest {
 int ne,np,nf,nb,nv,mode,direct; Params p; double blend;
 const Cell*cells;const V*points,*vel;const WallFace4*faces;const int*offsets;const BF2Face*bubbles;const double*dist,*k; double*w,*bc,*nut,*nutqp;WallState4*state;const double*u;View A;double*rhs; int mixed=0;
};
