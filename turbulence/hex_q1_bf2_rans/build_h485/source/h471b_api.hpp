#pragma once
struct H471BRequest {
 int ne,np,nb,operation; Params p;
 const Cell*cells;const V*points,*vel;const int*offsets;const BF2Face*bubbles;
 const double*dist,*k,*w,*bc;const int*fixed;
 View A;double*rhs,*diag,*x;
 double goal,damp;int maxit,its;double residual,retainedMiB;int static_builds; int mixed=0;
};
