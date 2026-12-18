#pragma once
// Identical POD layout in assembly and SIMPLE libraries; no allocation crosses ABI.
struct P5CSR {int n,m,nnz;const int *r,*c;double *v;};
struct P5Flow {P5CSR a,d,g,c;double *u,*f,*p;int device;};
