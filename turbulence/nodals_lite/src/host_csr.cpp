// M6G3: sorted CSR restriction, no intermediate sliced sparse matrix.
#include <cstdint>
#include <omp.h>
extern "C" {
void host_csr_count(int nr,const int* rows,const int* rp,const int* ci,const int* map,int* counts,int threads){
#pragma omp parallel for schedule(static) num_threads(threads)
 for(int i=0;i<nr;i++){int r=rows?rows[i]:i,c=0;for(int k=rp[r];k<rp[r+1];k++)c+=(!map||map[ci[k]]>=0);counts[i]=c;}
}
void host_csr_fill(int nr,const int* rows,const int* rp,const int* ci,const double* val,const int* map,const int* outp,int* outc,double* outv,const double* bc,double* action,int threads){
#pragma omp parallel for schedule(static) num_threads(threads)
 for(int i=0;i<nr;i++){int r=rows?rows[i]:i,q=outp[i];double s=0;for(int k=rp[r];k<rp[r+1];k++){int j=ci[k],c=map?map[j]:j;double v=val[k];if(bc)s+=v*bc[j];if(c>=0){outc[q]=c;outv[q++]=v;}}if(action)action[i]=s;}
}
// B component-major rows have three identical sorted patterns. Pack directly.
int host_pack_xyz(int nr,int nf,const int* rp,const int* ci,const double* val,const int* outp,int* outc,double* xyz,int threads){
 int bad=0,z=outp[nr];
#pragma omp parallel for schedule(static) num_threads(threads) reduction(+:bad)
 for(int i=0;i<nr;i++){int d=outp[i+1]-outp[i],p=rp[i],q=outp[i];if(rp[i+1]-p!=3*d){bad++;continue;}for(int k=0;k<d;k++){int j=ci[p+k];outc[q+k]=j;for(int a=0;a<3;a++){if(ci[p+a*d+k]!=j+a*nf||j<0||j>=nf)bad++;xyz[a*z+q+k]=val[p+a*d+k];}}}return bad;
}
int host_actual_threads(int threads){int n=0;
#pragma omp parallel num_threads(threads)
 { 
#pragma omp single
 n=omp_get_num_threads();
 }return n;
}
}

// P1/P2: fixed topology, numerical values updated on every call.
#include <algorithm>
extern "C" {
void host_csr_values(int nr,const int* rows,const int* rp,const int* ci,const double* val,const int* map,const int* outp,double* outv,const double* bc,double* action,int threads){
#pragma omp parallel for schedule(static) num_threads(threads)
 for(int i=0;i<nr;i++){int r=rows?rows[i]:i,q=outp[i];double s=0;for(int k=rp[r];k<rp[r+1];k++){int j=ci[k];double v=val[k];if(bc)s+=v*bc[j];if(!map||map[j]>=0)outv[q++]=v;}if(action)action[i]=s;}
}
int host_nodal_slots(int nf,const int* rp,const int* ci,int* out,int threads){
 int bad=0;
#pragma omp parallel for schedule(static) num_threads(threads) reduction(+:bad)
 for(int i=0;i<nf;i++)for(int a=0;a<3;a++){int r=i+a*nf;for(int b=0;b<3;b++){int c=i+b*nf;auto k=std::lower_bound(ci+rp[r],ci+rp[r+1],c);if(k==ci+rp[r+1]||*k!=c){bad++;continue;}out[9*i+3*a+b]=int(k-ci);}}
 return bad;
}
}
// Verify each cached slot belongs to its current row and column before gathering.
// No full reduced A graph retained for P2-only mode.
extern "C" int host_nodal_gather(int nf,const int* rp,const int* ci,const double* val,const int* slots,double* nb,double* diag,int threads){
 int bad=0;
#pragma omp parallel for schedule(static) num_threads(threads) reduction(+:bad)
 for(int i=0;i<nf;i++)for(int a=0;a<3;a++){int r=i+a*nf;for(int b=0;b<3;b++){int q=9*i+3*a+b,k=slots[q];if(k<rp[r]||k>=rp[r+1]||ci[k]!=i+b*nf){bad++;continue;}nb[q]=val[k];if(a==b)diag[r]=val[k];}}
 return bad;
}
