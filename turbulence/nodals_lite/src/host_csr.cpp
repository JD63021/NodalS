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
