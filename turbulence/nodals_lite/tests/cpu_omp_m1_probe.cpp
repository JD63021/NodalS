#include <omp.h>
extern "C" int nodals_cpu_omp_team(){
 int n=0;
 #pragma omp parallel
 {
  #pragma omp single
  n=omp_get_num_threads();
 }
 return n;
}
