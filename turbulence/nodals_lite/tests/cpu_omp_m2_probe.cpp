#include <omp.h>
extern "C" int nodals_m2_set_threads(int n){
 omp_set_dynamic(0); omp_set_num_threads(n); int team=0;
 #pragma omp parallel
 {
   #pragma omp single
   team=omp_get_num_threads(); }
 return team;
}
