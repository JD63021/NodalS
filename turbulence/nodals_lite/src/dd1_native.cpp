#ifdef SMP_PMIS
#include "pmis_adapter.hpp"
#endif
#include "simple_native.hpp"
// One process per device. All CSR and AMG buffers are local to that process.
namespace dd1 {
using namespace smp;
struct Local {
 Mat<double> rows; Buf<double> x,y;
#ifdef SMP_PMIS
 PMISSession mg; Buf<double> r,z;
#endif
 Local(Desc a,Desc s):rows(a),x(a.m),y(a.n)
#ifdef SMP_PMIS
 ,r(s.n),z(s.n)
#endif
 {
#ifdef SMP_PMIS
 mg.build(s,2,.25,8,128,.7,1);
#endif
 }
};
}
extern "C" void* dd1_create(smp::Desc a,smp::Desc s,char*msg,int cap){try{return new dd1::Local(a,s);}catch(const std::exception&e){snprintf(msg,cap,"%s",e.what());return nullptr;}}
extern "C" int dd1_mv(void* v,const double* x,double* y,char*msg,int cap){try{auto& a=*static_cast<dd1::Local*>(v);a.x.set(x);
#ifdef __CUDACC__
 smp::mv<double><<<(a.rows.n+127)/128,128>>>(a.rows.n,a.rows.view(),a.x.p,a.y.p,1.,0.);ck(cudaGetLastError());
#else
 smp::mv<double>(a.rows.n,a.rows.view(),a.x.p,a.y.p,1.,0.);
#endif
 a.y.get(y);return 0;}catch(const std::exception&e){snprintf(msg,cap,"%s",e.what());return 1;}}
extern "C" int dd1_pc(void*v,const double*r,double*z,char*msg,int cap){try{
#ifdef SMP_PMIS
 auto&a=*static_cast<dd1::Local*>(v);a.r.set(r);a.mg.apply(a.r.p,a.z.p,1.);a.z.get(z);return 0;
#else
 throw std::runtime_error("DD1 GPU PMIS not compiled");
#endif
 }catch(const std::exception&e){snprintf(msg,cap,"%s",e.what());return 1;}}
extern "C" double dd1_bytes(void*v){auto&a=*static_cast<dd1::Local*>(v);double b=sizeof(int)*(a.rows.r.n+a.rows.c.n)+sizeof(double)*(a.rows.v.n+a.x.n+a.y.n);
#ifdef SMP_PMIS
 b+=a.mg.bytes+2.*a.mg.rhs->n*sizeof(float)+sizeof(double)*(a.r.n+a.z.n);
#endif
 return b;}
extern "C" void dd1_destroy(void*v){delete static_cast<dd1::Local*>(v);}
