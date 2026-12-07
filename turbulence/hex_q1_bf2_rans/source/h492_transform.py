#!/usr/bin/env python3
"""Surgical host-only H491 startup changes. Fail on unexpected source, not on physics settings."""
from pathlib import Path
import sys
root=Path(sys.argv[1] if len(sys.argv)>1 else 'build_h492/source')
def replace(s,a,b):
    if s.count(a)!=1: raise RuntimeError(f'Expected one occurrence, got {s.count(a)}: {a[:110]}')
    return s.replace(a,b)
p=root/'h23.cpp';s=p.read_text()
s=replace(s,'struct Persistent{','''// H492: this condition is fixed for the lifetime of a native PCD process.
inline bool h492_skip_legacy(){
#ifdef __CUDACC__
 return false;
#else
 return std::getenv("H476_SKIP_LEGACY_SCHUR")&&std::getenv("PCD_FAST")&&std::getenv("PCD_PIPE");
#endif
}
struct Persistent{''')
s=replace(s,'S(symbolic(setup.B,setup.G,&setup.C),true,true)','S(h492_skip_legacy()?Pattern{}:symbolic(setup.B,setup.G,&setup.C),true,true)')
s=replace(s,'color(A.pat),baseF','color(h492_skip_legacy()?Pattern{}:A.pat),baseF')
s=replace(s,'bn1=std::max(norm(g,sum),1e-30);assemble();','bn1=std::max(norm(g,sum),1e-30);if(!h492_skip_legacy()){assemble();')
s=replace(s,'initSec=elapsed(t);refresh();setup.A=Pattern{};','''initSec=elapsed(t);refresh();}else{std::cout<<"H492_LEGACY_SKIPPED symbolic_S=1 schur_AMG=1 initial_momentum=1 host_coloring=1 S_nnz="<<S.v.n<<std::endl;}setup.A=Pattern{};''')
s=replace(s,'if(!(mg&&std::getenv("H476_SKIP_LEGACY_SCHUR")&&std::getenv("PCD_FAST")&&std::getenv("PCD_PIPE")))','if(!h492_skip_legacy())')
s=replace(s,'void refresh(){auto t=Clock::now();err.zero();mg->refresh','void refresh(){if(!mg)throw std::logic_error("H492 legacy refresh requested in native-only mode");auto t=Clock::now();err.zero();mg->refresh')
s=replace(s,'std::pair<int,double> solve(){auto t=Clock::now();int it=0;double rel=residual();','std::pair<int,double> solve(){if(!mg)throw std::logic_error("H492 legacy solve requested in native-only mode");auto t=Clock::now();int it=0;double rel=residual();')
s=replace(s,'void audit(const Vec&wind,const std::string&out){auto ref=','void audit(const Vec&wind,const std::string&out){if(!mg)throw std::logic_error("H492 legacy audit requested in native-only mode");auto ref=')
p.write_text(s)
p=root/'pcd_export.cpp';s=p.read_text()
s=replace(s,'std::cout<<std::setprecision(12);Solver s(read_mesh(argv[1]));','''std::cout<<std::setprecision(12);auto h492_start=Clock::now(),h492_t=h492_start;auto h492_stage=[&](const char*name){auto now=Clock::now();std::cout<<"H492_SETUP stage="<<name<<" seconds="<<std::chrono::duration<double>(now-h492_t).count()<<" cumulative="<<std::chrono::duration<double>(now-h492_start).count()<<" host_buf_MiB="<<allocated/1048576.<<std::endl;h492_t=now;};Solver s(read_mesh(argv[1]));''')
s=replace(s,'Persistent P(s,o,start,order,true);Scalar S','h492_stage("mesh_bf2_inlet");Persistent P(s,o,start,order,true);h492_stage("static_FE_and_persistent");Scalar S')
s=replace(s,'Params p;p.nu=s.nu;if(std::getenv("GENERAL_GEOMETRY"))','Params p;p.nu=s.nu;h492_stage("scalar_wall_buffers");if(std::getenv("GENERAL_GEOMETRY"))')
s=replace(s,'p.reciprocal=rec;p.mode=3;p.order=3;S.assembleDevice(p,true);base.copy(S.A.v);','h492_stage("wall_distance");p.reciprocal=rec;p.mode=3;p.order=3;S.assembleDevice(p,true);base.copy(S.A.v);h492_stage("scalar_constant_base");')
s=replace(s,'Linear43 L(P,floorRatio,sc,o.alpha,utol,ptol,patol,umax,pmax);L.predictorRelax=std::stoi(argv[27])!=0;Krylov44 scalarKrylov(n);','''bool predictorRelax=std::stoi(argv[27])!=0;std::unique_ptr<Linear43> L;if(!h492_skip_legacy()){L=std::make_unique<Linear43>(P,floorRatio,sc,o.alpha,utol,ptol,patol,umax,pmax);L->predictorRelax=predictorRelax;}else std::cout<<"H492_LEGACY_WORKSPACE_SKIPPED SIMPLE=1 host_momentum_FGMRES=1 unused_scalar_FGMRES=1"<<std::endl;h492_stage("legacy_workspace");''')
s=replace(s,'<<L.predictorRelax<<','<<predictorRelax<<')
assert s.count('if(!std::getenv("PCD_FAST"))L.refresh();')==2
s=s.replace('if(!std::getenv("PCD_FAST"))L.refresh();','if(!std::getenv("PCD_FAST"))L->refresh();')
s=replace(s,'<<L.nU<<" pIts="<<L.nP<<','<<(L?L->nU:0)<<" pIts="<<(L?L->nP:0)<<')
s=replace(s,'unpack();if(!fullRestart)updateWall();project();{H471Timer tt{"momentum_assembly_total"};P.assemble();}if(!std::getenv("PCD_FAST"))L->refresh();','''h492_stage("backend_hooks_and_restart");unpack();if(!fullRestart)updateWall();project();h492_stage("initial_wall_and_nut");{H471Timer tt{"momentum_assembly_total"};P.assemble();}if(!std::getenv("PCD_FAST"))L->refresh();h492_stage("first_physical_momentum");''')
s=replace(s,'int it=offset;maxouter+=offset;','h492_stage("ready_for_outer_zero");int it=offset;maxouter+=offset;')
p.write_text(s)
