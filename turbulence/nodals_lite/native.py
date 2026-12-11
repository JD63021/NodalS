import ctypes as ct
import os
import time
import numpy as np
from scipy.sparse import csr_matrix,coo_matrix,diags,bmat,block_diag,vstack
from host_parallel import HostOps
from pressure_cache import PressureCache
from nodal_blocks import native_inverse,audit_inverse
from g4b_ops import ReductionPlans,HostReduction
from host_memory import sample,values_like,graph_only,slots,colors_bounded,wall_keys
from cached_amg import CachedAMG,pattern,structure,align
from run_pipe import ROOT,Desc,Level,Params,Result,ptr,arr,desc,colors,P,AMG
class ElementParams(ct.Structure): _fields_=[('nu',ct.c_double),('gd',ct.c_double),('supg',ct.c_double),('pspg',ct.c_double),('bf',ct.c_int),('formulation',ct.c_int)]
class DeviceFlow(ct.Structure):
 _fields_=[(k,P) for k in ("a","d","g","c","diag","iv","f","h")]+[(k,ct.c_int) for k in ("device","nv","np","az","dz","gz","cz")]
class Native:
 def __init__(self,X,E,mask,p,backend,dist,optimized=False,amg_refresh="cached",persistent=False,compact=False,fast_interior=False,compact_walls=False,dist_offsets=None,host_lean=False,host_threads=0,g4b_backend="host",audit_g4b=False,g4c2=False,g4c2_audit=False,nut_projection="baseline",scalar_execution="mixed"):
  if nut_projection not in ("baseline","dedicated"):raise ValueError("unknown nut_projection")
  self.nut_projection=nut_projection;self.nut_den=None
  if scalar_execution not in ('mixed','split'):raise ValueError('invalid scalar_execution')
  self.scalar_execution=scalar_execution;self.scalar_groups=None;self.scalar_nbulk=0
  if scalar_execution=='split':
   if not p.bf or optimized not in (True,'stabilization_high'):raise ValueError('scalar split requires BF3 and 4/27 quadrature')
   bulk=np.flatnonzero(mask==0);wall=np.flatnonzero(mask!=0);self.scalar_nbulk=len(bulk);self.scalar_groups=arr(np.concatenate((bulk,wall)),np.int32)
  self.host_lean=bool(host_lean);self.host_ops=HostOps(host_threads) if host_threads else None;self.host_samples={};self.host_cycle_samples={};self.pressure_cache=None
  self.g4c2=bool(g4c2);self.g4c2_audit=bool(g4c2_audit or backend=="cpu");self.g4c2_pending=False;self.g4c2_norms=None;self.g4c_static_B=None;self.g4b_backend=g4b_backend;self.audit_g4b=bool(audit_g4b);self.g4b_fused=None;self.g4b_bc=g4b_backend in ("bc","native","flow");self.g4b_static=g4b_backend in ("static","native","flow")
  if g4b_backend not in ("host","bc","static","native","flow"):raise ValueError("unknown g4b_backend")
  if g4b_backend!="host" and (not compact or not optimized or persistent or not self.host_ops):raise ValueError("G4B requires optimized compact nonpersistent flow and host symbolic setup")
  self.persistent=bool(persistent);self.compact=bool(compact);self.fast_interior=int(fast_interior);self.advanced=bool(persistent or compact or fast_interior or compact_walls);self.last_nodal_blocks=None;self.wall_keys=wall_keys(mask) if self.host_lean else np.flatnonzero((mask[:,None] & (1<<np.arange(4)))!=0);self.retained_flow=0;self.cycle_peak=0;self.pmis_active=False;self.pmis_retained=0;self.pmis_levels=[];self.pmis_complexity=[0.,0.];self.direct_graph=None;self.optimized=optimized;self.quad_mode=2 if optimized=="full" else (3 if optimized=="stabilization_high" else int(bool(optimized)));self.amg_refresh=amg_refresh;self.static_flow=None;self.static_scalar=None;self.schur_graphs=None;self.dist=arr(dist);self.dist_offsets=None if dist_offsets is None else arr(dist_offsets,np.int32);self.stats={};self.peak=0;self.phase_peak={};self.color_cache=None
  if os.environ.get("NODALS_BF3_MOMENTS","stabilized") not in ("lowrank","analytic","stabilized","fp32","full32","full32_direct","full32_wall_split"):raise ValueError("unknown BF3 moments variant")
  self.n=len(X);self.ne=len(E);self.x=arr(X);self.cells=arr(np.c_[E,mask],np.int32);self.p=p;libdir=ROOT/'build';libdir=__import__('pathlib').Path(os.environ['NODALS_CPU_OMP_LIBDIR']) if backend=='cpu' and os.environ.get('NODALS_CPU_OMP_LIBDIR') else libdir;self.lib=ct.CDLL(str(libdir/('librans_'+os.environ.get('NODALS_BF3_MOMENTS','stabilized')+('_cpu' if backend=='cpu' else '')+'.so')));self.sol=ct.CDLL(str(libdir/('libsimple_cpu.so' if backend=='cpu' else 'libsimple.so')));assert self.sol.simple_is_cuda()==(backend=='gpu') and self.lib.rans_is_cuda()==(backend=='gpu')
  if not hasattr(self.lib,"rans_formulation_abi") or self.lib.rans_formulation_abi()!=1:raise RuntimeError("Rebuild native RANS libraries for formulation controls")
  self.lib.rans_flow.argtypes=[ct.c_int,ct.c_int,P,P,P,P,P,ElementParams,ct.POINTER(Desc),ct.POINTER(P),P,P,P,ct.c_int]
  self.lib.rans_scalar.argtypes=[ct.c_int,ct.c_int,P,P,P,P,P,P,ElementParams,Desc,ct.c_int,P,P,P,P,P,ct.c_int]
  self.lib.rans_flow_variant.argtypes=self.lib.rans_flow.argtypes[:-2]+[ct.c_int]+self.lib.rans_flow.argtypes[-2:]
  self.lib.rans_scalar_variant.argtypes=self.lib.rans_scalar.argtypes[:-2]+[ct.c_int]+self.lib.rans_scalar.argtypes[-2:]
  self.lib.rans_scalar_packed.argtypes=self.lib.rans_scalar_variant.argtypes[:-2]+[P,ct.c_int]+self.lib.rans_scalar_variant.argtypes[-2:]
  self.lib.rans_flow_advanced.argtypes=self.lib.rans_flow_variant.argtypes[:-2]+[ct.c_int]*4+[P,P]+self.lib.rans_flow_variant.argtypes[-2:];self.lib.rans_live_bytes.restype=ct.c_double;self.lib.rans_flow_reset();
  self.lib.rans_scalar_g4d1.argtypes=[ct.c_int,ct.c_int]+[P]*6+[ElementParams,Desc,ct.c_int,ct.c_int,P,ct.c_int,P,Desc]+[P]*4+[ct.c_double,ct.c_int,ct.POINTER(ct.c_int),ct.POINTER(ct.c_double)]+[P]*6+[ct.c_int]
  self.lib.rans_scalar_g4d1.restype=ct.c_int
  self.lib.rans_nut_project.argtypes=[ct.c_int,ct.c_int]+[P]*6+[ElementParams,ct.c_int,P,ct.c_int,P,P,P,ct.c_int];self.lib.rans_nut_project.restype=ct.c_int
  if self.scalar_execution=='split':
   self.lib.rans_scalar_split.argtypes=self.lib.rans_scalar_packed.argtypes[:-2]+[P,ct.c_int]+self.lib.rans_scalar_packed.argtypes[-2:];self.lib.rans_scalar_split.restype=ct.c_int
   self.lib.rans_scalar_split_profile.argtypes=[P];self.lib.rans_scalar_split_profile.restype=None
  self.lib.rans_scalar_profile.argtypes=[P];self.lib.rans_scalar_profile.restype=None
  self.lib.rans_bic.argtypes=[Desc,P,P,P,ct.c_double,ct.c_int,ct.POINTER(ct.c_int),ct.POINTER(ct.c_double),P,ct.c_int]
  self.sol.simple_solve.argtypes=[ct.POINTER(Desc),ct.POINTER(Level),ct.c_int,P,ct.c_int,P,P,P,P,P,P,P,Params,ct.POINTER(Result),ct.POINTER(ct.c_int),P,ct.c_int]
  self.sol.simple_g4c_solve.argtypes=self.sol.simple_solve.argtypes[:-2]+[P,P,P,ct.c_int,P,P,ct.c_int];self.sol.simple_g4c_solve.restype=ct.c_int;self.sol.simple_g4c_profile.argtypes=[P]
  self.sol.simple_pmis_available.restype=ct.c_int;self.sol.simple_pmis_config.argtypes=[ct.c_int,ct.c_double,ct.c_int,ct.c_int,ct.c_double,ct.c_int,ct.c_int,ct.c_int];self.sol.simple_pmis_profile.argtypes=[P,P,ct.c_int];self.sol.simple_pmis_profile.restype=ct.c_int;self.sol.simple_pmis_complexity.argtypes=[P];self.sol.simple_pmis_reset();self.sol.simple_block_schur.argtypes=[Desc,P,P,ct.c_int,Desc,P,P,P,ct.c_int];self.sol.simple_schur_peak.restype=ct.c_double;self.lib.rans_peak_bytes.restype=ct.c_double;self.sol.simple_profile.argtypes=[P]
  self.lib.rans_flow_g4b.argtypes=self.lib.rans_flow_advanced.argtypes[:-2]+[ct.POINTER(Desc),P,P,ct.c_int,P,P,P,ct.POINTER(HostReduction),P]+self.lib.rans_flow_advanced.argtypes[-2:];self.lib.rans_flow_g4b.restype=ct.c_int
  self.lib.rans_flow_g4c2.argtypes=self.lib.rans_flow_g4b.argtypes[:-2]+[P,P,ct.c_int,P,ct.c_int];self.lib.rans_flow_g4c2.restype=ct.c_int
  self.lib.rans_g4c2_view.argtypes=[ct.POINTER(DeviceFlow)];self.lib.rans_g4c2_view.restype=ct.c_int;self.lib.rans_g4c2_release.argtypes=[];self.lib.rans_g4c2_release.restype=None
  self.sol.simple_g4c2_solve.argtypes=self.sol.simple_g4c_solve.argtypes[:-2]+[ct.POINTER(DeviceFlow),P,ct.c_int];self.sol.simple_g4c2_solve.restype=ct.c_int
  if self.g4c2 and (g4b_backend not in ('flow','native') or not host_lean):raise ValueError('G4C2 requires fused flow and lean host graphs')
  self.g4b_plans=ReductionPlans(self.sol,self.host_ops) if self.g4b_bc else None
  n=self.n;v=coo_matrix((np.ones(len(E)*16,dtype=bool if self.host_lean else np.float64),(np.repeat(E,4,axis=1).ravel(),np.tile(E,(1,4)).ravel())),shape=(n,n)).tocsr();v.data[:]=0
  self.scalar_pattern=v;horizontal=bmat([[v]*3],format='csr');self.pattern=[block_diag([v]*3,format='csr') if self.compact else bmat([[v]*3]*3,format='csr'),horizontal,horizontal if self.host_lean else bmat([[v]*3],format='csr'),bmat([[v]]*3,format='csr'),v];self.amg=None;self.msg=ct.create_string_buffer(1024)
  if self.host_lean:
   self.pattern[2]=self.pattern[1] # identical graph; independent numerical buffers
  self.host_sample("pattern_ready")
 def host_sample(self,key):
  v=sample()
  for store in (self.host_samples,self.host_cycle_samples):
   old=store.get(key,{})
   store[key]={k:max(x,old.get(k,0)) for k,x in v.items()}
 def memory(self,key,peak=0,rans=False):
  self.retained_flow=int(self.lib.rans_live_bytes());total=peak+self.pmis_retained+(0 if rans else self.retained_flow);self.peak=max(self.peak,total);self.cycle_peak=max(self.cycle_peak,total);self.phase_peak[key]=max(self.phase_peak.get(key,0),total)
 def record(self,key,t,peak=0,rans=False):
  self.stats[key]=self.stats.get(key,0)+time.perf_counter()-t;self.memory(key,peak,rans);self.host_sample(key)
 def check(self,status):
  if status:raise RuntimeError(self.msg.value.decode())
 def _flow(self,u,nut,k,variant,static_row=-1,reduce=None,pressure=None):
  t=time.perf_counter();keep=[];graphs=list(self.pattern)
  if self.host_lean and static_row>=0:graphs[0]=graphs[1]
  m=[values_like(v) if self.host_lean else (csr_matrix((np.zeros_like(v.data),v.indices,v.indptr),shape=v.shape,copy=False) if self.advanced else v.copy()) for v in graphs]
  if static_row>=0 and not self.host_lean:
   v=self.pattern[1];m[0]=values_like(v) if self.host_lean else csr_matrix((np.zeros_like(v.data),v.indices,v.indptr),shape=v.shape,copy=False)
  d=(Desc*5)(*[desc(v,keep) for v in m]);rhs=np.zeros(3*self.n);states=np.zeros((len(self.wall_keys),8) if self.advanced else (self.ne,4,8));u=arr(u);nut=arr(nut);k=arr(k);vals=(P*5)(*[ptr(v.data) for v in m]);key="static_flow_setup" if variant==2 else "flow_assembly"
  if self.advanced:
   cm=2 if static_row>=0 else int(self.compact);nb=np.zeros((self.n,3,3));times=np.zeros(11)
   args=(self.n,self.ne,ptr(self.cells),ptr(self.x),ptr(u),ptr(nut),ptr(k),self.p,d,vals,ptr(rhs),ptr(states),variant,int(self.persistent and variant!=2),cm,static_row,int(self.fast_interior),ptr(nb),ptr(times))
   if self.g4b_static and variant!=2:
    a,b,bt,cross,snb=self.static_flow;fixed=(Desc*4)(*[desc(v,keep) for v in (a,b,bt,cross)]);gs=np.zeros(7)
    if self.g4b_backend in ('native','flow') and reduce is not None:
     uf,bc=reduce;r,fm,bv,rd,reduced,ts=self.g4b_plans.fused_plan(m,uf,bc);bs=np.zeros(7)
     if self.g4c2 and pressure is not None:
      norms=np.zeros(2);pv=arr(pressure);self.check(self.lib.rans_flow_g4c2(*args,fixed,ptr(snb),ptr(gs),len(r),ptr(r),ptr(fm),ptr(bv),rd,ptr(bs),ptr(pv),ptr(norms),int(self.g4c2_audit),self.msg,1024));self.g4c2_pending=True;self.g4c2_norms=norms;self.stats["g4c2_bulk_matrix_d2h_bytes"]=self.stats.get("g4c2_bulk_matrix_d2h_bytes",0)+(8*(sum(m[j].nnz for j in (0,2,3,4))+rhs.size+nb.size+sum(v.nnz+(0 if act is None else act.size) for v,act in reduced)) if self.g4c2_audit and self.lib.rans_is_cuda() else 0);self.stats["g4c2_wall_state_d2h_bytes"]=self.stats.get("g4c2_wall_state_d2h_bytes",0)+(states.nbytes if self.lib.rans_is_cuda() else 0)
      for name,vv in zip(('alloc_residual','upload','kernel','download','h2d_bytes','d2h_bytes'),bs[:6]):self.stats['g4c2_'+name]=self.stats.get('g4c2_'+name,0)+float(vv)
      self.memory('g4c2_handoff',bs[6],True)
     else:self.check(self.lib.rans_flow_g4b(*args,fixed,ptr(snb),ptr(gs),len(r),ptr(r),ptr(fm),ptr(bv),rd,ptr(bs),self.msg,1024));self.g4b_stats('fused_bc',bs,True)
     self.g4b_fused=reduced;self.stats['g4b_bc_symbolic']=self.stats.get('g4b_bc_symbolic',0)+ts
     if self.audit_g4b or (self.g4c2_pending and self.g4c2_audit):self.stats['g4b_bc_audit']=self.stats.get('g4b_bc_audit',0)+self.g4b_plans.audit_fused(m,uf,bc,reduced)
    else:self.check(self.lib.rans_flow_g4b(*args,fixed,ptr(snb),ptr(gs),0,None,None,None,None,None,self.msg,1024))
    self.g4b_stats('static',gs,True)
   else:self.check(self.lib.rans_flow_advanced(*args,self.msg,1024))
   if cm==1:self.last_nodal_blocks=nb
   if variant!=2:
    for nm,v in zip(('flow_native_alloc','flow_native_upload_zero','flow_native_kernel','flow_native_download','g5_bulk_kernel','g5_wall_kernel','g5_bulk_cells','g5_wall_cells','bf3_volume_only','wall_state_fp64','wall_traction_fp64'),times):self.stats[nm]=self.stats.get(nm,0)+float(v)
  else:self.check(self.lib.rans_flow_variant(self.n,self.ne,ptr(self.cells),ptr(self.x),ptr(u),ptr(nut),ptr(k),self.p,d,vals,ptr(rhs),ptr(states),variant,self.msg,1024))
  self.record(key,t,self.lib.rans_peak_bytes(),True);return m,rhs,states
 def flow(self,u,nut,k,reduce=None,pressure=None):
  if not self.optimized:return self._flow(u,nut,k,0)
  if self.static_flow is None:
   if self.compact:
    # Three component-row setup passes, never nine blocks on the device.
    # Molecular cross matrix is a fixed HOST-only cache, not a dynamic GPU allocation.
    if self.host_lean:
     # Stream each static component row; retain only its diagonal and cross values.
     # No three full rows + diagonal/cross CSR copies + vstack at once.
     n=self.n;v=self.scalar_pattern;z=v.nnz;blocks=np.empty((n,3,3));A=values_like(self.pattern[0]);cv=np.empty(6*z);ci=np.empty(6*z,np.int32);rp=np.concatenate([2*v.indptr[:-1]+2*a*z for a in range(3)]+[np.array([6*z])]).astype(np.int32)
     assert 6*z<=np.iinfo(np.int32).max
     for a in range(3):
      m,r,w=self._flow(u,nut,k,2,a)
      if a==0:B=m[1];Bt=B.T.tocsr()
      row=m[0];del m,r,w
      # Each row contains three sorted copies of the scalar connectivity.
      for lo in range(0,n,8192):
       hi=min(lo+8192,n);s0,s1=v.indptr[lo],v.indptr[hi];deg=np.diff(v.indptr[lo:hi+1]);base=np.arange(s0,s1,dtype=np.int64);start=np.repeat(v.indptr[lo:hi],deg);off=base-start;diagpos=np.searchsorted(v.indices[s0:s1]+np.repeat(np.arange(lo,hi,dtype=np.int64),deg)*n,np.arange(lo,hi,dtype=np.int64)*(n+1))
       # diagpos is in the chunk's lexicographically sorted scalar graph.
       assert np.array_equal(v.indices[s0+diagpos],np.arange(lo,hi))
       count=0
       for b in range(3):
        vals=row.data[3*start+b*np.repeat(deg,deg)+off];blocks[lo:hi,a,b]=vals[diagpos]
        if b==a:A.data[a*z+s0:a*z+s1]=vals
        else:
         dst=2*a*z+2*start+count*np.repeat(deg,deg)+off;cv[dst]=vals;ci[dst]=v.indices[s0:s1]+b*n;count+=1
      del row;self.host_sample('static_component_row_released')
     cross=csr_matrix((cv,ci,rp),shape=(3*n,3*n),copy=False);self.static_flow=(A,B,Bt,cross,blocks)
    else:
     rows=[]
     for a in range(3):
      m,_,_=self._flow(u,nut,k,2,a);rows.append(m[0]);
      if a==0:B=m[1];Bt=B.T.tocsr()
     n=self.n;ii=np.arange(n);blocks=np.empty((n,3,3));diagonal=[];cross_rows=[]
     for a,row in enumerate(rows):
      bparts=[row[:,b*n:(b+1)*n].tocsr() for b in range(3)]
      for b,bp in enumerate(bparts):blocks[:,a,b]=bp.diagonal()
      diagonal.append(bparts[a]);bparts[a]=csr_matrix((n,n));cross_rows.append(bmat([bparts],format='csr'))
     A=block_diag(diagonal,format='csr');A.sort_indices();assert np.array_equal(A.indptr,self.pattern[0].indptr) and np.array_equal(A.indices,self.pattern[0].indices)
     self.static_flow=(A,B,Bt,vstack(cross_rows,format='csr'),blocks)
   else:
    m,_,_=self._flow(u,nut,k,2);self.static_flow=(m[0],m[1],m[1].T.tocsr())
  m,rhs,states=self._flow(u,nut,k,1 if self.quad_mode==1 else (4 if self.quad_mode==3 else 3),reduce=reduce,pressure=pressure);t=time.perf_counter();A,B,Bt=self.static_flow[:3]
  m[1]=B
  if not self.g4b_static:
   m[0].data+=A.data;m[2].data+=B.data;m[3].data+=Bt.data
   if self.compact:
    rhs-=self.static_flow[3]@u;self.last_nodal_blocks+=self.static_flow[4]
  self.record("static_flow_add",t);return m,rhs,states
 def g4b_stats(self,stage,stats,rans=False):
  for key,v in zip(('alloc','upload','kernel','download','h2d_bytes','d2h_bytes'),stats[:6]):
   k='g4b_'+stage+'_'+key;self.stats[k]=self.stats.get(k,0)+float(v)
  self.memory('g4b_'+stage,stats[6]-(8*self.n if self.pmis_retained and not rans else 0),rans)
 def reduce(self,key,A,rows=None,cols=None,bc=None):
  if not self.g4b_bc or (self.g4b_backend=="flow" and key.startswith("scalar_")):return self.host_ops.reduce(A,rows,cols,bc)
  M,act,stats,symbolic,audit=self.g4b_plans.reduce(key,A,rows,cols,bc,self.audit_g4b)
  self.g4b_stats('bc',stats)
  for k,v in [('g4b_bc_symbolic',symbolic),('g4b_bc_audit',audit)]:self.stats[k]=self.stats.get(k,0)+v
  return M,act
 def _scalar(self,u,k,tau,mode):
  t=time.perf_counter();u=arr(u);k=arr(k);tau=arr(tau);m=values_like(self.scalar_pattern) if self.host_lean else self.scalar_pattern.copy();keep=[];d=desc(m,keep);rhs=np.zeros(self.n);num=rhs.copy();den=rhs.copy();args=(self.n,self.ne,ptr(self.cells),ptr(self.x),ptr(u),ptr(k),ptr(tau),ptr(self.dist),self.p,d,mode,ptr(m.data),ptr(rhs),ptr(num),ptr(den),self.quad_mode);
  if self.scalar_execution=='split' and mode in (0,1):
   self.check(self.lib.rans_scalar_split(*args,None if self.dist_offsets is None else ptr(self.dist_offsets),self.dist.size,ptr(self.scalar_groups),self.scalar_nbulk,self.msg,1024))
  else:self.check(self.lib.rans_scalar_variant(*args,self.msg,1024) if self.dist_offsets is None else self.lib.rans_scalar_packed(*args,ptr(self.dist_offsets),self.dist.size,self.msg,1024))
  elapsed=time.perf_counter()-t;self.record("static_scalar_setup" if mode==3 else ("nut_projection" if mode==2 else "scalar_assembly"),t,self.lib.rans_peak_bytes(),True)
  name={0:"k",1:"tau",2:"nut",3:"static_scalar"}[mode];profile=np.zeros(3);self.lib.rans_scalar_profile(ptr(profile));self.stats[name+"_assembly_total"]=self.stats.get(name+"_assembly_total",0)+elapsed
  for stage,value in zip(("alloc_upload","kernel","download"),profile):self.stats[name+"_"+stage]=self.stats.get(name+"_"+stage,0)+float(value)
  if self.scalar_execution=='split' and mode in (0,1):
   split=np.zeros(2);self.lib.rans_scalar_split_profile(ptr(split))
   for stage,value in zip(('interior_kernel','wall_kernel'),split):self.stats[name+'_'+stage]=self.stats.get(name+'_'+stage,0)+float(value)
  return num/den if mode==2 else (m,rhs)
 def _nut_dedicated(self,u,k,tau):
  t=time.perf_counter();u=arr(u);k=arr(k);tau=arr(tau);num=np.zeros(self.n);first=self.nut_den is None;den=np.zeros(self.n) if first else None
  self.check(self.lib.rans_nut_project(self.n,self.ne,ptr(self.cells),ptr(self.x),ptr(u),ptr(k),ptr(tau),ptr(self.dist),self.p,self.quad_mode,None if self.dist_offsets is None else ptr(self.dist_offsets),self.dist.size,ptr(num),ptr(den) if first else None,self.msg,1024))
  if first:
   if not np.all(np.isfinite(den)&(den>0)):raise ValueError('invalid cached lumped mass')
   self.nut_den=den;self.nut_den.setflags(write=False)
  elapsed=time.perf_counter()-t;self.record('nut_projection',t,self.lib.rans_peak_bytes(),True)
  profile=np.zeros(3);self.lib.rans_scalar_profile(ptr(profile));self.stats['nut_assembly_total']=self.stats.get('nut_assembly_total',0)+elapsed
  for stage,value in zip(('alloc_upload','kernel','download'),profile):self.stats['nut_'+stage]=self.stats.get('nut_'+stage,0)+float(value)
  self.stats['nut_den_builds']=self.stats.get('nut_den_builds',0)+int(first);self.stats['nut_den_cache_hits']=self.stats.get('nut_den_cache_hits',0)+int(not first)
  return num/self.nut_den
 def scalar(self,u,k,tau,mode):
  if mode==2 and self.nut_projection=='dedicated':return self._nut_dedicated(u,k,tau)
  if self.optimized and mode!=2 and self.static_scalar is None:self.static_scalar=self._scalar(u,k,tau,3)[0]
  result=self._scalar(u,k,tau,mode)
  if self.optimized and mode!=2:result[0].data[:]+=self.static_scalar.data
  return result
 def scalar_g4d1(self,u,k,tau,mode,bc,free,old,tol,cap,audit=False):
  if not self.host_ops or not self.g4b_plans:raise ValueError('G4D1 requires host symbolic plans and G4B flow mode')
  if self.optimized and self.static_scalar is None:self.static_scalar=self._scalar(u,k,tau,3)[0]
  start=time.perf_counter();A=self.scalar_pattern;shape,rp,ci,ts=self.g4b_plans.plan('g4d1_scalar_'+str(mode),A,free,free)
  r=arr(free,np.int32);fm=self.host_ops.mapping(free,self.n);bc=arr(bc);y=arr(old[free]).copy();u=arr(u);k=arr(k);tau=arr(tau)
  ar=arr(A.indptr,np.int32);ac=arr(A.indices,np.int32);rp=arr(rp,np.int32);ci=arr(ci,np.int32);graph=Desc(*A.shape,A.nnz,ptr(ar),ptr(ac),None);red=Desc(*shape,len(ci),ptr(rp),ptr(ci),None)
  fixed=None if self.static_scalar is None or not self.optimized else self.static_scalar.data
  ap=[np.empty(z) for z in (A.nnz,self.n,len(ci),len(r))] if audit else [None]*4
  op=lambda a:None if a is None else ptr(a)
  profile=np.zeros(10);it=ct.c_int();rel=ct.c_double();self.stats['host_scalar_bc']=self.stats.get('host_scalar_bc',0)+time.perf_counter()-start
  t=time.perf_counter();self.check(self.lib.rans_scalar_g4d1(self.n,self.ne,ptr(self.cells),ptr(self.x),ptr(u),ptr(k),ptr(tau),ptr(self.dist),self.p,graph,mode,self.quad_mode,op(self.dist_offsets),self.dist.size,op(fixed),red,ptr(r),ptr(fm),ptr(bc),ptr(y),tol,cap,ct.byref(it),ct.byref(rel),ptr(profile),*[op(a) for a in ap],self.msg,1024))
  self.record('g4d1_total',t,profile[9],True)
  for name,v in zip(('assembly','static_upload','static_kernel','bc_setup','bc_kernel','bic','solution_download','explicit_h2d_bytes','explicit_d2h_bytes'),profile):self.stats['g4d1_'+name]=self.stats.get('g4d1_'+name,0)+float(v)
  for name,v in [('scalar_assembly',sum(profile[:5])),('scalar_solve',sum(profile[5:7])),('g4d1_symbolic',ts),('g4d1_bulk_matrix_d2h_bytes',8*(A.nnz+len(ci)) if audit and self.lib.rans_is_cuda() else 0),('g4d1_bulk_dynamic_matrix_h2d_bytes',0)]:self.stats[name]=self.stats.get(name,0)+float(v)
  if audit:
   tt=time.perf_counter();H=csr_matrix((ap[0],ac,ar),shape=A.shape,copy=False);M,act=self.host_ops.reduce(H,free,free,bc);rhs=ap[1][free]-act
   err=lambda a,b:float(np.linalg.norm(a-b)/max(np.linalg.norm(a),1e-30))
   errs=(err(M.data,ap[2]),err(rhs,ap[3]))
   if not np.array_equal(M.indptr,rp) or not np.array_equal(M.indices,ci) or max(errs)>1e-10:raise RuntimeError('G4D1 frozen operator audit failed '+str(errs))
   r0=rhs-M@old[free];r1=rhs-M@y;rr=float(np.linalg.norm(r1)/max(np.linalg.norm(r0),1e-300));re=abs(rr-rel.value)
   if not np.isfinite(rr) or re>1e-8*max(1.,rr):raise RuntimeError('G4D1 true residual audit failed '+str((rr,rel.value)))
   print('G4D1_SCALAR_AUDIT',mode,'matrix_rel',errs[0],'rhs_rel',errs[1],'true_rtol_abs',re,flush=True)
   self.stats['g4d1_audit']=self.stats.get('g4d1_audit',0)+time.perf_counter()-tt
  full=bc.copy();full[free]=y;return full,it.value,rel.value
 def bic(self,M,f,old,tol,cap):
  t=time.perf_counter();keep=[];d=desc(M,keep);diag=arr(M.diagonal());assert np.all(diag>0);f=arr(f);y=arr(old).copy();it=ct.c_int();rel=ct.c_double();self.check(self.lib.rans_bic(d,ptr(diag),ptr(f),ptr(y),tol,cap,ct.byref(it),ct.byref(rel),self.msg,1024));self.record("scalar_solve",t,self.lib.rans_peak_bytes(),True);return y,it.value,rel.value
 def simple(self,blocks,rhs,bc,uf,u,p,cfg,scales):
  t=time.perf_counter();use_pmis=cfg.get('amg_backend','legacy')=='pmis';self.pmis_active=use_pmis
  if use_pmis and not self.sol.simple_pmis_available():raise RuntimeError('PMIS requires BUILD.sh gpu and original NodalS import')
  Af,Bf,Df,Gf,C=blocks;tt=time.perf_counter();c2=self.g4c2_pending;nohost=c2 and not self.g4c2_audit
  p1=cfg.get('pressure_cache_p1',False);p2=cfg.get('pressure_cache_p2',False)
  if p1 or p2:
   if not self.host_ops or self.compact or self.g4b_bc or c2 or not self.optimized:raise ValueError('P1/P2 require optimized full coupled host reduction')
   if self.pressure_cache is None:self.pressure_cache=PressureCache(self.host_ops)
  pc=self.pressure_cache
  if p1:
   B,Bt=pc.divergence(Bf,uf);A,abc=pc.reduce('A',Af,uf,uf,bc);D,dbc=pc.reduce('D',Df,None,uf,bc);G,_=pc.reduce('G',Gf,uf,None);f=arr(rhs[uf]-abc);g=arr(-dbc)
   if cfg.get('pressure_cache_audit',False):
    for key,src,rr,cc,bv,dst,act in [('A',Af,uf,uf,bc,A,abc),('D',Df,None,uf,bc,D,dbc),('G',Gf,uf,None,None,G,None),('B',Bf,None,uf,None,B,None)]:
     ref,ra=self.host_ops.reduce(src,rr,cc,bv)
     if not (np.array_equal(ref.indptr,dst.indptr) and np.array_equal(ref.indices,dst.indices) and np.array_equal(ref.data,dst.data) and (act is None or np.array_equal(ra,act))):raise RuntimeError('P1 audit failed '+key)
   # The cached D graph is independent; no need for repeated B/D graph sharing checks.
  elif self.host_ops:
   if self.g4b_fused is not None:
    (A,abc),(D,dbc),(G,_)=self.g4b_fused;self.g4b_fused=None
    # B is the immutable CPU-side static divergence operator. No reason to upload it just for BC extraction.
    if cfg.get('g4c_schur',False):
     if self.g4c_static_B is None:
      B,_=self.host_ops.reduce(Bf,None,uf);self.g4c_static_B=(B,B.T.tocsr(),uf.copy())
     B,_,old_uf=self.g4c_static_B
     if not np.array_equal(old_uf,uf):raise RuntimeError('G4C fixed free map changed')
    else:B,_=self.host_ops.reduce(Bf,None,uf)
   else:A,abc=self.reduce("A",Af,uf,uf,bc);D,dbc=self.reduce("BD",Df,None,uf,bc);G,_=self.reduce("G",Gf,uf,None);B,_=self.reduce("BD",Bf,None,uf)
   Bt=self.g4c_static_B[1] if cfg.get("g4c_schur",False) and self.g4c_static_B is not None else B.T.tocsr();f=None if nohost else arr(rhs[uf]-abc);g=None if nohost else arr(-dbc)
   if self.host_lean:
    # B and D have the same graph by construction; retain only one index copy.
    if np.array_equal(B.indptr,D.indptr) and np.array_equal(B.indices,D.indices):D=values_like(B,D.data)
  else:
   A=Af[uf][:,uf].tocsr();D=Df[:,uf].tocsr();G=Gf[uf].tocsr();B=Bf[:,uf].tocsr();Bt=B.T.tocsr();f=arr((rhs-Af@bc)[uf]);g=arr(-Df@bc)
  self.stats['host_free_bc']=self.stats.get('host_free_bc',0)+time.perf_counter()-tt;self.host_sample('free_csr');tt=time.perf_counter();nv=len(uf);nf=nv//3;ix=np.arange(nf)
  nt=time.perf_counter()
  if p2:
   diag,nb=pc.blocks(A,nf)
   if cfg.get('pressure_cache_audit',False):
    assert np.array_equal(diag,A.diagonal())
    for a in range(3):
     for b in range(3):assert np.array_equal(nb[:,a,b],np.asarray(A[ix+a*nf,ix+b*nf]).ravel())
  else:
   diag=None if nohost else arr(A.diagonal());nb=np.empty((nf,3,3))
   if self.compact:nb=None if nohost else self.last_nodal_blocks[uf[:nf]].copy()
   else:
    for a in range(3):
     for b in range(3):nb[:,a,b]=np.asarray(A[ix+a*nf,ix+b*nf]).ravel()
  assert nohost or np.all(diag>0),'nonpositive diagonal'
  self.stats['nodal_extract']=self.stats.get('nodal_extract',0)+time.perf_counter()-nt
  lin=lambda fn,a:self.host_ops.linalg(fn,a) if self.host_ops else fn(a)
  schur=cfg.get('schur_approximation','diagonal_A');direct=cfg.get('direct_schur',use_pmis);block_backend=cfg.get('nodal_block_backend','host');packed_inv=None
  g4c=cfg.get('g4c_schur',False);g4c_audit=cfg.get('audit_g4c',False) or cfg.get('audit_nodal_blocks',False);need_reference=not g4c or not use_pmis or g4c_audit
  if g4c and (not direct or schur!='block_A' or block_backend!='native' or not self.compact or not self.host_ops):raise ValueError('G4C requires compact direct block_A and native nodal blocks with host symbolic setup')
  if block_backend not in ('host','native'):raise ValueError('unknown nodal_block_backend')
  if block_backend=='native' and schur!='block_A':raise ValueError('G4A native inverse requires block_A Schur')
  if g4c and not need_reference:pass
  elif block_backend=='native':
   packed_inv,nbstats=native_inverse(self.sol,nb);inv,qinv=packed_inv
   for key,v in zip(('g4a_alloc','g4a_upload','g4a_kernel','g4a_download','g4a_h2d_bytes','g4a_d2h_bytes'),nbstats[:6]):self.stats[key]=self.stats.get(key,0)+float(v)
   self.memory('g4a_nodal_inverse',nbstats[6]-(8*self.n if self.pmis_retained else 0))
   if cfg.get('audit_nodal_blocks',False):
    at=time.perf_counter();err=audit_inverse(nb,packed_inv);self.stats['g4a_audit']=self.stats.get('g4a_audit',0)+time.perf_counter()-at;print('G4A_NUMPY_PARITY raw/Q/residuals/symmetry',err.tolist(),flush=True)
  else:inv=lin(np.linalg.inv,nb)
  if schur=='block_A':
   if block_backend=='host':
    sym=(nb+nb.transpose(0,2,1))*.5;ev=lin(np.linalg.eigvalsh,sym)
    if np.any(ev[:,0]<=0):raise RuntimeError('nonpositive symmetric nodal block for Schur')
    qinv=lin(np.linalg.inv,sym);qinv=(qinv+qinv.transpose(0,2,1))*.5
   if not direct:qr=np.broadcast_to((ix[:,None,None]+nf*np.arange(3)[None,:,None]),qinv.shape);qc=np.broadcast_to((ix[:,None,None]+nf*np.arange(3)[None,None,:]),qinv.shape);Q=coo_matrix((qinv.ravel(),(qr.ravel(),qc.ravel())),shape=A.shape).tocsr()
  elif schur=='diagonal_A':
   if not direct:Q=diags(1/diag)
   qinv=np.zeros_like(nb);qinv[:,np.arange(3),np.arange(3)]=(1/diag).reshape(3,nf).T
  else:raise ValueError('unknown Schur approximation')
  self.stats['host_nodal_blocks']=self.stats.get('host_nodal_blocks',0)+time.perf_counter()-tt;tt=time.perf_counter()
  if direct:
   if p1:b0,xyz=pc.pack(B,nf)
   elif self.host_ops and (need_reference or self.direct_graph is None):b0,xyz=self.host_ops.pack_xyz(B,nf)
   elif self.host_ops:b0=xyz=None
   else:
    bx=[B[:,i*nf:(i+1)*nf].tocsr() for i in range(3)];b0=bx[0]
    if not all(np.array_equal(v.indptr,b0.indptr) and np.array_equal(v.indices,b0.indices) for v in bx):raise RuntimeError('B component graphs differ')
    xyz=arr(np.concatenate([v.data for v in bx]))
   if self.direct_graph is None:
    if self.host_lean:
     bg=graph_only(b0);graph=(bg@bg.T+graph_only(C)).tocsr();graph.sort_indices();self.direct_graph=graph;self.cslots=slots(C,graph);del bg
    else:
     graph=(structure(pattern(b0,b0.T))+structure(C)).tocsr();graph.sort_indices();graph.data=np.zeros(graph.nnz);self.direct_graph=graph
     cr=np.repeat(np.arange(C.shape[0],dtype=np.int64),np.diff(C.indptr));keys=np.repeat(np.arange(graph.shape[0],dtype=np.int64),np.diff(graph.indptr))*graph.shape[1]+graph.indices;source=cr*graph.shape[1]+C.indices;self.cslots=np.searchsorted(keys,source);assert np.all(self.cslots<len(keys)) and np.array_equal(keys[self.cslots],source)
    self.direct_rows=arr(np.repeat(np.arange(graph.shape[0],dtype=np.int32),np.diff(graph.indptr)),np.int32);self.host_sample('schur_graph_ready')
   graph=self.direct_graph
   if need_reference:
    c=values_like(graph) if self.host_lean else graph.copy();c.data[self.cslots]=C.data;S=values_like(graph) if self.host_lean else graph.copy();keep=[];qh=arr(qinv);self.check(self.sol.simple_block_schur(desc(b0,keep),ptr(xyz),ptr(qh),nf,desc(c,keep),ptr(self.direct_rows),ptr(S.data),self.msg,1024));pk=self.sol.simple_schur_peak();self.memory('schur_direct',pk-(8*self.n if self.pmis_retained else 0));del c,qh,keep
   else:S=graph
   if self.host_ops:del b0,xyz
  elif cfg.get('native_schur',False):
   # Fixed graph, no per-contribution map. Values still travel via host ABI.
   if self.schur_graphs is None:
    self.schur_graphs=(pattern(B,Q),pattern(pattern(B,Q),Bt))
   def prod(a,b,g):
    keep=[];c=g.copy();c.data.fill(0);self.lib.galerkin_product.argtypes=[Desc,Desc,Desc,P,P,ct.c_int];self.check(self.lib.galerkin_product(desc(a,keep),desc(b,keep),desc(c,keep),ptr(c.data),self.msg,1024));peak=self.lib.rans_peak_bytes();self.memory('schur_native_product',peak,True);return c
   S=(C+prod(prod(B,Q,self.schur_graphs[0]),Bt,self.schur_graphs[1])).tocsr()
  else:S=(C+B@Q@Bt).tocsr()
  if not cfg.get('direct_schur',use_pmis):S=((S+S.T)*.5).tocsr()
  self.stats['host_schur_stage']=self.stats.get('host_schur_stage',0)+time.perf_counter()-tt;tt=time.perf_counter()
  if pc is not None:
   self.stats.update(pressure_p1_builds=pc.builds,pressure_p1_hits=pc.hits,pressure_p2_builds=pc.nodal_builds,pressure_p2_hits=pc.nodal_hits)
   self.pressure_cache_bytes=pc.retained_bytes()
  inv=(packed_inv.ravel() if packed_inv is not None else arr(np.r_[inv.ravel(),qinv.ravel()])) if need_reference else None;
  if self.color_cache is None:self.color_cache=colors_bounded(A,nf) if self.host_lean else colors(A,nf)
  self.stats['host_color_pack']=self.stats.get('host_color_pack',0)+time.perf_counter()-tt
  off,ids=self.color_cache;self.record("schur_and_bc_setup",t);t=time.perf_counter()
  if use_pmis:
   smoother={'jacobi':0,'mcgs':1,'l1jacobi':2}[cfg.get('amg_smoother','jacobi')];self.sol.simple_pmis_config(smoother,cfg.get('cf_theta',.25),cfg.get('cf_pmax',8),cfg.get('amg_terminal',128),cfg.get('amg_jacobi_omega',.7),cfg.get('amg_sweeps',1),cfg.get('amg_rebuild_every',0),int(cfg.get('amg_refresh_fine',True)))
  elif self.amg is None:
   self.amg=CachedAMG(S,self.lib,self.msg) if self.amg_refresh=='cached' else AMG(S)
   if isinstance(self.amg,CachedAMG):self.stats['amg_symbolic']=self.amg.symbolic_seconds
  elif self.amg_refresh!='lagged':
   self.amg.update(S)
   if isinstance(self.amg,CachedAMG):
    for key,val in [('amg_symbolic',self.amg.symbolic_seconds),('amg_numeric_native',self.amg.numeric_seconds)]:self.stats[key]=self.stats.get(key,0)+val
    self.memory('amg_native_product',self.amg.native_peak,True)
  self.record("amg_host_setup",t);t=time.perf_counter();keep=[];mats=(Desc*7)(*[desc(m,keep) for m in (A,B,D,G,C,Bt)],Desc(*S.shape,S.nnz,ptr(S.indptr),ptr(S.indices),None) if g4c else desc(S,keep));levels=[];empty=csr_matrix((0,0))
  for i,a in enumerate([] if use_pmis else self.amg.A):
   last=i==len(self.amg.A)-1;pmat=empty if last else self.amg.P[i];rmat=empty if last else pmat.T;d=arr(self.amg.D[i],np.float32);coarse=arr(np.linalg.inv(a.toarray()),np.float32) if last else None;keep.extend([d,coarse]);levels.append(Level(desc(a,keep,np.float32),desc(pmat,keep,np.float32),desc(rmat,keep,np.float32),ptr(d),ptr(coarse) if last else None))
  ld=(Level*len(levels))(*levels);uv=arr(u[uf]).copy();pv=arr(p).copy();steps=cfg['simple_maxiter'];par=Params(cfg['momentum_mode']=='segregated',cfg['momentum_sweeps'],cfg['pressure_maxiter'],steps,cfg['momentum_damping'],cfg['pressure_relaxation'],cfg['pressure_rtol'],*scales,cfg['simple_rtol']);res=(Result*steps)();done=ct.c_int();self.record("packing",t);t=time.perf_counter();
  if c2 and not g4c:raise ValueError("G4C2 requires G4C1 Schur")
  if g4c:
   cs=arr(self.cslots,np.int32);assert S.indptr.dtype==np.int32 and S.indices.dtype==np.int32
   if c2:
    dv=DeviceFlow();self.check(self.lib.rans_g4c2_view(ct.byref(dv)));self.stats['g4c2_borrowed_bytes']=self.stats.get('g4c2_borrowed_bytes',0)+int(self.lib.rans_live_bytes());self.stats['g4c2_static_B_Bt_value_h2d_bytes']=self.stats.get('g4c2_static_B_Bt_value_h2d_bytes',0)+(8*(B.nnz+Bt.nnz) if self.lib.rans_is_cuda() else 0);self.stats['g4c2_bulk_matrix_h2d_bytes']=self.stats.get('g4c2_bulk_matrix_h2d_bytes',0);opt=lambda a:None if a is None else ptr(a)
    try:self.check(self.sol.simple_g4c2_solve(mats,ld,len(levels),ptr(off),len(off)-1,ptr(ids),opt(diag),opt(nb),opt(f),opt(g),ptr(uv),ptr(pv),par,res,ct.byref(done),ptr(S.data) if g4c_audit else None,ptr(inv) if g4c_audit else None,ptr(cs),len(cs),ptr(self.direct_rows),ct.byref(dv),self.msg,1024))
    except BaseException:self.lib.rans_g4c2_release();self.g4c2_pending=False;raise
   else:self.check(self.sol.simple_g4c_solve(mats,ld,len(levels),ptr(off),len(off)-1,ptr(ids),ptr(diag),ptr(nb),ptr(f),ptr(g),ptr(uv),ptr(pv),par,res,ct.byref(done),ptr(S.data) if g4c_audit else None,ptr(inv) if g4c_audit else None,ptr(cs),len(cs),ptr(self.direct_rows),self.msg,1024))
   gp=np.zeros(8);self.sol.simple_g4c_profile(ptr(gp))
   for key,v in zip(('g4c_nodal_upload','g4c_nodal_kernel','g4c_schur_maps','g4c_schur_kernel','g4c_hierarchy_s_d2h_bytes','g4c_prepare_h2d_bytes','g4c_prepare_d2h_bytes'),gp[:7]):self.stats[key]=self.stats.get(key,0)+float(v)
   self.memory('g4c_prepare',gp[7]-(8*self.n if self.pmis_retained else 0))
  else:self.check(self.sol.simple_solve(mats,ld,len(levels),ptr(off),len(off)-1,ptr(ids),ptr(diag),ptr(inv),ptr(f),ptr(g),ptr(uv),ptr(pv),par,res,ct.byref(done),self.msg,1024))
  prof=np.zeros(3);self.sol.simple_profile(ptr(prof));pp=np.zeros(3);ll=np.zeros(32,np.int32);nl=self.sol.simple_pmis_profile(ptr(pp),ptr(ll),len(ll));self.pmis_retained=int(pp[2]);self.pmis_levels=ll[:nl].tolist();cx=np.zeros(2);self.sol.simple_pmis_complexity(ptr(cx));self.pmis_complexity=cx.tolist();self.stats['amg_host_setup']=self.stats.get('amg_host_setup',0)+pp[0]+pp[1];self.stats['pmis_initial_build']=self.stats.get('pmis_initial_build',0)+pp[0];self.stats['pmis_fine_refresh']=self.stats.get('pmis_fine_refresh',0)+pp[1];self.record("simple_native_total",t,prof[2]-(8*self.n if self.pmis_retained else 0));self.stats["simple_device_setup"]=self.stats.get("simple_device_setup",0)+prof[0];self.stats["simple_iterations"]=self.stats.get("simple_iterations",0)+prof[1];self.lib.rans_g4c2_release() if c2 else None;self.g4c2_pending=False;self.retained_flow=int(self.lib.rans_live_bytes());return uv,pv,[dict(rm=h.rm,rc=h.rc,predictor=h.mrel,pressure=h.pr,pcg=h.pcg,miss=h.miss) for h in res[:done.value]]
