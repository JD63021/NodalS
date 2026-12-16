"""T8B: native P1/BF3 fluid + solid + thermal interface CSR assembly.
Host geometry/graph setup once. Native kernels assemble and scatter on CPU or CUDA.
"""
import ctypes as ct, subprocess, time
from pathlib import Path
import numpy as np
from scipy.sparse import coo_matrix,csr_matrix,diags
from scipy.sparse.csgraph import reverse_cuthill_mckee
from scipy.sparse.linalg import spsolve
from thermal_linear_t8 import arr,ptr,coloring
from run_cht_t6 import shell
from run_temperature import NQ,facegeom,sections
from run_temperature_t3 import wall_geometry,symmetric_degree6,jayatilleke,assemble
from run_solid_t5 import assemble_conduction,write_vtu
from run_cht_t7 import interface_operator,lift
ROOT=Path(__file__).resolve().parent
P=ct.c_void_p

def geometry(X,E):
    J=(X[E[:,1:]]-X[E[:,:1]]).transpose(0,2,1)
    V=abs(np.linalg.det(J))/6
    if np.any(V<=0):raise ValueError('degenerate thermal tet')
    g=np.einsum('ia,eab->eib',np.vstack([-np.ones(3),np.eye(3)]),np.linalg.inv(J))
    return arr(g),arr(V)
def pairs(rows,cols):
    return np.broadcast_to(rows[:,:,None],(len(rows),rows.shape[1],cols.shape[1])).ravel(),np.broadcast_to(cols[:,None,:],(len(cols),rows.shape[1],cols.shape[1])).ravel()
def norm(x):return float(np.linalg.norm(x))
def relative(x,y):return norm(x-y)/max(norm(y),1e-300)

class Thermal:
    def __init__(self,c,fc,m,Xf,Ef):
        t=time.perf_counter();self.c=c;self.fc=fc;self.m=m;self.Xf=arr(Xf);self.Ef=arr(Ef,np.int32);self.nf=len(Xf);self.ne=len(Ef)
        self.I,self.O,self.W=[arr(m[k],np.int32) for k in ('inlet_faces','outlet_faces','wall_faces')];self.axis=arr(m['axis']/np.linalg.norm(m['axis']));self.D=float(m['diameter']);self.nu=float(fc['nu']);self.rhocp=float(fc.get('density',1))*float(c['cp']);self.Pr=float(c['Pr']);self.Prt=float(c['Prt']);self.kf=self.rhocp*self.nu/self.Pr;self.ks=float(c['solid_material']['conductivity_W_mK']);self.qv=float(c['heat_generation_W_m3']);self.Tin=float(c['inlet_temperature']);self.bf=bool(c.get('bf3_advection',True) and fc.get('bf3',True))
        if fc.get('wall_sampling','centroid')!='centroid' or not np.allclose(self.axis,[0,0,1]):raise ValueError('T8B currently supports centroid z-axis pipe')
        if min(self.nu,self.rhocp,self.Pr,self.Prt,self.ks,self.qv)<=0:raise ValueError('positive properties required')
        if not np.array_equal(Xf,m['X']) or not np.array_equal(np.sort(Ef,axis=1),np.sort(m['E'],axis=1)):raise ValueError('flow mesh mismatch')
        X0,E0,region,*_=shell(m,float(c['solid_thickness_m']),int(c['solid_radial_cells']));interface=np.unique(self.W);mapping=np.arange(len(X0));mapping[interface]=len(X0)+np.arange(len(interface));self.X=arr(np.vstack((X0,Xf[interface])));self.Es=arr(mapping[E0[self.ne:]],np.int32);self.Ws=arr(mapping[self.W],np.int32);self.n=len(self.X);self.E=np.vstack((self.Ef,self.Es));self.region=region;self.solid=np.unique(self.Es)
        if np.intersect1d(self.solid,np.unique(self.Ef)).size:raise ValueError('solid/fluid DOF overlap')
        self.owner,self.opp,self.wa,self.wn,self.y=wall_geometry(Xf,Ef,self.W);self.owner=arr(self.owner,np.int32);self.opp=arr(self.opp,np.int32);self.wa=arr(self.wa);self.wn=arr(self.wn);self.oa=arr(facegeom(Xf,self.O)[0]);self.gf,self.Vf=geometry(Xf,Ef);self.gs,self.Vs=geometry(self.X,self.Es);self.N4=arr(NQ);self.N24,self.w24=map(arr,symmetric_degree6());self.face_trial=np.c_[Ef[self.owner],self.Ws];self.face_test=np.c_[self.W,self.Ws]
        ps=[pairs(Ef,Ef),pairs(self.O,self.O),pairs(self.Es,self.Es),pairs(self.face_test,self.face_trial)];r=np.concatenate([p[0] for p in ps]);col=np.concatenate([p[1] for p in ps]);graph=coo_matrix((np.ones(len(r)),(r,col)),shape=(self.n,self.n)).tocsr();graph.sort_indices();self.graph=graph
        # Search sorted linearized CSR keys, exactly one slot per local contribution.
        keys=np.repeat(np.arange(self.n,dtype=np.int64),np.diff(graph.indptr))*self.n+graph.indices
        slots=[arr(np.searchsorted(keys,np.asarray(rr,dtype=np.int64)*self.n+cc),np.int32) for rr,cc in ps]
        for sl,(rr,cc) in zip(slots,ps):
            if not np.array_equal(keys[sl],np.asarray(rr,dtype=np.int64)*self.n+cc):raise RuntimeError('CSR slot mismatch')
        self.efslot,self.oslot,self.esslot,self.wslot=slots
        self.fixed=np.unique(self.I);self.free=np.setdiff1d(np.arange(self.n),self.fixed);G=graph[self.free][:,self.free].tocsr();self.perm=reverse_cuthill_mckee(G,symmetric_mode=False) if c.get('rcm',True) else np.arange(len(self.free));G=G[self.perm][:,self.perm].tocsr();G.sort_indices();self.off,self.ids=coloring(G) if c.get('preconditioner','mcgs')=='mcgs' else (arr([0],np.int32),arr([],np.int32));self.theta=np.zeros(self.n);self.last=None
        self.backend=c.get('thermal_backend','gpu');subprocess.run(['bash',str(ROOT/'thermal_native/build_assembly_t8b.sh'),self.backend],check=True);self.lib=ct.CDLL(str(ROOT/'build'/f'libthermal_assembly_t8b_{self.backend}.so'));self.lib.thermal_is_cuda.restype=ct.c_int
        if self.lib.thermal_is_cuda()!=int(self.backend=='gpu'):raise RuntimeError('backend mismatch')
        self.fn=self.lib.thermal_assemble;self.fn.argtypes=[ct.c_int]*7+[P]*19+[ct.c_double,ct.c_double,ct.c_int,ct.c_double,ct.c_double]+[P]*4+[ct.c_int];self.fn.restype=ct.c_int
        self.bic=self.lib.thermal_bic;self.bic.argtypes=[ct.c_int,ct.c_int,P,P,P,P,P,P,ct.c_int,P,P,ct.c_int,ct.c_int,ct.c_double,ct.c_int,ct.POINTER(ct.c_int),ct.POINTER(ct.c_double),P,P,ct.c_int];self.bic.restype=ct.c_int
        self.As,self.b,self.solid_stats=self.native(1);self.heat=float(self.b.sum());self.setup_s=time.perf_counter()-t
    def native(self,mode,u=None,a=None,h=None):
        E,g,V,sl=(self.Es,self.gs,self.Vs,self.esslot) if mode==1 else (self.Ef,self.gf,self.Vf,self.efslot)
        av=np.zeros(self.graph.nnz);b=np.zeros(self.n);stats=np.zeros(4);msg=ct.create_string_buffer(1024)
        args=[E,g,V,u,a,self.O,self.oa,self.axis,self.W,self.owner,self.opp,self.wn,self.N4,self.N24,self.w24,sl,self.oslot,self.wslot,h]
        rc=self.fn(mode,self.graph.nnz,self.n,self.nf,len(E),len(self.O),len(self.W),*[None if z is None else ptr(z) for z in args],self.rhocp,float(self.c['supg']),int(self.bf),self.ks,self.qv,ptr(av),ptr(b),ptr(stats),ct.cast(msg,P),len(msg))
        if rc:raise RuntimeError(msg.value.decode())
        if not np.isfinite(av).all() or not np.isfinite(b).all():raise RuntimeError('nonfinite thermal assembly')
        return av,b,stats
    def matrix(self,values):return csr_matrix((values,self.graph.indices,self.graph.indptr),shape=self.graph.shape)
    def assemble(self,u,nut,ut):
        t=time.perf_counter();u=arr(u);nut=arr(nut.ravel());ut=arr(ut.ravel());yp=self.y*ut/self.nu
        if np.any(ut<=0) or not np.isfinite(ut).all() or np.any(nut<0):raise ValueError('invalid thermal wall/turbulence data')
        Tp,_=jayatilleke(yp,self.Pr,self.Prt,float(self.c['kappa']),float(self.c['E_log']));h=arr(self.rhocp*ut/Tp);ha=arr(h*self.wa)
        af,_,fs=self.native(0,u,arr(self.nu/self.Pr+nut/self.Prt));ki,_,ks=self.native(2,h=ha);A=self.matrix(af+self.As+ki);self.last=(A,af,ki,u,nut,ut,h,yp)
        return A,dict(thermal_assembly_s=time.perf_counter()-t,thermal_fluid_native_s=float(fs[1]),thermal_interface_native_s=float(ks[1]),thermal_div_rms=float(np.sqrt(fs[2]/self.Vf.sum())),thermal_bf3_normal_defect=float(fs[3]))
    def parity(self):
        A,af,ki,u,nut,ut,h,yp=self.last;ar,_,geo,_=assemble(self.Xf,self.Ef,u,nut,self.I,self.O,self.W,self.axis,self.nu,self.Pr,self.Prt,0.,self.rhocp,float(self.c['supg']),self.bf);ar=lift(ar*self.rhocp,self.n);sr,br,*_=assemble_conduction(self.X,self.Es,np.zeros(len(self.Es),int),[self.ks],[self.qv]);kr,*_=interface_operator(self.Ef,self.W,self.Ws,self.owner,self.wa,h,self.n)
        def err(a,b):return norm((a-b).data)/max(norm(b.data),1e-300)
        d=dict(fluid=err(self.matrix(af),ar),solid=err(self.matrix(self.As),sr),interface=err(self.matrix(ki),kr),combined=err(A,ar+sr+kr),rhs=relative(self.b,br));d['pass']=max(d.values())<1e-10
        if not d['pass']:raise RuntimeError('T8B matrix parity FAILED '+str(d))
        return d
    def step(self,u,nut,ut,step,parity=False):
        A,d=self.assemble(u,nut,ut);audit=self.parity() if parity else None;M=A[self.free][:,self.free].tocsr();M=M[self.perm][:,self.perm].tocsr();M.sort_indices();r=arr((self.b-A@self.theta)[self.free][self.perm]);diag=arr(M.diagonal());r0=norm(r)
        if np.any(diag<=0):raise RuntimeError('nonpositive temperature diagonal')
        scale=diag if self.c.get('row_scale',True) else np.ones_like(diag);B=(diags(1/scale)@M).tocsr();B.sort_indices();f=arr(r/scale);dd=arr(B.diagonal());x=np.zeros_like(f);it=ct.c_int();rel=ct.c_double();stats=np.zeros(4);msg=ct.create_string_buffer(1024);rr=arr(B.indptr,np.int32);cc=arr(B.indices,np.int32);vv=arr(B.data);tol=float(self.c.get('linear_rtol',.1));cap=int(self.c.get('linear_maxiter',300));t=time.perf_counter()
        if norm(f)>1e-30:
            rc=self.bic(B.shape[0],B.nnz,ptr(rr),ptr(cc),ptr(vv),ptr(dd),ptr(f),ptr(x),len(self.off)-1,ptr(self.off),ptr(self.ids),int(self.c.get('gs_sweeps',1)),int(self.c.get('preconditioner','mcgs')=='mcgs'),tol,cap,ct.byref(it),ct.byref(rel),ptr(stats),ct.cast(msg,P),len(msg))
            if rc:raise RuntimeError(msg.value.decode())
        self.theta[self.free[self.perm]]+=float(self.c.get('thermal_relaxation',1.))*x
        if not np.isfinite(self.theta).all():raise RuntimeError('nonfinite thermal solution')
        residual=A@self.theta-self.b;rf=residual[self.free];rnorm=norm(rf);d.update(thermal_it=int(it.value),thermal_inner_scaled_rel=float(rel.value),thermal_inner_unscaled_rel=rnorm/max(r0,1e-300),thermal_global_rel=rnorm/max(norm(self.b[self.free]),1e-300),thermal_change=norm(x)/max(norm(self.theta),1e-300),thermal_native_s=float(stats[1]),thermal_solve_s=time.perf_counter()-t,thermal_breakdown=int(stats[3]),thermal_inner_miss=bool(rel.value>tol or stats[3]),thermal_peak_bytes=int(stats[2]));d.update(self.metrics(residual));d['thermal_step']=int(step)
        if audit is not None:d['thermal_parity']=audit
        return d
    def metrics(self,residual):
        A,af,ki,u,nut,ut,h,yp=self.last;theta=self.theta;Ts=theta[self.Ws].mean(1);Tc=theta[self.Ef[self.owner]].mean(1);q=h*(Ts-Tc);transfer=float(np.dot(self.wa,q));s,Q,Tb,_,_=sections(self.m,self.Xf,u,theta[:self.nf],self.axis,self.D,1.,self.kf);xf=self.Xf[self.W].mean(1)@self.axis;xs=(s[1:]+s[:-1])/2;idx=np.clip(np.searchsorted(s,xf,side='right')-1,0,len(xs)-1);area=np.bincount(idx,weights=self.wa,minlength=len(xs));avg=lambda v:np.bincount(idx,weights=self.wa*v,minlength=len(xs))/area;delta=avg(Ts-np.interp(xf,s,Tb));nu=np.divide(avg(q)*self.D,self.kf*delta,out=np.full_like(delta,np.nan),where=abs(delta)>1e-14);sel=(xs>=s[0]+.6*(s[-1]-s[0]))&(xs<=s[0]+.8*(s[-1]-s[0]));adv=float(self.rhocp*(Q[-1]*Tb[-1]-Q[0]*Tb[0]));inlet=float(residual[self.fixed].sum());den=max(abs(self.heat),1e-300)
        return dict(thermal_Nu=float(np.average(nu[sel],weights=area[sel])),thermal_Tmax_K=float(self.Tin+theta[self.solid].max()),thermal_Tb_out_K=float(self.Tin+Tb[-1]),thermal_heat_W=self.heat,thermal_interface_W=transfer,thermal_global_energy_pct=100*(adv-self.heat-inlet)/den,thermal_solid_energy_pct=100*(transfer-self.heat)/den,thermal_fluid_energy_pct=100*(adv-transfer-inlet)/den)
    def finish(self,out,d,verify=True):
        import json
        A=self.last[0];out=Path(out);d=dict(d);d['thermal_matrix_parity_final']=self.parity();d['thermal_setup_s']=self.setup_s;d['thermal_solid_native_s']=float(self.solid_stats[1]);d['thermal_dofs']=self.n;d['thermal_nnz']=self.graph.nnz;d['thermal_colors']=len(self.off)-1
        if verify:
            ref=spsolve(A[self.free][:,self.free].tocsc(),self.b[self.free]);d['thermal_final_LU_max_error_K']=float(np.max(abs(self.theta[self.free]-ref)));d['thermal_final_LU_rel_error']=relative(self.theta[self.free],ref)
        d['thermal_pass']=bool(d['thermal_global_rel']<float(self.c.get('outer_thermal_rtol',1e-4)) and max(abs(d[k]) for k in ('thermal_global_energy_pct','thermal_solid_energy_pct','thermal_fluid_energy_pct'))<float(self.c.get('energy_accept_pct',.1)) and (not verify or d['thermal_final_LU_max_error_K']<float(self.c.get('temperature_accept_K',.05))))
        (out/'thermal_result.json').write_text(json.dumps(d,indent=2));np.savez_compressed(out/'thermal_checkpoint.npz',X=self.X,E=self.E,T=self.Tin+self.theta,material_id=self.region,wall_q=self.last[6]*(self.theta[self.Ws].mean(1)-self.theta[self.Ef[self.owner]].mean(1)),wall_h=self.last[6]);
        if self.c.get('save_vtu',True):write_vtu(out/'thermal.vtu',self.X,self.E,self.Tin+self.theta,self.region,np.array([self.kf,self.ks]),np.array([0.,self.qv]))
        print('T8B THERMAL FINAL',json.dumps(d,indent=2),flush=True);return d
