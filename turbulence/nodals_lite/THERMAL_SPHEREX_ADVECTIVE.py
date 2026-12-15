#!/usr/bin/env python3
"""Frozen-flow three-region CHT; native T8B assembly and scalar GPU solver."""
import argparse, ctypes as ct, json, os, time, subprocess
from pathlib import Path
from types import SimpleNamespace as NS
import numpy as np
from scipy.sparse import coo_matrix, csr_matrix, diags
from scipy.sparse.csgraph import reverse_cuthill_mckee
from thermal_assembly_t8b import Thermal, geometry, pairs, norm
from thermal_linear_t8 import arr, ptr, coloring, P
from run_temperature import NQ
from run_temperature_t3 import wall_geometry, symmetric_degree6, jayatilleke
from EXPORT_SPHEREX_CHT_VTU import find_run, write_vtu
ROOT=Path(__file__).resolve().parent
NAMES=('hot','cold','solid')
N=np.vstack(([1/3]*3,[.6,.2,.2],[.2,.6,.2],[.2,.2,.6]));w=np.array([-27,25,25,25])/48

def save_json(path,obj):
    tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(obj,indent=2,allow_nan=False));tmp.replace(path)
def save_npz(path,**d):
    tmp=path.with_suffix('.tmp.npz');np.savez(tmp,**d);tmp.replace(path)
def say(*a):print(*a,flush=True)
def port(X,E,F,u):
    _,_,area,normal,_=wall_geometry(X,E,F)
    un=np.einsum('fja,fa->fj',u[F],normal)@N.T
    M=area[:,None,None]*np.einsum('q,fq,qi,qj->fij',w,un,N,N)
    Q=float(M.sum());return M,Q,normal,area

def frozen(run,name,m,explicit,min_it):
    if name=='solid':
        n=len(m['X']);return dict(X=m['X'],E=m['E'],it=np.array(-1),U=np.zeros((n,3)),**{k:np.zeros(n) for k in ('p_kinematic','nut','k','tau')})
    paths=sorted(run.glob(name+'_flow_*/checkpoint.npz'))
    path=Path(explicit).expanduser().resolve() if explicit else (paths[-1] if paths else None)
    if path is None:raise RuntimeError(name+': no checkpoint saved yet')
    fc=json.loads((run/(name+'.case')).read_text())
    if fc.get('wall_sampling') not in ('centroid','adaptive') or fc.get('turbulence_model')!='ktau_sst' or not fc.get('bf3'):raise ValueError('requires centroid or adaptive BF3 k-tau')
    with path.open('rb') as stream,np.load(stream,allow_pickle=False) as d:
        x,e=d['X'],d['E'];it=int(d['it']);st=d['adaptive_wall_states'];r=dict(X=x,E=e,it=np.array(it),U=d['u'],p_kinematic=d['p'].ravel(),nut=d['nut'].ravel(),k=d['k'].ravel(),tau=d['tau'].ravel(),ut=st[:,4].copy())
    if it<min_it:raise ValueError(f'{name}: checkpoint {it} < requested minimum {min_it}')
    if not np.array_equal(x,m['X']) or not np.array_equal(np.sort(e,axis=1),np.sort(m['E'],axis=1)):raise ValueError('checkpoint geometry mismatch '+name)
    if st.shape!=(len(m['wall_faces']),8) or np.any(r['ut']<=0) or np.any(r['nut']<0) or not all(np.isfinite(v).all() for v in r.values()):raise ValueError('invalid flow snapshot '+name)
    if r['U'].shape!=x.shape or any(r[k].shape!=(len(x),) for k in ('p_kinematic','nut','k','tau')):raise ValueError('field dimensions '+name)
    say('FROZEN',name,it,path);return r

def solve(c,meshes,flows,out):
    t0=time.perf_counter();mh,mc,ms=meshes;offsets=[0,len(mh['X']),len(mh['X'])+len(mc['X'])];X=np.vstack([m['X'] for m in meshes]);n=len(X);ks=float(c['solid_conductivity_W_mK']);Es=arr(ms['E']+offsets[2],np.int32);gs,Vs=geometry(X,Es);N4=arr(NQ);N24,w24=map(arr,symmetric_degree6());Tref=float(c['cold']['inlet_temperature_K']);theta=np.zeros(n);fixed=[];regions=[];ps=[]
    for name,m,fl,off in zip(NAMES,meshes,flows,offsets):
        if name=='solid':break
        p=c[name];E=arr(fl['E'],np.int32);x=arr(m['X']);I,O,W=[arr(m[k],np.int32) for k in ('inlet_faces','outlet_faces','wall_faces')];u=arr(fl['U']);nut=arr(fl['nut']);ut=arr(fl['ut']);rho,cp,nu,Pr,Prt=[float(p[k]) for k in ('density','cp','nu','Pr','Prt')];rhocp=rho*cp
        gf,Vf=geometry(x,E);owner,opp,wa,wn,y=wall_geometry(x,E,W);ix=ms[name+'_wall_ids'];Ws=arr(ms[name+'_solid_faces']+offsets[2],np.int32);Wc=W[ix]+off;Ec=E[owner[ix]]+off
        if not np.array_equal(X[Ws],X[Wc]):raise ValueError('interface node order mismatch '+name)
        yp=y*ut/nu;Tp,_=jayatilleke(yp,Pr,Prt,c['kappa'],c['E_log']);h=rhocp*ut[ix]/Tp[ix];ha=arr(h*wa[ix]);a=arr(nu/Pr+nut/Prt)
        Bi,Qi,ni,ia=port(x,E,I,u);Bo,Qo,no,oa=port(x,E,O,u)
        if Qi>=0 or Qo<=0:raise ValueError('incorrect net port flux '+name)
        # The native kernel takes a constant outlet direction. Pass zero and
        # scatter the exact per-face outward-normal port matrices on the host.
        f=np.unique(I)+off;theta[f]=p['inlet_temperature_K']-Tref;fixed.extend(f)
        ps.extend([pairs(E+off,E+off),pairs(O+off,O+off),pairs(I+off,I+off),pairs(np.c_[Wc,Ws],np.c_[Ec,Ws])])
        regions.append(NS(name=name,off=off,nf=len(x),X=x,Ef=E,gf=gf,Vf=Vf,I=I,O=O,W=W,axis=np.zeros(3),owner=arr(owner,np.int32),opp=arr(opp,np.int32),wa=wa,wn=arr(wn),yp=yp,ix=ix,Ws=Ws,Wc=Wc,Ec=Ec,h=h,ha=ha,a=a,rhocp=rhocp,u=u,ut=ut,oa=arr(oa),N4=N4,N24=N24,w24=w24,bf=True,ks=ks,qv=0.,c=c,Bi=Bi,Bo=Bo,Qi=Qi,Qo=Qo))
        say('REGION',name,'tets',len(E),'Qin',-Qi,'Qout',Qo,'yplus',float(np.average(yp,weights=wa)))
    ps.append(pairs(Es,Es));say('BUILD CSR graph',n,'DOFs')
    r=np.concatenate([x[0] for x in ps]);col=np.concatenate([x[1] for x in ps]);G=coo_matrix((np.ones(len(r),dtype=np.int8),(r,col)),shape=(n,n)).tocsr();G.sort_indices();del r,col
    key=np.repeat(np.arange(n,dtype=np.int64),np.diff(G.indptr))*n+G.indices;slots=[]
    for rr,cc in ps:
        sl=np.empty(len(rr),np.int32)
        for lo in range(0,len(rr),1000000):
            z=slice(lo,lo+1000000);k=rr[z].astype(np.int64)*n+cc[z];si=np.searchsorted(key,k)
            if not np.array_equal(key[si],k):raise ValueError('CSR slot mismatch')
            sl[z]=si
        slots.append(sl)
    del ps,key,rr,cc
    say('CSR nnz',G.nnz,'setup seconds',time.perf_counter()-t0)
    backend=c['thermal_backend'];subprocess.run(['bash',str(ROOT/'thermal_native/build_assembly_advective.sh'),backend],check=True);lib=ct.CDLL(str(ROOT/'build'/f'libthermal_assembly_advective_{backend}.so'));lib.thermal_is_cuda.restype=ct.c_int;assert lib.thermal_is_cuda()==int(backend=='gpu')
    fn=lib.thermal_assemble;fn.argtypes=[ct.c_int]*7+[P]*19+[ct.c_double,ct.c_double,ct.c_int,ct.c_double,ct.c_double]+[P]*4+[ct.c_int];fn.restype=ct.c_int
    bic=lib.thermal_bic;bic.argtypes=[ct.c_int,ct.c_int,P,P,P,P,P,P,ct.c_int,P,P,ct.c_int,ct.c_int,ct.c_double,ct.c_int,ct.POINTER(ct.c_int),ct.POINTER(ct.c_double),P,P,ct.c_int];bic.restype=ct.c_int
    solid=NS(Es=Es,gs=gs,Vs=Vs,esslot=slots[-1],n=n,nf=0,graph=G,fn=fn,rhocp=1.,c=c,bf=False,ks=ks,qv=0.,O=np.empty((0,3),np.int32),oa=np.empty(0),axis=np.zeros(3),W=np.empty((0,3),np.int32),owner=np.empty(0,np.int32),opp=np.empty(0,np.int32),wn=np.empty((0,3)),N4=N4,N24=N24,w24=w24,oslot=np.empty(0,np.int32),wslot=np.empty(0,np.int32))
    av,b,ss=Thermal.native(solid,1);say('SOLID assembled',float(ss[1]));del solid,gs,Vs
    expected=np.zeros(n);timings={'solid_native_s':float(ss[1])}
    for j,f in enumerate(regions):
        f.n=n;f.graph=G;f.fn=fn;f.efslot,f.oslot,isl,f.wslot=slots[4*j:4*j+4];v,_,st=Thermal.native(f,0,f.u,f.a);av+=v;del v
        subset=NS(**vars(f));subset.W=f.W[f.ix];v,_,kst=Thermal.native(subset,2,h=f.ha);av+=v;del v,subset
        for F,B in ((f.I,f.Bi),(f.O,f.Bo)):np.add.at(expected,(F+f.off).ravel(),f.rhocp*B.sum(axis=1).ravel())
        timings[f.name+'_native_s']=float(st[1]);timings[f.name+'_interface_native_s']=float(kst[1]);f.div_rms=float(np.sqrt(st[2]/f.Vf.sum()));f.bf_defect=float(st[3]);say('FLUID and interface assembled',f.name,timings[f.name+'_native_s'],timings[f.name+'_interface_native_s'])
        del f.gf,f.Vf,f.efslot,f.oslot,f.wslot
    del slots
    A=csr_matrix((av,G.indices,G.indptr),shape=G.shape);del av
    defect=norm(np.asarray(A.sum(axis=0)).ravel()-expected)/max(norm(expected),1e-300);say('GLOBAL conservative column-sum audit',defect)
    if not np.isfinite(defect):raise RuntimeError('nonfinite column sum diagnostic')
    row_defect=norm(np.asarray(A.sum(axis=1)).ravel())/max(norm(A.diagonal()),1e-300)
    say('ADVECTIVE constant-field row-sum defect',row_defect)
    if not np.isfinite(row_defect) or row_defect>1e-8:
        raise RuntimeError('advective constant-field consistency failed')
    fixed=np.array(sorted(set(fixed)));free=np.setdiff1d(np.arange(n),fixed);M=A[free][:,free].tocsr();M.sort_indices();say('RCM and coloring');perm=reverse_cuthill_mckee(M,symmetric_mode=False);idx=free[perm];M=M[perm][:,perm].tocsr();M.sort_indices();diag=M.diagonal()
    if not np.all(np.isfinite(diag)&(diag>0)):raise ValueError('nonpositive thermal diagonal')
    B=(diags(1/diag)@M).tocsr();B.sort_indices();del M
    off,ids=coloring(B) if c['preconditioner']=='mcgs' else (arr([0],np.int32),arr([],np.int32));rp,ci,vl,dd=arr(B.indptr,np.int32),arr(B.indices,np.int32),arr(B.data),arr(B.diagonal());r0=norm((b-A@theta)[free]);hist=[];peak=0;say('SOLVE',len(free),'free',B.nnz,'nnz',len(off)-1,'colors')
    column_delta=np.asarray(A.sum(axis=0)).ravel()-expected
    def metrics():
        res=A@theta-b;rows={};loads=[];gains=[];reactions=[]
        for f in regions:
            th=theta[f.off:f.off+f.nf];Hi=float(np.einsum('fij,fj->',f.Bi,th[f.I]));Ho=float(np.einsum('fij,fj->',f.Bo,th[f.O]));adv=f.rhocp*(Hi+Ho);q=f.h*(theta[f.Ws].mean(1)-theta[f.Ec].mean(1));load=float(np.dot(f.wa[f.ix],q));reaction=float(res[np.unique(f.I)+f.off].sum());loads.append(load);gains.append(adv);reactions.append(reaction)
            rows[f.name]=dict(checkpoint_it=int(flows[NAMES.index(f.name)]['it']),Tin_K=float(Tref+Hi/f.Qi),Tout_K=float(Tref+Ho/f.Qo),Qin_m3_s=-f.Qi,Qout_m3_s=f.Qo,flux_error_pct=100*(f.Qo/(-f.Qi)-1),advective_gain_W=adv,interface_inward_W=load,inlet_reaction_W=reaction,yplus_mean=float(np.average(f.yp,weights=f.wa)),yplus_min=float(f.yp.min()),yplus_max=float(f.yp.max()),wall_area_yplus_30_300_pct=float(100*f.wa[(f.yp>=30)&(f.yp<=300)].sum()/f.wa.sum()),div_rms=f.div_rms,bf3_defect=f.bf_defect)
        qh,qc=-loads[0],loads[1];den=max((abs(qh)+abs(qc))/2,1e-30);reg=[100*(a-l-r)/den for a,l,r in zip(gains,loads,reactions)]
        return dict(flow=rows,hot_to_solid_W=qh,solid_to_cold_W=qc,solid_energy_error_pct=100*(qh-qc)/den,global_energy_error_with_inlet_reactions_pct=100*(sum(gains)-sum(reactions))/den,raw_hot_cold_advective_mismatch_pct=100*sum(gains)/den,enthalpy_reference_K=Tref,regional_energy_error_pct=reg,temperature_min_K=float(theta.min()+Tref),temperature_max_K=float(theta.max()+Tref),solid_Tmin_K=float(theta[offsets[2]:].min()+Tref),solid_Tmax_K=float(theta[offsets[2]:].max()+Tref))
    for j in range(1,int(c['thermal_updates'])+1):
        f=arr((b-A@theta)[idx]/diag);dx=np.zeros_like(f);it=ct.c_int();rel=ct.c_double();stats=np.zeros(4);msg=ct.create_string_buffer(1024)
        if norm(f)>1e-30:
            rc=bic(B.shape[0],B.nnz,ptr(rp),ptr(ci),ptr(vl),ptr(dd),ptr(f),ptr(dx),len(off)-1,ptr(off),ptr(ids),int(c['gs_sweeps']),int(c['preconditioner']=='mcgs'),float(c['linear_rtol']),int(c['linear_maxiter']),ct.byref(it),ct.byref(rel),ptr(stats),ct.cast(msg,P),len(msg))
            if rc or stats[3]:raise RuntimeError('thermal solver '+msg.value.decode()+' breakdown '+str(stats[3]))
        theta[idx]+=dx;rg=norm((A@theta-b)[free])/max(r0,1e-300);peak=max(peak,int(stats[2]));d=metrics();row=dict(update=j,its=it.value,inner_rel=rel.value,global_rel=rg,native_s=float(stats[1]),hot_W=d['hot_to_solid_W'],cold_W=d['solid_to_cold_W'],hot_Tout=d['flow']['hot']['Tout_K'],cold_Tout=d['flow']['cold']['Tout_K'],solid_energy_pct=d['solid_energy_error_pct']);hist.append(row);say('THERMAL',row);save_json(out/'thermal_history.json',hist);save_npz(out/'thermal_checkpoint.npz',T=theta+Tref,update=j)
        if rg<c['outer_thermal_rtol']:break
    d.update(thermal_global_rel=rg,temperature_dofs=n,nnz=A.nnz,colors=len(off)-1,peak_native_bytes=peak,conservative_column_error=defect,timings=timings,seconds=time.perf_counter()-t0,history=hist,flow_frozen=True,full_matrix_parity_checked=False,full_LU_checked=False)
    d['flow_flux_review']=any(abs(v['flux_error_pct'])>c.get('flow_flux_accept_pct',.5) for v in d['flow'].values())
    d['thermal_pass']=bool(rg<c['outer_thermal_rtol'] and d['hot_to_solid_W']>0 and d['solid_to_cold_W']>0 and max(abs(d['solid_energy_error_pct']),abs(d['global_energy_error_with_inlet_reactions_pct']),*map(abs,d['regional_energy_error_pct']))<c['energy_accept_pct'])
    d['thermal_convection_form']='advective'
    d['constant_field_row_error']=float(row_defect)
    d['algebraic_pass']=bool(rg<c['outer_thermal_rtol'])
    d['column_balance_defect_W']=float(np.dot(column_delta,theta))
    save_json(out/'thermal_result.json',d)
    if c['save_vtu']:
        regs=[]
        for name,r,o in zip(NAMES,flows,offsets):r=dict(r);r['it']=int(r['it']);r['T']=theta[o:o+len(r['X'])]+Tref;regs.append((name,r))
        write_vtu(out/'CHT_complete.vtu',regs)
    say('THERMAL', 'PASS' if d['thermal_pass'] else 'REVIEW',out);return d

def main():
    p=argparse.ArgumentParser();p.add_argument('case');p.add_argument('--run');p.add_argument('--hot-checkpoint');p.add_argument('--cold-checkpoint');p.add_argument('--hot-min',type=int,default=200);p.add_argument('--cold-min',type=int,default=100);a=p.parse_args();opts=json.loads(Path(a.case).read_text());run=find_run(opts['flow_case'],a.run);base=json.loads((run/'case.json').read_text());c=dict(base);c.update({k:v for k,v in opts.items() if k not in ('hot','cold')})
    for name in ('hot','cold'):
        c[name]=dict(base[name]);c[name].update(opts[name]);assert min(c[name][k] for k in ('density','cp','nu','Pr','Prt'))>0
        for key in ('nu','density','Re','inlet_port'):
            if c[name][key]!=base[name][key]:raise ValueError('frozen flow setting changed: '+name+'.'+key)
    if not c['hot']['inlet_temperature_K']>c['cold']['inlet_temperature_K']:raise ValueError('hot inlet must exceed cold')
    if c['thermal_backend'] not in ('cpu','gpu') or c['preconditioner'] not in ('mcgs','jacobi') or c['thermal_updates']<1:raise ValueError('invalid thermal settings')
    os.environ['CUDA_VISIBLE_DEVICES']=str(c['thermal_gpu']);out=Path(c['output']+'_'+time.strftime('%Y%m%d_%H%M%S')+'_'+str(os.getpid())).resolve();out.mkdir(parents=True);say('OUTPUT',out,'FLOW RUN',run)
    meshes=[];flows=[]
    for name,explicit,mi in zip(NAMES,(a.hot_checkpoint,a.cold_checkpoint,None),(a.hot_min,a.cold_min,0)):
        with np.load(run/(name+'.npz'),allow_pickle=False) as d:m={k:d[k] for k in d.files if k not in ('initial_velocity','inlet_velocity')}
        r=frozen(run,name,m,explicit,mi);meshes.append(m);flows.append(r);save_npz(out/(name+'_frozen.npz'),**r)
    c['source_run']=str(run);c['flow_iterations']={k:int(r['it']) for k,r in zip(NAMES,flows)};save_json(out/'case.json',c);solve(c,meshes,flows,out)
if __name__=='__main__':main()
