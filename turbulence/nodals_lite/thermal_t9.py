"""Native T8 assembly reused for two fluid regions and one conducting solid."""
import ctypes as ct,json,time,subprocess
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from scipy.sparse import coo_matrix,csr_matrix,diags
from scipy.sparse.csgraph import reverse_cuthill_mckee
from scipy.sparse.linalg import spsolve
from thermal_assembly_t8b import Thermal,geometry,pairs,norm,relative
from thermal_linear_t8 import arr,ptr,coloring,P
from run_temperature import NQ,facegeom,sections, MFACE
from run_temperature_t3 import wall_geometry,symmetric_degree6,jayatilleke,assemble
from run_cht_t7 import interface_operator
from run_solid_t5 import assemble_conduction,write_vtu
ROOT=Path(__file__).resolve().parent

def load_flow(path,m):
    path=Path(path);d=dict(np.load(path/'checkpoint.npz'));f=json.loads((path/'case.json').read_text());res=json.loads((path/'result.json').read_text());
    if not np.array_equal(d['X'],m['X']) or not np.array_equal(np.sort(d['E'],axis=1),np.sort(m['E'],axis=1)):raise ValueError('checkpoint geometry mismatch '+str(path))
    if f.get('wall_sampling')!='centroid' or not f.get('bf3') or f.get('turbulence_model')!='ktau_sst':raise ValueError('T9 requires centroid k-tau BF3')
    return dict(u=d['u'],nut=d['nut'].ravel(),ut=d['adaptive_wall_states'][:,4],E=d['E'],flow_result=res,case=f)

def inlet_matrix(X,I,u,axis):
    # Negative outward inlet flux. This touches only prescribed inlet rows/cols.
    N=np.vstack(([1/3]*3,[.6,.2,.2],[.2,.6,.2],[.2,.2,.6]));w=np.array([-27,25,25,25])/48;a=facegeom(X,I)[0];un=-(u[I]@axis)@N.T
    return a[:,None,None]*np.einsum('q,fq,qi,qj->fij',w,un,N,N)

def solve(c,meshes,flows,out):
    t0=time.perf_counter();out=Path(out);out.mkdir(exist_ok=True,parents=True);mh,mc,ms=meshes;offsets=[0,len(mh['X']),len(mh['X'])+len(mc['X'])];X=np.vstack((mh['X'],mc['X'],ms['X']));n=len(X);ks=float(c['solid_conductivity_W_mK']);Es=arr(ms['E']+offsets[2],np.int32);gs,Vs=geometry(X,Es);regions=[];ps=[];N24,w24=map(arr,symmetric_degree6());N4=arr(NQ);Tref=float(c['cold']['inlet_temperature_K']);theta=np.zeros(n);fixed=[]
    for name,m,fl,off in zip(('hot','cold'),(mh,mc),flows,offsets):
        p=c[name];E=arr(fl.get('E',m['E']),np.int32);I,O,W=[arr(m[k],np.int32) for k in ('inlet_faces','outlet_faces','wall_faces')];x=arr(m['X']);axis=arr(m['axis']);u=arr(fl['u']);nut=arr(fl['nut']);ut=arr(fl['ut']);rho=p['density'];cp=p['cp'];nu=p['nu'];Pr=p['Pr'];Prt=p['Prt'];rhocp=rho*cp;gf,Vf=geometry(x,E);owner,opp,wa,wn,y=wall_geometry(x,E,W);ix=ms[name+'_wall_ids'];Ws=arr(ms[name+'_solid_faces']+offsets[2],np.int32);Wc=W[ix]+off;Ec=E[owner[ix]]+off
        if u.shape!=x.shape or nut.shape!=(len(x),) or ut.shape!=(len(W),) or not np.isfinite(np.r_[u.ravel(),nut,ut]).all() or np.any(nut<0) or np.any(ut<=0):raise ValueError('invalid flow fields '+name)
        Tp,_=jayatilleke(y*ut/nu,Pr,Prt,c['kappa'],c['E_log']);h=rhocp*ut[ix]/Tp[ix];ha=arr(h*wa[ix]);a=arr(nu/Pr+nut/Prt);f=np.unique(I)+off;theta[f]=p['inlet_temperature_K']-Tref;fixed.extend(f);ps.extend([pairs(E+off,E+off),pairs(O+off,O+off),pairs(I+off,I+off),pairs(np.c_[Wc,Ws],np.c_[Ec,Ws])]);regions.append(SimpleNamespace(name=name,m=m,fl=fl,off=off,nf=len(x),X=x,Ef=E,gf=gf,Vf=Vf,I=I,O=O,W=W,axis=axis,owner=arr(owner,np.int32),opp=arr(opp,np.int32),wa=wa,wn=arr(wn),y=y,ix=ix,Ws=Ws,Wc=Wc,Ec=Ec,h=h,ha=ha,a=a,rhocp=rhocp,kf=rhocp*nu/Pr,u=u,nut=nut,ut=ut,nu=nu,Pr=Pr,Prt=Prt,oa=arr(facegeom(x,O)[0]),N4=N4,N24=N24,w24=w24,bf=True,ks=ks,qv=0.,c=c))
    ps.append(pairs(Es,Es));r=np.concatenate([x[0] for x in ps]);col=np.concatenate([x[1] for x in ps]);G=coo_matrix((np.ones(len(r)),(r,col)),shape=(n,n)).tocsr();G.sort_indices();key=np.repeat(np.arange(n,dtype=np.int64),np.diff(G.indptr))*n+G.indices;slots=[]
    for rr,cc in ps:
        k=rr.astype(np.int64)*n+cc;sl=np.searchsorted(key,k);assert np.array_equal(key[sl],k);slots.append(arr(sl,np.int32))
    matrix=lambda v:csr_matrix((v,G.indices,G.indptr),shape=G.shape)
    backend=c['thermal_backend'];subprocess.run(['bash',str(ROOT/'thermal_native/build_assembly_t8b.sh'),backend],check=True);lib=ct.CDLL(str(ROOT/'build'/f'libthermal_assembly_t8b_{backend}.so'));lib.thermal_is_cuda.restype=ct.c_int;assert lib.thermal_is_cuda()==int(backend=='gpu');fn=lib.thermal_assemble;fn.argtypes=[ct.c_int]*7+[P]*19+[ct.c_double,ct.c_double,ct.c_int,ct.c_double,ct.c_double]+[P]*4+[ct.c_int];fn.restype=ct.c_int
    bic=lib.thermal_bic;bic.argtypes=[ct.c_int,ct.c_int,P,P,P,P,P,P,ct.c_int,P,P,ct.c_int,ct.c_int,ct.c_double,ct.c_int,ct.POINTER(ct.c_int),ct.POINTER(ct.c_double),P,P,ct.c_int];bic.restype=ct.c_int
    solid=SimpleNamespace(Es=Es,gs=gs,Vs=Vs,esslot=slots[-1],n=n,nf=0,graph=G,fn=fn,rhocp=1.,c=c,bf=False,ks=ks,qv=0.,O=np.empty((0,3),np.int32),oa=np.empty(0),axis=np.zeros(3),W=np.empty((0,3),np.int32),owner=np.empty(0,np.int32),opp=np.empty(0,np.int32),wn=np.empty((0,3)),N4=N4,N24=N24,w24=w24,oslot=np.empty(0,np.int32),wslot=np.empty(0,np.int32));start=time.perf_counter();av,b,ss=Thermal.native(solid,1);As=matrix(av);sr,br,*_=assemble_conduction(X,Es,np.zeros(len(Es),int),[ks],[0.]);err=lambda a,b:norm((a-b).data)/max(norm(b.data),1e-300);parity={'solid':err(As,sr)};A=As.copy();timings={'solid_native_s':float(ss[1])}
    for j,f in enumerate(regions):
        f.n=n;f.graph=G;f.fn=fn;f.efslot,f.oslot,isl,f.wslot=slots[4*j:4*j+4];av,_,st=Thermal.native(f,0,f.u,f.a);np.add.at(av,isl,f.rhocp*inlet_matrix(f.X,f.I,f.u,f.axis).ravel());f.A=matrix(av)
        # Reuse mode 2 with only the coupled wall faces; outer cold wall remains adiabatic.
        subset=SimpleNamespace(**vars(f));subset.W=f.W[f.ix];kv,_,kst=Thermal.native(subset,2,h=f.ha);f.K=matrix(kv);A=A+f.A+f.K;ar,*_=assemble(f.X,f.Ef,f.u,f.nut,f.I,f.O,f.W,f.axis,f.nu,f.Pr,f.Prt,0.,f.rhocp,c['supg'],True);ar=ar*f.rhocp;rr,cc=pairs(f.I,f.I);ar+=coo_matrix((f.rhocp*inlet_matrix(f.X,f.I,f.u,f.axis).ravel(),(rr,cc)),shape=ar.shape).tocsr();ac=ar.tocoo();ar=coo_matrix((ac.data,(ac.row+f.off,ac.col+f.off)),shape=G.shape).tocsr();kr,*_=interface_operator(f.Ef+f.off,f.Wc,f.Ws,f.owner[f.ix],f.wa[f.ix],f.h,n);parity[f.name+'_fluid']=err(f.A,ar);parity[f.name+'_interface']=err(f.K,kr);timings[f.name+'_native_s']=float(st[1]);timings[f.name+'_interface_native_s']=float(kst[1]);f.div_rms=float(np.sqrt(st[2]/f.Vf.sum()));f.bf_defect=float(st[3]);f.yp=f.y*f.ut/f.nu
    timings['assembly_and_parity_s']=time.perf_counter()-start
    if max(parity.values())>1e-10:raise RuntimeError('matrix parity failed '+str(parity))
    fixed=np.array(sorted(set(fixed)));free=np.setdiff1d(np.arange(n),fixed);M=A[free][:,free].tocsr();M.sort_indices();perm=reverse_cuthill_mckee(M,symmetric_mode=False);idx=free[perm];M=M[perm][:,perm].tocsr();M.sort_indices();diag=M.diagonal();assert np.all(diag>0);B=(diags(1/diag)@M).tocsr();B.sort_indices();off,ids=coloring(B);rp,ci,vl,dd=arr(B.indptr,np.int32),arr(B.indices,np.int32),arr(B.data),arr(B.diagonal());r0=norm((b-A@theta)[free]);hist=[];tol=c['linear_rtol'];t=time.perf_counter();peak=0
    for j in range(1,int(c['thermal_updates'])+1):
        f=arr((b-A@theta)[idx]/diag);x=np.zeros_like(f);it=ct.c_int();rel=ct.c_double();stats=np.zeros(4);msg=ct.create_string_buffer(1024)
        if norm(f)>1e-30:
            rc=bic(B.shape[0],B.nnz,ptr(rp),ptr(ci),ptr(vl),ptr(dd),ptr(f),ptr(x),len(off)-1,ptr(off),ptr(ids),int(c['gs_sweeps']),int(c['preconditioner']=='mcgs'),float(tol),int(c['linear_maxiter']),ct.byref(it),ct.byref(rel),ptr(stats),ct.cast(msg,P),len(msg))
            if rc or stats[3]:raise RuntimeError('thermal solver '+msg.value.decode()+' breakdown '+str(stats[3]))
        theta[idx]+=x;rg=norm((A@theta-b)[free])/max(r0,1e-300);peak=max(peak,int(stats[2]));row=dict(update=j,its=it.value,inner_rel=rel.value,global_rel=rg,native_s=float(stats[1]));hist.append(row);print('T9 thermal',row,flush=True)
        tmp=out/'thermal_history.tmp.json';tmp.write_text(json.dumps(hist));tmp.replace(out/'thermal_history.json')
        if rg<c['outer_thermal_rtol']:break
    timings['iterative_total_s']=time.perf_counter()-t;res=A@theta-b;luerr=None
    if c['verify_lu']:
        t=time.perf_counter();bc=np.zeros(n);bc[fixed]=theta[fixed];ref=spsolve(A[free][:,free].tocsc(),(b-A@bc)[free]);luerr=float(np.max(abs(ref-theta[free])));timings['lu_s']=time.perf_counter()-t
    results={};profiles={};loads=[];gains=[];reactions=[];film=[]
    for f in regions:
        s,Q,Tb,*_=sections(f.m,f.X,f.u,theta[f.off:f.off+f.nf],f.axis,float(f.m['diameter']),0.,f.kf);Tb=Tb+Tref;adv=f.rhocp*(Q[-1]*(Tb[-1]-Tref)-Q[0]*(Tb[0]-Tref));q=f.h*(theta[f.Ws].mean(1)-theta[f.Ec].mean(1));load=float(np.dot(f.wa[f.ix],q));reaction=float(res[np.unique(f.I)+f.off].sum());loads.append(load);gains.append(adv);reactions.append(reaction);z=f.X[f.W[f.ix]].mean(1)@f.axis;z-=np.min(f.X@f.axis);Ts=Tref+theta[f.Ws].mean(1);delta=Ts-np.interp(z,s,Tb);area=f.wa[f.ix];mid=(z>.2*s[-1])&(z<.8*s[-1]);hbulk=float(np.sum(area[mid]*q[mid])/np.sum(area[mid]*delta[mid]));film.append(hbulk);fr=f.fl.get('flow_result',{});results[f.name]=dict(Tin_K=float(Tb[0]),Tout_K=float(Tb[-1]),Qin_m3_s=float(Q[0]),Qout_m3_s=float(Q[-1]),capacity_W_K=float(f.rhocp*Q[0]),advective_gain_W=float(adv),interface_inward_W=load,inlet_reaction_W=reaction,dp_Pa=float(fr.get('dp',0.)*c[f.name]['density']),flow_mom=fr.get('final_mom_rtol'),flow_cont=fr.get('final_cont_rtol'),flow_converged=fr.get('converged'),yplus_mean=float(np.average(f.yp,weights=f.wa)),yplus_min=float(f.yp.min()),yplus_max=float(f.yp.max()),div_rms=f.div_rms,bf3_defect=f.bf_defect,developed_film_W_m2K=hbulk,developed_Nu=hbulk*float(f.m['diameter'])/f.kf);profiles[f.name]=dict(s_m=s.tolist(),Tb_K=Tb.tolist(),Q_m3_s=Q.tolist())
    qh=-loads[0];qc=loads[1];qmean=(qh+qc)/2;den=max(abs(qmean),1e-30);balance=100*(qh-qc)/den;globalerr=100*(sum(gains)-sum(reactions))/den;raw=100*sum(gains)/den;reg=[100*(a-b-r)/den for a,b,r in zip(gains,loads,reactions)];C1,C2=[results[k]['capacity_W_K'] for k in ('hot','cold')];Cmin=min(C1,C2);Cr=Cmin/max(C1,C2);R=c['inner_diameter_m']/2;Ro=R+c['wall_thickness_m'];L=c['length_m'];dTin=c['hot']['inlet_temperature_K']-c['cold']['inlet_temperature_K']
    def ntu(h1,h2):
        if min(h1,h2)<=0:return None
        UA=1/(1/(h1*2*np.pi*R*L)+np.log(Ro/R)/(2*np.pi*ks*L)+1/(h2*2*np.pi*Ro*L));N=UA/Cmin
        if c['arrangement']=='coflow':eps=-np.expm1(-N*(1+Cr))/(1+Cr)
        elif abs(1-Cr)<1e-10:eps=N/(1+N)
        else:eps=-np.expm1(-N*(1-Cr))/(1-Cr*np.exp(-N*(1-Cr)))
        return dict(UA_W_K=float(UA),NTU=float(N),effectiveness=float(eps),heat_W=float(eps*Cmin*dTin),hot_out_K=float(c['hot']['inlet_temperature_K']-eps*Cmin*dTin/C1),cold_out_K=float(c['cold']['inlet_temperature_K']+eps*Cmin*dTin/C2))
    hc=[]
    for f in regions:
        Re=c[f.name]['Re'];ff=(.79*np.log(Re)-1.64)**-2;Nu=(ff/8)*(Re-1000)*f.Pr/(1+12.7*np.sqrt(ff/8)*(f.Pr**(2/3)-1));hc.append(Nu*f.kf/float(f.m['diameter']))
    Eall=np.vstack((regions[0].Ef,regions[1].Ef+offsets[1],Es));regid=np.repeat([0,1,2],[len(regions[0].Ef),len(regions[1].Ef),len(Es)]);d=dict(arrangement=c['arrangement'],backend=backend,fluid_hot_tets=len(regions[0].Ef),fluid_cold_tets=len(regions[1].Ef),solid_tets=len(Es),temperature_dofs=n,nnz=A.nnz,colors=len(off)-1,peak_native_bytes=peak,flow=results,hot_to_solid_W=qh,solid_to_cold_W=qc,solid_energy_error_pct=balance,global_energy_error_with_inlet_reactions_pct=globalerr,raw_hot_cold_advective_mismatch_pct=raw,regional_energy_error_pct=reg,thermal_global_rel=hist[-1]['global_rel'],max_error_vs_LU_K=luerr,parity=parity,temperature_min_K=float(theta.min()+Tref),temperature_max_K=float(theta.max()+Tref),effectiveness=float(qmean/(Cmin*dTin)),NTU_from_computed_film=ntu(*film),NTU_Gnielinski_hydraulic_diameter_approx=ntu(*hc),timings=timings,seconds=time.perf_counter()-t0,history=hist,profiles=profiles)
    d['thermal_pass']=bool(qh>0 and qc>0 and abs(balance)<c['energy_accept_pct'] and abs(globalerr)<c['energy_accept_pct'] and max(abs(a) for a in reg)<c['energy_accept_pct'] and d['thermal_global_rel']<c['outer_thermal_rtol'] and (luerr is None or luerr<c['temperature_accept_K']))
    (out/'thermal_result.json').write_text(json.dumps(d,indent=2));np.savez_compressed(out/'thermal_checkpoint.npz',X=X,E=Eall,T=theta+Tref,material_id=regid)
    if c['save_vtu']:write_vtu(out/'thermal.vtu',X,Eall,theta+Tref,regid,np.array([regions[0].kf,regions[1].kf,ks]),np.zeros(3))
    return d
