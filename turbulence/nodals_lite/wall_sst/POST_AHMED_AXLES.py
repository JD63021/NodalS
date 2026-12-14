#!/usr/bin/env python3
"""Body-only force and moment recovery from saved NodalS checkpoints.
Direct normal traction integrated at face quadrature; applied wall shear constant
per face, BF3 reaction resultant at face centroid (lumped moment convention).
"""
import argparse,json,csv
from pathlib import Path
import numpy as np
from a5_reaction import topology,geometry,evaluate,LOCAL,face_rule

REF=np.array([.299,.345,.010,.335]); RSM=np.array([.295,.387,.014,.373]); LABELS=('CD','CL','CL_front','CL_rear')

def direct_moment(X,U,P,nut,mask,face,nu,origin):
    _,g,_,normal,area,_=geometry(X)
    j=np.arange(len(X)); n=normal[j,face]; a=area[j,face]; ids=LOCAL[face]
    amp=-20/27*np.einsum('efja,efa->ef',U[:,LOCAL],normal)*mask
    g0=np.einsum('eia,eib->eab',U,g)
    force=np.zeros((len(X),3));moment=force.copy()
    for b,w in face_rule():
        N=np.zeros((len(X),4));N[j[:,None],ids]=b
        gu=g0.copy()
        for h,(i,k,l) in enumerate(LOCAL):
            dg=27*(N[:,k,None]*N[:,l,None]*g[:,i]+N[:,i,None]*N[:,l,None]*g[:,k]+N[:,i,None]*N[:,k,None]*g[:,l])
            gu+=amp[:,h,None,None]*normal[:,h,:,None]*dg[:,None,:]
        div=np.trace(gu,axis1=1,axis2=2)
        S=gu+gu.transpose(0,2,1)-2/3*div[:,None,None]*np.eye(3)
        pressure=np.einsum('ei,ei->e',N,P);visc=nu+np.einsum('ei,ei->e',N,nut)
        tr=pressure-visc*np.einsum('ea,eab,eb->e',n,S,n)
        df=w*a[:,None]*tr[:,None]*n
        pos=np.einsum('ei,eia->ea',N,X)
        force+=df;moment+=np.cross(pos-origin,df)
    return force,moment

def coeff(F,M,q,wb):
    rear=-M[1]/wb
    return np.array([F[0],F[2],F[2]-rear,rear])/q

def calculate(run,cpfile,xf,xr,zax):
    c=json.loads((run/'case.json').read_text());origin=np.array([xf,0.,zax]);wb=xr-xf
    if wb<=0:raise ValueError('rear axle must be downstream of front axle')
    with np.load(c['mesh']) as m,np.load(cpfile) as cp:
        X,E,U,P,nut=[cp[k] for k in ('X','E','u','p','nut')];it=int(cp['it']);wf=m['wall_faces'];body=m['body_faces']
        if not np.array_equal(X,m['X']) or not np.array_equal(np.sort(E,axis=1),np.sort(m['E'],axis=1)):raise ValueError('mesh/checkpoint mismatch')
        if int(m['slant_deg'])!=25:raise ValueError('This reference is for Ahmed 25 degrees')
        xyz=X[body];xmin=float(xyz[:,:,0].min());xmax=float(xyz[:,:,0].max())
        if abs(xmin+1.044)>1e-5 or abs(xmax)>1e-5:raise ValueError(f'Unexpected body extent {xmin},{xmax}; verify axle coordinates')
        rho=float(c.get('density',1.));q=.5*rho*float(m['reference_speed'])**2*float(m['reference_area'])
        keys={tuple(f):i for i,f in enumerate(np.sort(wf,axis=1))};bi=np.array([keys[tuple(f)] for f in np.sort(body,axis=1)])
        adaptive='adaptive_wall_states' in cp
        if not adaptive:raise ValueError('Expected saved adaptive wall states; cannot recover adaptive shear from centroid')
        st=cp['adaptive_wall_states'];assert st.shape==(len(wf),8) and np.isfinite(st).all()
        owners,inv,opp,mask=topology(E,wf);F={k:np.zeros(3) for k in ('direct','reaction','galerkin')};M={k:np.zeros(3) for k in F};err=0.;scale=0.
        for start in range(0,len(bi),512):
            s=bi[start:start+512];idx=inv[s];e=E[owners[idx]];j=np.arange(len(s));o=opp[s];xx=X[e];uu=U[e];pp=P[e];nt=nut[e];mm=mask[idx]
            d=evaluate(xx,uu,pp,nt,mm,c['nu'],c['graddiv'],c['supg'])
            n=d['normal'][j,o];a=d['area'][j,o];r=X[wf[s]].mean(1)-origin
            shear=a[:,None]*st[s,5,None]*st[s,:3]
            fd,md=direct_moment(xx,uu,pp,nt,mm,o,c['nu'],origin)
            expected=a[:,None]*d['direct'][j,o,None]*n
            err=max(err,float(np.max(np.abs(fd-expected))));scale=max(scale,float(np.max(np.abs(expected))))
            F['direct']+=(fd+shear).sum(0);M['direct']+=(md+np.cross(r,shear)).sum(0)
            for k,field in [('reaction','reaction'),('galerkin','reaction_no_stab')]:
                df=a[:,None]*d[field][j,o,None]*n+shear
                F[k]+=df.sum(0);M[k]+=np.cross(r,df).sum(0)
        if err>1e-10*max(1.,scale):raise RuntimeError(f'Direct face integral mismatch: {err}')
        rows={k:coeff(rho*F[k],rho*M[k],q,wb) for k in F}
        out=dict(iteration=it,checkpoint=str(cpfile),tets=len(E),front_x=xf,rear_x=xr,axle_z=zax,wheelbase=wb,qA_N=q,direct_face_force_parity_abs_kinematic=err,coefficients={k:dict(zip(LABELS,v.tolist())) for k,v in rows.items()},force_N={k:(rho*v).tolist() for k,v in F.items()},moment_about_front_Nm={k:(rho*v).tolist() for k,v in M.items()},reference=dict(zip(LABELS,REF.tolist())),reference_RSM=dict(zip(LABELS,RSM.tolist())),reaction_moment_note='Face resultant located at triangle centroid; not a separately resolved rotational reaction.')
        return out

def show(o):
    print(f'\nAHMED AXLE COMPARISON: global iteration {o["iteration"]}, {o["tets"]} tets')
    print(f'front x={o["front_x"]:.3f} rear x={o["rear_x"]:.3f} z={o["axle_z"]:.3f} wheelbase={o["wheelbase"]:.3f} m')
    print(f'{"coefficient":12s} {"experiment":>11s} {"Fluent RSM":>11s} {"direct":>11s} {"direct err%":>12s} {"reaction*":>11s} {"react err%":>11s} {"Galerkin*":>11s}')
    for i,k in enumerate(LABELS):
        d=o['coefficients']['direct'][k];r=o['coefficients']['reaction'][k];g=o['coefficients']['galerkin'][k]
        print(f'{k:12s} {REF[i]:11.6f} {RSM[i]:11.6f} {d:11.6f} {100*(d/REF[i]-1):+12.3f} {r:11.6f} {100*(r/REF[i]-1):+11.3f} {g:11.6f}')
    print('Pitching moment about front axle [N m]:', {k:round(v[1],8) for k,v in o['moment_about_front_Nm'].items()})
    print('Front lift is close to zero in experiment; inspect absolute coefficient error:',round(o['coefficients']['direct']['CL_front']-.010,7))
    print('* Reaction and Galerkin moments use face-centroid resultant approximation.')

def main():
    p=argparse.ArgumentParser();p.add_argument('run',type=Path);p.add_argument('--all',action='store_true',help='also process archived checkpoints (not unsaved history rows)');p.add_argument('--front-x',type=float,default=-.842);p.add_argument('--rear-x',type=float,default=-.372);p.add_argument('--axle-z',type=float,default=0.);a=p.parse_args();run=a.run
    paths=sorted((run/'checkpoints').glob('it_*.npz')) if a.all else []
    paths.append(run/'checkpoint.npz');res={}
    for cp in paths:
        o=calculate(run,cp,a.front_x,a.rear_x,a.axle_z);res[o['iteration']]=o;show(o)
    rows=[res[i] for i in sorted(res)];(run/'ahmed_axles.json').write_text(json.dumps(rows[-1],indent=2)+'\n')
    if a.all:
        with (run/'ahmed_axle_history.csv').open('w',newline='') as f:
            w=csv.writer(f);w.writerow(['it']+[k+'_'+v for k in ('direct','reaction','galerkin') for v in LABELS]);w.writerows([[o['iteration']]+[o['coefficients'][k][v] for k in ('direct','reaction','galerkin') for v in LABELS] for o in rows])
        for end in range(200,((rows[-1]['iteration']+199)//200)*200+1,200):
            sel=[o for o in rows if end-200<=o['iteration']<=end]
            if not sel:continue
            v=np.array([[o['coefficients']['direct'][k] for k in LABELS] for o in sel]);print(f'ARCHIVED WINDOW {end-200}-{end} n={len(sel)} actual {sel[0]["iteration"]}-{sel[-1]["iteration"]}: direct means',dict(zip(LABELS,v.mean(0).tolist())))
if __name__=='__main__':main()
