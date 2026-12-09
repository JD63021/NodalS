#!/usr/bin/env python3
"""Use unmodified numerical assembly expressions from archived CPU prototype.
The injected hook exports the first frozen matrices without running SIMPLE.
"""
import argparse,sys, pathlib, subprocess, numpy as np
from scipy.sparse import csr_matrix
ROOT=pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'reference'))

def fixture(out,nz,bf,perturb):
    src=(ROOT/'reference/rans.py').read_text().split("if __name__=='__main__':")[0]
    marker=' history=[]; inner_history=[]; start=time.perf_counter();'
    hook='''
 rng=np.random.default_rng(20261208)
 if perturb:
  x[:3*n]+=rng.normal(0,.025,3*n)
  nut=nu*(.5+3*rng.random(n)); k=ki*(.5+rng.random(n))
 else: nut=viscosity(x,k,tau)
 fr,beta,ut,tb=wallstate(x,k); H,f=flow(x,nut,fr,beta,ut)
 mask=np.zeros(ne,dtype=np.int32)
 for e,ii,*_ in wf: mask[e]|=1<<next(a for a in range(4) if a not in ii)
 with open(out,'wb') as file:
  np.array([n,ne,int(bf)],dtype=np.int32).tofile(file); np.array([nu,gd,supg,pspg],dtype=np.float64).tofile(file)
  X.astype(np.float64).tofile(file); np.c_[E,mask].astype(np.int32).tofile(file); x[:3*n].astype(np.float64).tofile(file); nut.astype(np.float64).tofile(file); k.astype(np.float64).tofile(file)
 # Reference wall state [ut_x,ut_y,ut_z,speed,fr,beta,yp,omega]
 speed=np.linalg.norm(ut,axis=1); lam=np.exp(-wy*np.sqrt(np.maximum(k[E[we]].mean(1),1e-12))/nu/10); om=lam*6*nu/(.075*wy**2)+(1-lam)*fr/(.3*.4*wy)
 states=np.zeros((ne,4,8))
 for i,(e,ii,*_) in enumerate(wf): states[e,next(a for a in range(4) if a not in ii)]=np.r_[ut[i],speed[i],fr[i],beta[i],fr[i]*wy[i]/nu,om[i]]
 return n,ne,[H[:3*n,:3*n],Bfull,H[3*n:,:3*n],H[:3*n,3*n:],-H[3*n:,3*n:]],f[:3*n],states
'''
    assert marker in src
    src=src.replace(marker,hook+'\n'+marker,1)
    ns={'out':str(out),'perturb':perturb};exec(compile(src,'reference/rans.py','exec'),ns)
    return ns['run'](nr=2,nz=nz,L=50,Re=50000,bf=bf)

def compare(path,n,ne,refs,rhs,states):
    with open(path,'rb') as f:
        for name,ref in zip(['A','B','D','G','C'],refs):
            count=int(np.fromfile(f,np.int32,1)[0]); row=np.fromfile(f,np.int32,ref.shape[0]+1); col=np.fromfile(f,np.int32,count); val=np.fromfile(f,np.float64,count); got=csr_matrix((val,col,row),shape=ref.shape)
            diff=got-ref; rel=np.linalg.norm(diff.data)/max(np.linalg.norm(ref.data),1e-30); mx=np.max(np.abs(diff.data),initial=0); print(f'{name}: relative_Frobenius={rel:.3e} max_abs={mx:.3e}',flush=True); assert rel<2e-11,name
        v=np.fromfile(f,np.float64,3*n); s=np.fromfile(f,np.float64,ne*4*8).reshape(ne,4,8); assert not f.read(1)
        for name,a,b in [('wall_rhs',v,rhs),('wall_state',s,states)]:
            # RHS can be near cancellation: denominator floor is absolute 1e-12.
            rel=np.linalg.norm(a-b)/max(np.linalg.norm(b),1e-12); mx=np.max(np.abs(a-b)); print(f'{name}: relative_L2={rel:.3e} max_abs={mx:.3e}',flush=True); assert np.allclose(a,b,rtol=2e-10,atol=2e-11),name
    print('PASS independent Python matrix comparison',flush=True)

def main():
    p=argparse.ArgumentParser();p.add_argument('--exe',required=True);p.add_argument('--gpu',action='store_true');p.add_argument('--out',default='audit_results');a=p.parse_args();out=pathlib.Path(a.out);out.mkdir(exist_ok=True,parents=True)
    for name,nz,bf,perturb in [('re50k_960',10,True,False),('re50k_1920_perturbed',20,True,True),('no_bf_perturbed',10,False,True)]:
        print('\nCASE',name,flush=True); inp=out/(name+'.bin'); n,ne,ref,rhs,states=fixture(inp,nz,bf,perturb)
        for mode in ['cpu','gpu'] if a.gpu else ['cpu']:
            dest=out/(name+'_'+mode+'.bin');subprocess.run([str(pathlib.Path(a.exe).resolve()),str(inp),str(dest),mode],check=True);compare(dest,n,ne,ref,rhs,states)
if __name__=='__main__':main()
