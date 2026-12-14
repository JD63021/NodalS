#!/usr/bin/env python3
"""Internal pre-run native assembly audit: actual CPU and GPU kernels on a tiny tet."""
import ctypes as ct,json,sys,os
import numpy as np
from scipy.sparse import csr_matrix
from native import ElementParams,Desc,desc,ptr
from a9_native_build import build
from pathlib import Path
cfg=json.loads(Path(sys.argv[1]).read_text());arm='full32_direct' if cfg.get('scalar_reconstruction')=='direct' else 'full32'
# Some deployed versions select the split wall arm independently.
# Audit the two assembly implementations and the selected dedicated projection.
assert cfg.get('bf3_precision')=='full32','A9 initial port expects full32 GPU arm'
backends=('cpu',) if '--cpu-only' in sys.argv else ('cpu','gpu')
libs={b:ct.CDLL(str(build(arm,b))) for b in backends}
P=ct.c_void_p;I=ct.c_int
X=np.array([[0,0,0],[1,0,0],[0,1,0],[0,0,1]],dtype='f8');n=4;nu=float(cfg['nu']);par=ElementParams(nu,float(cfg['graddiv']),float(cfg['supg']),float(cfg['pspg']),1)
D=np.full(27,.08,dtype='f8')
def call(lib,mode,U,K,O,mask=0,light=0):
    cells=np.array([[0,1,2,3,mask]],dtype='i4');M=csr_matrix(np.ones((4,4)));M.data[:]=0;keep=[];d=desc(M,keep);rhs=np.zeros(n);num=np.zeros(n);den=np.zeros(n);msg=ct.create_string_buffer(1024)
    fn=lib.rans_scalar_variant;fn.argtypes=[I,I,P,P,P,P,P,P,ElementParams,Desc,I,P,P,P,P,I,P,I];fn.restype=I
    code=fn(n,1,ptr(cells),ptr(X),ptr(U),ptr(K),ptr(O),ptr(D),par,d,mode,ptr(M.data),ptr(rhs),ptr(num),ptr(den),light,msg,1024)
    if code:raise RuntimeError(msg.value.decode())
    if mode==2:return num/den
    return M.toarray(),rhs

def project(lib,U,K,O,mask=0,light=0):
    cells=np.array([[0,1,2,3,mask]],dtype='i4');num=np.zeros(n);den=np.zeros(n);msg=ct.create_string_buffer(1024);fn=lib.rans_nut_project;fn.argtypes=[I,I]+[P]*6+[ElementParams,I,P,I,P,P,P,I];fn.restype=I
    code=fn(n,1,ptr(cells),ptr(X),ptr(U),ptr(K),ptr(O),ptr(D),par,light,None,27,ptr(num),ptr(den),msg,1024)
    if code:raise RuntimeError(msg.value.decode())
    return num/den

def compare(a,b,label):
    a=np.asarray(a);b=np.asarray(b);assert np.isfinite(a).all() and np.isfinite(b).all();err=np.linalg.norm(a-b)/max(np.linalg.norm(a),np.linalg.norm(b),1e-30)
    if err>5e-9:raise RuntimeError(f'{label}: relative error {err}')
    print('A9_AUDIT PASS',label,'relative',err,flush=True)

# Constant fields, zero velocity: exact row sums, zero production, known viscosity.
U=np.zeros(12);K=np.full(n,.04);O=np.full(n,20.);vol=1./6
om=20.;k=.04;dist=D[0];a11=np.sqrt(k)/(.09*om*dist);a12=500*nu/(dist*dist*om);a13=4*.856*k/(1e-10*dist*dist);F1=np.tanh(min(max(a11,a12),a13,10.)**4);beta=.075*F1+.0828*(1-F1)
for b,lib in libs.items():
    for mode,react in [(0,.09*om),(1,beta*om)]:
        A,f=call(lib,mode,U,K,O);compare(A@np.ones(n),np.full(n,react*vol/4),b+' exact reaction mode '+str(mode));assert np.linalg.norm(f)<1e-13
    compare(call(lib,2,U,K,O),K/O,b+' exact eddy viscosity');compare(project(lib,U,K,O),K/O,b+' exact dedicated viscosity')
# Nonconstant omega/k with positive and negative cross gradients; BF3 and bulk.
U=np.ascontiguousarray(np.array([[.3,.2,.1],[.6,.1,-.2],[.4,-.1,.1],[.8,.2,.2]]).T.ravel());K=np.array([.04,.08,.06,.05]);
for O in (np.array([20.,32.,24.,26.]),np.array([32.,20.,28.,26.])):
    for mask in (0,1):
        for backend,lib in libs.items():
            for mode in (0,1):
                a,f=call(lib,mode,U,K,O,mask,1);assert np.isfinite(a).all() and np.isfinite(f).all() and np.all(np.diag(a)>0)
            compare(call(lib,2,U,K,O,mask,1),project(lib,U,K,O,mask,1),backend+' baseline vs dedicated nut')
        if 'gpu' in libs:
            for mode in (0,1):
                a,f=call(libs['cpu'],mode,U,K,O,mask,1);b,g=call(libs['gpu'],mode,U,K,O,mask,1);compare(a,b,f'CPU/GPU matrix mode {mode} mask {mask}');compare(f,g,f'CPU/GPU rhs mode {mode} mask {mask}')
            compare(project(libs['cpu'],U,K,O,mask,1),project(libs['gpu'],U,K,O,mask,1),'CPU/GPU dedicated nut')
print('A12_NATIVE AUDIT PASS',backends)
