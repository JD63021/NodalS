import ctypes as ct
import sys
import numpy as np
P=ct.c_void_p
lib=ct.CDLL(sys.argv[1])
args=[ct.c_int]+[P]*11+[ct.c_double,P]+[ct.c_double]*4+[ct.c_int,P,P,ct.c_int,P,P,P]
lib.a7_adaptive_sample.argtypes=args
lib.a7_adaptive_sample_guarded.argtypes=args+[ct.c_int,ct.c_int]
ptr=lambda a:P(a.ctypes.data)
X=np.array([[0.,0,0],[1,0,0],[0,1,0],[0,0,1]])
E=np.arange(4,dtype=np.int32);g=np.array([[-1.,-1,-1],[1,0,0],[0,1,0],[0,0,1]])
n=np.array([[1.,1,1],[-1,0,0],[0,-1,0],[0,0,-1]]);n[0]/=np.sqrt(3)
adj=np.full(4,-1,np.int32);mask=np.array([8],np.int32);owner=np.array([0],np.int32);opp=np.array([3],np.int32);physical=np.array([1],np.int32)
U=np.tile([1.,0,0],(4,1));k=np.full(4,.1);lag=np.ones(1)
def run(nu,guard=None,cap=1.):
    state=np.zeros(8);diag=np.zeros(9);ref=np.zeros(1);ce=np.full(30,-2,np.int32);cb=np.zeros(120)
    a=[1,*map(ptr,(X,E,g,n,adj,mask,owner,opp,physical,U,k)),nu,ptr(lag),30.,300.,300.,cap,2,ptr(state),ptr(diag),1,ptr(ref),ptr(ce),ptr(cb)]
    rc=lib.a7_adaptive_sample(*a) if guard is None else lib.a7_adaptive_sample_guarded(*a,*guard)
    assert rc==0 and np.isfinite(state).all();return state,diag
old=run(.0001);disabled=run(.0001,(0,0));assert all(np.array_equal(a,b) for a,b in zip(old,disabled))
s,d=run(.0001,(1,1));assert np.array_equal(d[:2],[4,4]) and np.all(d[2:5]==.25)
s,d=run(.001,(1,1));assert np.array_equal(d[:2],[1,1]) and np.allclose(d[2:5],[.03,.3,.3])
s,d=run(.001,(1,1),.2);assert np.array_equal(d[:2],[4,4]) and np.all(d[2:5]==.25)
s,d=run(.0001,(1,0));assert d[0]==4 and d[1]==1
print('PASS: compiled A7 legacy ABI parity; below-centroid guard; partially overlapping interval; rejected shorter fallback; independent momentum/tau guard')
