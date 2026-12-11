#!/usr/bin/env python3
"""Check actual C++ wall distances for selected volume quadratures and layout."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path.cwd()))
from wall_distance import evaluate
from formulation import OPTIONS,formulation_mode
import itertools
import numpy as np
for bits in itertools.product(range(2),repeat=3):
    cfg={k:v[b] for (k,v),b in zip(OPTIONS.items(),bits)}
    assert formulation_mode(cfg)==sum(b<<i for i,b in enumerate(bits))
assert formulation_mode({})==0
try: formulation_mode({'stabilization_metric':'typo'})
except ValueError: pass
else: raise AssertionError('invalid mode accepted')
X=np.array([[0.,0.,0.],[1.,0.,0.],[0.,1.,0.],[.2,.2,.003]])
E=np.array([[0,1,2,3]],np.int32);F=np.array([[0,1,2]],np.int32)
# exact plane distance = height * barycentric coordinate N3
n3=[]
for a,b in zip([.3561913862225449,.877978124396166,.0329863295731731],[.2146028712591517,.0406739585346113,.3223378901422757]):
    n3.extend([b,b,b,a])
for i in range(4):
    for j in range(4):
        if i!=j:n3.append(.2696723314583159 if i==3 else .6030056647916491 if j==3 else .0636610018750175)
n3+=3*[.25]
x=[.11270166537925831148,.5,.88729833462074168852]
legacy=[(1-a)*(1-b)*c for a in x for b in x for c in x]
worst=0.
for mode in range(8):
 for mask in (0,8):
    expected=np.array((legacy if mode&4 else n3) if mask else [.13819660112501051518]*3+[.58541019662496845446])*.003
    for packed,reference,threads in [(True,False,2),(False,False,2),(False,True,1)]:
        d,off,_=evaluate(X,E,F,np.array([mask],np.int32),True,threads,packed,reference,formulation=mode)
        err=np.max(abs(d.ravel()[:len(expected)]-expected));worst=max(worst,err)
        assert err<1e-12,(mode,mask,packed,reference,err)
print('PASS all 8 choices, packed/dense/reference exact wall distance; max absolute discrepancy',worst)
