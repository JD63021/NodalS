import numpy as np
from generalized_patches import Ports

X = np.array([[0.,0,0],[1,0,0],[0,1,0],[0,0,1]])
E = np.array([[0,1,2,3]])
F = np.array([[0,1,2],[0,1,3],[0,2,3],[1,2,3]])
owner = np.zeros(4, dtype=int)
tags = np.array([1,1,2,0])
m = dict(inlet_patch_a=F[:1], inlet_patch_b=F[1:2], outlet_patch_c=F[2:3], patch_w=F[3:], wall_faces=F[3:])
config = {'boundaries': {'a':{'type':'velocity_inlet','velocity':[1,1,1],'k':.2,'omega':20}, 'b':{'type':'velocity_inlet','velocity':[1,1,1],'k':.2,'omega':20}, 'c':{'type':'pressure_outlet'}, 'w':{'type':'wall_function'}}}
p = Ports(config,m,X,E,F,owner,tags)
v,k,t = p.inlet_values(np.zeros_like(X),.1,.1)
assert np.all(v == 1) and np.all(k == .2) and np.all(t == .05)
_,_,o = p.inlet_values(np.zeros_like(X),.1,.1,True)
assert np.all(o == 20)
d = p.diagnostics(v,np.full(4,2.),3.)
assert all(x['pressure_Pa']==6 for x in d.values())
assert d['a']['flow_m3_s']==-.5 and d['b']['flow_m3_s']==-.5 and d['c']['flow_m3_s']==-.5
assert d['c']['reverse_flow_m3_s']==.5
config['boundaries']['b']['k']=.3
try: p.inlet_values(np.zeros_like(X),.1,.1)
except ValueError as e: assert 'Conflicting' in str(e)
else: raise AssertionError('shared-node conflict accepted')
config['boundaries']['c']['pressure_Pa']=1
try: Ports(config,m,X,E,F,owner,tags)
except ValueError as e: assert 'zero natural' in str(e)
else: raise AssertionError('unsupported outlet condition accepted')
config['boundaries']['c']['pressure_Pa']=0
m['patch_w']=F[:1]
try: Ports(config,m,X,E,F,owner,tags)
except ValueError: pass
else: raise AssertionError('invalid patch accepted')
print('PASS: named patch partition, inlet k/omega/tau, physical pressure, signed port flux, backflow, conflicting inlet nodes, unsupported pressure and invalid patch rejection')
