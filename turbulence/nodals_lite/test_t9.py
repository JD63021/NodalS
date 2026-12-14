import json,tempfile,sys,numpy as np
from mesh_t9 import make
from thermal_t9 import solve
from run_temperature_t3 import wall_geometry
c=json.load(open('cases/thermal_T9_double_pipe.case'));c.update(thermal_backend='cpu',save_vtu=False)
if '--small' in sys.argv:c.update(hot_nr=3,nz=10,cold_radial_cells=3)
if '--counter' in sys.argv:c['arrangement']='counterflow'
out=tempfile.mkdtemp();mh,mc,ms=make(c,out);fs=[]
for name,m in zip(('hot','cold'),(mh,mc)):
 p=c[name];U=p['Re']*p['nu']/float(m['diameter']);f=(.79*np.log(p['Re'])-1.64)**-2;ut=U*np.sqrt(f/8);r=np.linalg.norm(m['X'][:,:2],axis=1);d=np.minimum(r-r.min(),r.max()-r) if name=='cold' else r.max()-r;nut=.41*ut*d;fs.append(dict(u=m['initial_velocity'],nut=nut,ut=np.full(len(m['wall_faces']),ut)))
d=solve(c,(mh,mc,ms),fs,out);print(json.dumps({k:v for k,v in d.items() if k not in ['history','profiles']},indent=2));assert d['thermal_pass']
