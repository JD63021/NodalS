"""Check the actual assembled mixed operator against a common outlet traction shift."""
import json
import numpy as np

def check_pressure_shift(blocks,uf,ports,cfg,out):
    A,B,D,G,C=blocks;one=np.ones(C.shape[1])
    expected=ports.pressure_rhs(float(cfg.get('density',1.)),unit=True)[uf]
    actual=(G@one)[uf];pc=C@one
    err=float(np.linalg.norm(actual-expected)/max(np.linalg.norm(expected),np.linalg.norm(actual),1e-30))
    cerr=float(np.linalg.norm(pc)/max(np.linalg.norm(abs(C)@one),1e-30))
    data=dict(momentum_relative=err,pspg_constant_relative=cerr,free_velocity_dofs=len(uf))
    (out/'pressure_shift_audit.json').write_text(json.dumps(data,indent=2))
    print('NATIVE_PRESSURE_SHIFT_AUDIT',data,flush=True)
    tol=float(cfg.get('pressure_shift_audit_tol',1e-4))
    if not np.isfinite([err,cerr]).all() or max(err,cerr)>tol:
        raise RuntimeError('Native pressure-shift identity failed; inspect pressure_shift_audit.json before using pressure outlet results')
