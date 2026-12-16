#!/usr/bin/env python3
"""Native assembly + warm correction, either frozen validation or integrated SST loop.
The integration is an opt-in in-memory overlay on the unchanged A4 runner.
"""
import argparse, inspect, json, sys, time
from pathlib import Path
import numpy as np
from thermal_assembly_t8b import Thermal
ROOT=Path(__file__).resolve().parent

def frozen(c):
    flow=Path(c['flow_run']);fc=json.loads((flow/'case.json').read_text());cp=dict(np.load(flow/'checkpoint.npz'));m=dict(np.load(fc['mesh']));th=Thermal(c,fc,m,cp['X'],cp['E']);prefix=Path(c['output']);out=prefix.with_name(prefix.name+'_'+time.strftime('%Y%m%d_%H%M%S')+'_'+str(time.time_ns()%1000000));out.mkdir(parents=True);(out/'case.json').write_text(json.dumps(c,indent=2));hist=[];print('OUTPUT',out,flush=True)
    for i in range(1,int(c.get('frozen_updates',15))+1):
        d=th.step(cp['u'],cp['nut'],cp['adaptive_wall_states'][:,4],i,parity=i==1);hist.append(d);print_row(d)
        if d['thermal_global_rel']<float(c.get('outer_thermal_rtol',1e-4)) and max(abs(d[k]) for k in ('thermal_global_energy_pct','thermal_solid_energy_pct','thermal_fluid_energy_pct'))<float(c.get('energy_accept_pct',.1)):break
    (out/'history.json').write_text(json.dumps(hist,indent=2));return th.finish(out,d,bool(c.get('verify_lu',True)))

def print_row(d):
    print('THERMAL it={thermal_step} its={thermal_it} inner={thermal_inner_scaled_rel:.3e} global={thermal_global_rel:.3e} Nu={thermal_Nu:.5f} Tmax={thermal_Tmax_K:.5f} Tb={thermal_Tb_out_K:.5f} energy%={thermal_global_energy_pct:+.3e} solid%={thermal_solid_energy_pct:+.3e} asm={thermal_assembly_s:.4f}s solve={thermal_native_s:.4f}s'.format(**d),flush=True)

def overlay(runner):
    source=inspect.getsource(runner)
    def replace(old,new):
        nonlocal source
        if source.count(old)!=1:raise RuntimeError('A4 source differs from verified baseline; missing unique hook: '+old)
        source=source.replace(old,new,1)
    replace('    for step in range(1,steps+1):','    from thermal_assembly_t8b import Thermal\n    from run_cht_t8b import print_row\n    thermal = Thermal(cfg["thermal"],cfg,m,X,E)\n    for step in range(1,steps+1):')
    replace('        if host_lean:\n            del blocks,rhs,ws,rm,rc,w,uv,pv,y','        thermal_lagged_ut = w[mesh_order,4].copy()\n        if host_lean:\n            del blocks,rhs,ws,rm,rc,w,uv,pv,y')
    replace('        history.append(row);publish_history()', '''        # Updated velocity/nut, current wall state on diagnostics steps; otherwise one-step-lagged wall state.
        thermal_ut = latest_states[mesh_order,4] if latest_adaptive_step==step else thermal_lagged_ut
        thermal_row = thermal.step(x[:3*n].reshape(3,n).T,nut,thermal_ut,step,parity=(step==1))
        thermal_row['thermal_wall_state_lagged'] = bool(latest_adaptive_step!=step)
        row.update(thermal_row)
        if step==1 or step==steps or step%cfg.get('report_every',10)==0: print_row(thermal_row)
        history.append(row);publish_history()''')
    replace('if not fixed and step>=20 and max(change,kc,tc)<otol and (gtol is None or max(row[\'nonlinear_mom\'],row[\'nonlinear_cont\'])<=gtol):converged=True;break', '''if not fixed and step>=20 and max(change,kc,tc)<otol and (gtol is None or max(row['nonlinear_mom'],row['nonlinear_cont'])<=gtol) and row['thermal_global_rel']<cfg['thermal'].get('outer_thermal_rtol',1e-4) and max(abs(row[k]) for k in ('thermal_global_energy_pct','thermal_solid_energy_pct','thermal_fluid_energy_pct'))<cfg['thermal'].get('energy_accept_pct',.1):converged=True;break''')
    replace('    save_checkpoint(step);\n','    thermal_final=thermal.finish(out,thermal_row,bool(cfg["thermal"].get("verify_lu",True)))\n    d.update(thermal_final)\n    save_checkpoint(step);\n')
    replace('return 0 if fixed or converged else 3','return 0 if (fixed or converged) and thermal_final["thermal_pass"] else 3')
    exec(compile(source,runner.__file__+'[T8B overlay]','exec'),runner.__dict__)

def staggered(case):
    c=json.loads(Path(case).read_text());assert c['turbulence_model']=='ktau_sst' and c['wall_sampling']=='centroid','T8B initial scope: centroid k-tau SST';assert not c.get('restart_checkpoint'),'A4 fresh start only'
    sys.path.insert(0,str(ROOT/'wall_sst'))
    import run_a4_adaptive as runner
    overlay(runner)
    import run_wall_sst
    sys.argv=[str(ROOT/'wall_sst/run_wall_sst.py'),str(Path(case).resolve()),'--no-monitor'];run_wall_sst.main()

if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('case');a.add_argument('--frozen',action='store_true');args=a.parse_args()
    if args.frozen:raise SystemExit(0 if frozen(json.loads(Path(args.case).read_text()))['thermal_pass'] else 3)
    staggered(args.case)
