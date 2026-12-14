#!/usr/bin/env python3
import argparse,json
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('case');a=p.parse_args();c=json.loads(Path(a.case).read_text());prefix=Path(c['output']);runs=sorted((x for x in prefix.parent.glob(prefix.name+'_*') if (x/'history.json').exists()),key=lambda x:x.stat().st_mtime);assert runs,'No saved history';run=runs[-1];print('Run:',run);hist=json.loads((run/'history.json').read_text());print(' it   Tits   inner       Tglobal       Nu        Tmax K    Tb_out K   energy%    solid%    asm s    solve s     dP      mom      cont')
for r in hist:
    if 'thermal_step' not in r or (r['thermal_step'] not in (1,hist[-1].get('thermal_step')) and r['thermal_step']%10):continue
    print(f"{r['thermal_step']:4d} {r['thermal_it']:5d} {r['thermal_inner_scaled_rel']:10.3e} {r['thermal_global_rel']:10.3e} {r['thermal_Nu']:10.4f} {r['thermal_Tmax_K']:10.4f} {r['thermal_Tb_out_K']:10.4f} {r['thermal_global_energy_pct']:+10.3e} {r['thermal_solid_energy_pct']:+10.3e} {r['thermal_assembly_s']:8.4f} {r['thermal_native_s']:8.4f} {r.get('dp',float('nan')):9.3g} {r.get('nonlinear_mom',float('nan')):9.2e} {r.get('nonlinear_cont',float('nan')):9.2e}")
if (run/'thermal_result.json').exists():print(json.dumps(json.loads((run/'thermal_result.json').read_text()),indent=2))
else:print('No final thermal result yet; history shown above.')
