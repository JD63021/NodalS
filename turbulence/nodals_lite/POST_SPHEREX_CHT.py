import json
from pathlib import Path
import sys
p=Path(sys.argv[1]) if len(sys.argv)>1 else max(Path('results').glob('spherex_T10B_thermal_*'),key=lambda r:r.name)
print('Run:',p)
if (p/'case.json').exists():print('Frozen iterations:',json.loads((p/'case.json').read_text())['flow_iterations'])
if (p/'thermal_history.json').exists():
    print('update  its   global rel     hot W       cold W      hot Tout     cold Tout     solid err%')
    for d in json.loads((p/'thermal_history.json').read_text()):print(f"{d['update']:6d} {d['its']:4d} {d['global_rel']:12.4e} {d['hot_W']:11.4f} {d['cold_W']:11.4f} {d['hot_Tout']:12.5f} {d['cold_Tout']:12.5f} {d['solid_energy_pct']:12.5f}")
if (p/'thermal_result.json').exists():
    d=json.loads((p/'thermal_result.json').read_text());d.pop('history',None);print(json.dumps(d,indent=2))
