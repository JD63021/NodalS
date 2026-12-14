import argparse,json
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('case');a=p.parse_args();c=json.loads(Path(a.case).read_text());q=Path(c['output']);runs=[r for r in q.parent.glob(q.name+'_*') if (r/'mesh_audit.json').is_file()];r=max(runs,key=lambda r:r.stat().st_mtime);print('Run:',r.resolve());print((r/'mesh_audit.json').read_text());
if (r/'result.json').is_file():print((r/'result.json').read_text());print('ParaView:',r/'spherex_flow.vtu')
else:
    for name in ('hot','cold'):
        for f in sorted(r.glob(name+'_flow_*/history.json')):
            h=json.loads(f.read_text());print(name,'latest:',{k:h[-1].get(k) for k in ('it','nonlinear_mom','nonlinear_cont','dp','yp','outlet_flux_error_pct')})
