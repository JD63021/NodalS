from pathlib import Path
p=Path(__file__).resolve().parent/'run_general.py'
s=p.read_text();anchor='def run(cfg):\n';patch="    if cfg.get('flow_model') == 'laminar':\n        from run_laminar import run as run_laminar\n        return run_laminar(cfg)\n"
if patch in s:print('Laminar dispatch already installed')
else:
    if s.count(anchor)!=1:raise RuntimeError('Unexpected run_general.py; inspect before patching')
    s=s.replace(anchor,anchor+patch,1);compile(s,str(p),'exec');p.write_text(s);print('Added opt-in laminar dispatch; SST paths unchanged')
