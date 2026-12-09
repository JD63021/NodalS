#!/usr/bin/env python3
"""Copy exact existing local mesh/partition inputs without overwriting anything."""
import argparse, shutil, json
from pathlib import Path
import numpy as np
p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--source',type=Path,default=Path.home()/'Downloads/NODALS_DD6_BLOCK')
a=p.parse_args(); root=Path(__file__).resolve().parent; src=a.source.expanduser().resolve()
if not src.is_dir(): p.error(f'Original DD6 directory not found: {src}')
def copy(rel):
    s=src/rel; d=root/rel
    if not s.is_file(): return False
    if d.exists(): print('KEEP',d); return True
    d.parent.mkdir(parents=True,exist_ok=True); shutil.copy2(s,d); print('COPIED',d); return True
for stem in ('sudo90_delaunay_y50','shellsphere_82k','shellsphere_1p7M','pipe50_re1m_y150'):
    for folder in ('meshes','partition'):
        for suffix in ('.npz','.json'):
            # Metadata may have been retained in source package; never overwrite.
            copy(Path(folder)/(stem+suffix))
# Copy additional mesh/partition names referenced by the local 1.7M case.
case=src/'cases/shellsphere_1p7M.case'
if case.is_file():
    c=json.loads(case.read_text()); c.update(restart_checkpoint=None, live_monitor=True)
    for key in ('mesh','partition'):
        if c.get(key):
            q=Path(c[key]); s=q if q.is_absolute() else src/q
            d=root/('meshes' if key=='mesh' else 'partition')/s.name
            if s.is_file() and not d.exists(): d.parent.mkdir(exist_ok=True); shutil.copy2(s,d)
            if d.exists(): c[key]=str(d.relative_to(root))
    d=root/'local_cases/shellsphere_1p7M.case'; d.parent.mkdir(exist_ok=True)
    if not d.exists(): d.write_text(json.dumps(c,indent=2)+'\n')
mesh=root/'meshes/sudo90_delaunay_y50.npz'; part=root/'partition/sudo90_delaunay_y50.npz'
if mesh.is_file() and part.is_file():
    with np.load(mesh) as m,np.load(part) as z:
        n=len(m['E']); counts=np.bincount(z['cell_partition'],minlength=2)
        if n!=455030 or len(m['X'])!=88302 or counts.tolist()!=[227515,227515]: raise SystemExit('Sudo mesh/partition differs from validated counts; inspect before claiming reproduction.')
        print('SUDO READY:',n,'cells;',counts.tolist(),'per rank')
else: print('Sudo mesh or partition missing; generate/import before running.')
