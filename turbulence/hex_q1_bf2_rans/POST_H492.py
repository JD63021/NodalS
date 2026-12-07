#!/usr/bin/env python3
from pathlib import Path
import sys,subprocess,json,csv,re
root=Path(__file__).resolve().parent
runs=sorted((root/'results_h447').glob('H492_CHOI180_Y50_TAU_*'),key=lambda r:r.stat().st_mtime,reverse=True)
if len(sys.argv)>1 and not sys.argv[1].startswith('--'):run=Path(sys.argv.pop(1)).resolve()
else:
    for run in runs:
        if any(p.parent.name[3:].isdigit() and int(p.parent.name[3:])>0 for p in (run/'checkpoints').glob('it_*/FLOW_VERTEX.vtu')):break
    else:raise SystemExit('No H492 nonzero checkpoint.')
print('H492 RUN',run,flush=True)
if (run/'H492_STARTUP.json').exists():print('H492 WALL CLOCK', (run/'H492_STARTUP.json').read_text(),flush=True)
for line in (run/'run.log').read_text().splitlines():
    if line.startswith(('H492_SETUP ','H492_LEGACY','H44_COUPLED')):print(line)
print('--- Choi experiment overlay ---',flush=True)
subprocess.run([sys.executable,str(root/'POST_H491.py'),str(run),*sys.argv[1:]],check=True)
if (root/'H492_BASELINE.txt').exists():
    old=Path((root/'H492_BASELINE.txt').read_text().strip())
    for label,p in [('H491',old),('H492',run)]:
        if (p/'summary.json').exists():print(label,'SUMMARY',(p/'summary.json').read_text())
        log=p/'run.log'
        if log.exists():
            l=log.read_text().splitlines();first=next((x for x in l if x.startswith('H470_VOLUME ')),None);last=next((x for x in reversed(l) if x.startswith('H44_COUPLED ')),None)
            print(label,'FIRST VOLUME',first,'FINAL',last)
    print('H491 did not record first-outer wall clock; do not infer exact startup speedup from unlike timing windows.')
