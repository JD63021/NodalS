#!/usr/bin/env python3
from pathlib import Path
import sys,runpy
r=Path(__file__).resolve().parent
if len(sys.argv)==1 or sys.argv[1].startswith('--'):
 runs=[p for p in (r/'results_h447').glob('H485_SUDO90_Y50_TAU_DEVELOPED_*') if any((q/'FLOW_VERTEX.vtu').is_file() and q.name[3:].isdigit() and int(q.name[3:])>0 for q in (p/'checkpoints').glob('it_*'))]
 if not runs:raise SystemExit('No completed developed-inlet bend checkpoint yet.')
 sys.argv.insert(1,str(max(runs,key=lambda p:p.stat().st_mtime)))
runpy.run_path(str(r/'POST_H485.py'),run_name='__main__')
