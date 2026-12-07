#!/usr/bin/env python3
from pathlib import Path
import sys,runpy
r=Path(__file__).resolve().parent
if len(sys.argv)==1 or sys.argv[1]=='--save':
    runs=list((r/'results_h447').glob('H492_CHOI180_Y50_TAU_*'))
    if not runs:raise SystemExit('No H492 run yet.')
    sys.argv.insert(1,str(max(runs,key=lambda p:p.stat().st_mtime)))
runpy.run_path(str(r/'LIVE_H485.py'),run_name='__main__')
