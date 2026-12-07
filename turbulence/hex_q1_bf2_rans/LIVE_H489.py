#!/usr/bin/env python3
import sys,runpy
from pathlib import Path
R=Path(__file__).resolve().parent
if len(sys.argv)==1 or sys.argv[1].startswith('--'):
 runs=[p for p in (R/'results_h447').glob('H489_SUDO90_Y50_TAU_DEVELOPED_*') if (p/'CASE_AT_LAUNCH.case').is_file()]
 if not runs:raise SystemExit('No H489 runs yet.')
 sys.argv.insert(1,str(max(runs,key=lambda p:(p/'CASE_AT_LAUNCH.case').stat().st_mtime)))
runpy.run_path(str(R/'LIVE_H485.py'),run_name='__main__')
