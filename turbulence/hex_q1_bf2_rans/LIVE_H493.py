#!/usr/bin/env python3
from pathlib import Path
import sys,runpy
root=Path(__file__).resolve().parent
if len(sys.argv)==1 or sys.argv[1]=='--save':
 runs=list((root/'results_h447').glob('H493_CHOI180_SUPG_SCHEDULE_*'))
 if not runs:raise SystemExit('No H493 run yet.')
 sys.argv.insert(1,str(max(runs,key=lambda p:p.stat().st_mtime)))
# Reuse validated monitor, overlay stage boundaries and scale labels in memory.
source=(root/'LIVE_H485.py').read_text()
needle=' fig.canvas.draw_idle()'
assert source.count(needle)==1
source=source.replace(needle,''' import configparser
 c=configparser.ConfigParser();c.read(run/'CASE_AT_LAUNCH.case')
 scales=[float(x) for x in c['pcd']['supg_tau_schedule'].split(',')]
 for ax in axs.ravel():
  for j in range(1,5):ax.axvline(j*25,color='.5',ls=':',lw=1)
  ax.set_xlim(0,125)
 for j,scale in enumerate(scales):axs[0,0].text((j+.5)*25,.98,f'{scale:g}',transform=axs[0,0].get_xaxis_transform(),ha='center',va='top',fontsize=8)
 fig.canvas.draw_idle()''')
exec(compile(source,str(root/'LIVE_H485.py'),'exec'),{'__file__':str(root/'LIVE_H485.py'),'__name__':'__main__'})
