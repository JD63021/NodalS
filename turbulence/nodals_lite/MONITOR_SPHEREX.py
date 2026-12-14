import argparse,json
from pathlib import Path
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from MONITOR_T9 import draw,flow_history,plot_series
p=argparse.ArgumentParser();p.add_argument('case');p.add_argument('--run');a=p.parse_args();c=json.loads(Path(a.case).read_text());q=Path(c['output']);run=Path(a.run) if a.run else max(q.parent.glob(q.name+'_*'),key=lambda p:p.stat().st_mtime);fig,grid=plt.subplots(2,2,figsize=(12,8),layout='constrained');axes=list(grid.flat)
def update(_):
    draw(fig,axes,run);ax=axes[3];ax.clear();ax.set_title('Mean centroid y+');ax.set_xlabel('Outer iteration');ax.set_ylabel('y+');ax.axhline(30,ls=':',color='gray');
    for name in ('hot','cold'):plot_series(ax,flow_history(run,name),'it','yp',name,log=False)
    ax.grid(alpha=.3);ax.legend();fig.suptitle('Spherex | two independent SST regions\n'+run.name)
anim=FuncAnimation(fig,update,interval=2000,cache_frame_data=False);update(0);plt.show()
