import argparse,json,matplotlib.pyplot as plt
from POST_LAMINAR import latest
from matplotlib.animation import FuncAnimation

a=argparse.ArgumentParser();a.add_argument('case',nargs='?',default='cases/laminar_pipe50.case');c=a.parse_args()
fig,ax=plt.subplots(2,2,figsize=(11,7));fig.tight_layout(pad=3)
def draw(_):
    try:p=latest(c.case);h=json.loads((p/'history.json').read_text())
    except (FileNotFoundError,json.JSONDecodeError):return
    fig.suptitle(p.name);r=[v for v in h if 'dp_Pa' in v]
    for q in ax.flat:q.clear();q.grid(True,alpha=.3);q.set_xlabel('Outer iteration')
    for k in ('nonlinear_mom','nonlinear_cont'):ax[0,0].semilogy([v['it'] for v in h],[max(v[k],1e-30) for v in h],label=k)
    ax[0,0].legend();ax[0,0].set_title('Nonlinear residuals')
    for k in ('dp_error_pct','slope_error_pct'):ax[0,1].plot([v['it'] for v in r],[v[k] for v in r],label=k)
    ax[0,1].axhline(0,color='k',lw=.7);ax[0,1].legend();ax[0,1].set_title('Pressure errors (%)')
    ax[1,0].plot([v['it'] for v in r],[v['profile_L2_pct'] for v in r]);ax[1,0].set_title('Velocity profile L2 error (%)')
    ax[1,1].plot([v['it'] for v in r],[v['flux_error_pct'] for v in r]);ax[1,1].set_title('Flux imbalance (%)')
ani=FuncAnimation(fig,draw,interval=2000,cache_frame_data=False);plt.show()
