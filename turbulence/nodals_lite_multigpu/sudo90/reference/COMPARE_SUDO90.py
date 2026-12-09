#!/usr/bin/env python3
"""Compare one or more same-coordinate NodalS Sudo90 meshes to digitized references."""
import argparse,csv,re,sys,subprocess
from collections import defaultdict
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from POSTPROCESS_SUDO90 import load,line,savecsv,P

def complete(f):
    if not f.is_file() or f.stat().st_size==0: return False
    with f.open('rb') as h:
        h.seek(max(0,f.stat().st_size-1024)); return b'</VTKFile>' in h.read()

def checkpoint(path,it):
    if path.is_file():
        if not complete(path): raise ValueError(f'Incomplete VTU: {path}')
        m=re.search(r'it(\d+)_flow\.vtu$',path.name)
        n=int(m.group(1)) if m else None
        if it is not None and it!=n: raise ValueError(f'--iteration {it} conflicts with {path}')
        return n,path
    if not path.is_dir(): raise ValueError(f'No such run: {path}')
    found=[]
    for f in path.rglob('NODALS_SST_G2_CHECKPOINT_it*_flow.vtu'):
        m=re.fullmatch(r'NODALS_SST_G2_CHECKPOINT_it(\d+)_flow\.vtu',f.name)
        if not m: continue
        n=int(m.group(1))
        if it is not None and n!=it: continue
        if complete(f) and complete(f.with_name(f.name.replace('_flow.vtu','_sst.vtu'))): found.append((n,f))
    if not found: raise ValueError(f'No complete matching flow/SST checkpoint in {path}; requested iteration {it}')
    n=max(x[0] for x in found); same=[f for j,f in found if j==n]
    if len(same)!=1: raise ValueError(f'Ambiguous iteration {n} in {path}; pass a specific flow VTU')
    return n,same[0]

def read_refs():
    data=defaultdict(lambda:defaultdict(list)); meta={}
    for row in csv.DictReader((P/'external_profiles.csv').open()):
        station=row['station']; name=row['curve']; key=(station,name)
        data[station][name].append((float(row['coordinate_over_D']),float(row['U_over_Ub'])))
        meta[key]=(row['kind'],row['source_url'])
    for station,curves in data.items():
        for name,vals in curves.items():
            arr=np.array(sorted(vals)); assert np.all(np.diff(arr[:,0])>0)
            curves[name]=arr
    exp=np.genfromtxt(P/'SUDO90_EXPERIMENT_PHI90.csv',delimiter=',',names=True)
    data['phi90_horizontal']['Sudo experiment']=np.column_stack([exp['r_over_D'],exp['U_over_Ub']])
    meta[('phi90_horizontal','Sudo experiment')]=('digitized experiment',meta[('phi90_horizontal','Code_Saturne SST')][1])
    return data,meta

def interpolate(x,xy):
    return np.interp(x,xy[:,0],xy[:,1],left=np.nan,right=np.nan)

def metrics(u,ref):
    if not np.isfinite(u).all(): return (len(u),int(np.isfinite(u).sum()),np.nan,np.nan,np.nan,np.nan,np.nan)
    e=u-ref
    return len(u),len(u),np.sqrt(np.mean(e*e)),np.mean(abs(e)),np.max(abs(e)),np.mean(e),100*np.mean(abs(e)<=.1)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run',action='append',required=True,help='LABEL=/path/to/run or /path/to/flow.vtu; repeat for multiple meshes')
    p.add_argument('--iteration',type=int,help='optional exact checkpoint iteration for every run')
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--secondary',action='store_true',help='also execute original secondary-flow postprocessor for each run directory')
    p.add_argument('--resolution',type=int,default=151)
    a=p.parse_args(); out=a.out.expanduser().resolve(); out.mkdir(parents=True,exist_ok=True)
    refs,meta=read_refs(); entries=[]; labels=set(); xx=np.linspace(-.499,.499,401)
    for spec in a.run:
        if '=' in spec: name,path=spec.split('=',1)
        else: path=spec; name=Path(path).name
        if not name or name in labels: raise ValueError(f'Empty or duplicate label {name!r}')
        labels.add(name); path=Path(path).expanduser().resolve(); n,f=checkpoint(path,a.iteration)
        label=f'{name} (it {n})' if n is not None else name
        entries.append((label,path,n,f)); print(f'NODALS {label}: {f}')
    stations={'phi90_horizontal':(False,0.), **{f'downstream_{d}D_vertical':(True,float(d)) for d in (1,3,5,7,10)}}
    # Load one mesh at a time to avoid holding multiple meshes in memory.
    numerical=defaultdict(dict); full=defaultdict(dict); info=[]
    for name,path,n,f in entries:
        g=load(f); cells=g.GetNumberOfCells(); info.append((name,str(f),n,cells)); print(f'  cells={cells} field=velocity_Q1P1_vertex')
        for station,(vertical,dn) in stations.items():
            r=refs[station]['Sudo experiment'][:,0]
            u=line(g,90,r,vertical=vertical,downstream=dn); curve=line(g,90,xx,vertical=vertical,downstream=dn)
            numerical[station][name]=u; full[station][name]=curve
        del g
    rows=[]; colors=plt.rcParams['axes.prop_cycle'].by_key()['color']
    def draw(ax,station):
        experiment=refs[station]['Sudo experiment']; r,exp=experiment.T
        ax.plot(r,exp,'ko',mfc='none',ms=4,label='Sudo experiment (digitized)',zorder=6)
        table={'Sudo experiment':exp}
        for i,(name,xy) in enumerate(refs[station].items()):
            if name=='Sudo experiment': continue
            kind,url=meta[(station,name)]; vals=interpolate(r,xy); table[name]=vals
            ax.plot(*xy.T,ls='--',color=colors[i%len(colors)],lw=1.5,label=f'{name} (digitized)')
            rows.append((station,name,kind,*metrics(vals,exp),url))
        for i,(name,u) in enumerate(numerical[station].items()):
            table[name]=u
            ax.plot(xx,full[station][name],lw=2,color=colors[(i+5)%len(colors)],label=name)
            rows.append((station,name,'NodalS P1 vertex VTU',*metrics(u,exp),''))
        names=list(table)
        savecsv(out/f'{station}_comparison.csv',['coordinate_over_D',*names],zip(r,*(table[name] for name in names)))
        savecsv(out/f'{station}_nodals_dense.csv',['coordinate_over_D',*full[station]],zip(xx,*full[station].values()))
        ax.set(xlim=(-.5,.5),xlabel='z/D (transverse)' if stations[station][0] else 'r/D (inner −0.5 → outer +0.5)',ylabel='Streamwise U/Ub');ax.grid(alpha=.25)
    fig,ax=plt.subplots(figsize=(10,6));draw(ax,'phi90_horizontal');ax.set_title('Sudo 90° bend exit | Re = 60,000');ax.legend(fontsize=9);fig.tight_layout();fig.savefig(out/'sudo90_multisolver_phi90.png',dpi=180);plt.close(fig)
    fig,axs=plt.subplots(2,3,figsize=(14,8),sharex=True,sharey=True)
    for ax,station in zip(axs.flat,list(stations)[1:]):
        draw(ax,station);ax.set_title(station.replace('_vertical','').replace('_',' '))
    axs.flat[-1].axis('off'); handles,labels=axs.flat[0].get_legend_handles_labels();axs.flat[-1].legend(handles,labels,loc='center',fontsize=10);fig.suptitle('Sudo downstream transverse profiles | OpenFOAM (Kim et al. 2014)');fig.tight_layout();fig.savefig(out/'sudo90_multisolver_downstream_vertical.png',dpi=180);plt.close(fig)
    header=['station','curve','data_kind','n_reference','n_valid','rmse_over_Ub','mae_over_Ub','max_abs_over_Ub','bias_over_Ub','within_0p1Ub_percent','source_url']
    savecsv(out/'comparison_metrics.csv',header,rows);savecsv(out/'nodals_inputs.csv',['label','flow_vtu','iteration','mesh_cells'],info)
    print('\nAll metrics use common experimental sample locations within each station. No extrapolation; incomplete coverage yields NaN.')
    for station,name,kind,n,nvalid,rmse,mae,maximum,bias,hit,url in rows:
        print(f'{station:25s} {name:36s} N={nvalid:2d}/{n:2d} RMSE/Ub={rmse:.4f} MAE/Ub={mae:.4f} max/Ub={maximum:.4f} bias/Ub={bias:+.4f}')
    print('\nOUTPUT:',out)
    if a.secondary:
        for i,(name,path,n,f) in enumerate(entries):
            if not path.is_dir() or a.iteration is not None:
                print(f'SKIP secondary for {name}: original secondary plotter requires a run directory and selects latest checkpoint');continue
            subprocess.run([sys.executable,str(P/'POSTPROCESS_SUDO90.py'),'--run',str(path),'--resolution',str(a.resolution),'--out',str(out/f'secondary_run_{i+1}')],check=True)
if __name__=='__main__':main()
