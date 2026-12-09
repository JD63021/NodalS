#!/usr/bin/env python3
"""Latest atomic DD6 VTU; same P1 cuts, Sudo/Kim references, historical comparisons."""
import argparse,csv,re,sys,os,subprocess
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import vtk
from vtk.util.numpy_support import vtk_to_numpy
ROOT=Path(__file__).resolve().parent; REF=Path.home()/'Downloads/NODALS_DD6_BLOCK/sudo90/reference';sys.path.insert(0,str(REF))
import POSTPROCESS_SUDO90 as post
import COMPARE_SUDO90 as ref
import SUDO90_FULL_PATH_SWIRL as fp
from REPLOT_SUDO90_ORIGINAL_EXPERIMENT import EX,OF

def complete(p):
    try:
        with p.open('rb') as f: f.seek(max(0,p.stat().st_size-1024));return b'</VTKFile>' in f.read()
    except OSError:return False

def load(p):
    r=vtk.vtkXMLUnstructuredGridReader();r.SetFileName(str(p));r.Update();g=vtk.vtkUnstructuredGrid();g.ShallowCopy(r.GetOutput());pd=g.GetPointData();a=pd.GetArray('velocity_Q1P1_vertex')
    if a is None:
        a=pd.GetArray('U_P1');assert a is not None,'Expected DD6 U_P1 or legacy velocity_Q1P1_vertex';b=a.NewInstance();b.ShallowCopy(a);b.SetName('velocity_Q1P1_vertex');pd.AddArray(b)
    assert g.GetNumberOfCells()>0 and pd.GetArray('velocity_Q1P1_vertex').GetNumberOfTuples()==g.GetNumberOfPoints();return g

def write(p,h,rows):
    with p.open('w',newline='') as f:w=csv.writer(f);w.writerow(h);w.writerows(rows)
def save(fig,out,name):
    fig.savefig(out/(name+'.png'),dpi=180,bbox_inches='tight');fig.savefig(out/(name+'.svg'),bbox_inches='tight');plt.close(fig)

def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--run',type=Path);ap.add_argument('--vtu',type=Path);ap.add_argument('--iteration',type=int);ap.add_argument('--no-open',action='store_true');ap.add_argument('--out',type=Path);ap.add_argument('--no-history',action='store_true');a=ap.parse_args()
    if a.vtu: path=a.vtu.resolve();assert complete(path);run=path.parent.parent;it=int(re.search(r'flow_(\d+)\.vtu',path.name)[1]) if re.search(r'flow_(\d+)\.vtu',path.name) else -1
    else:
        run=a.run.resolve() if a.run else next(iter(sorted((ROOT/'results').glob('sudo90_dd6_delaunay_y50_*'),key=lambda p:p.stat().st_mtime,reverse=True)),None)
        if run is None:raise SystemExit('No Sudo DD6 run found yet')
        hits=[(int(p.stem.split('_')[-1]),p) for p in (run/'vtu').glob('flow_*.vtu') if re.fullmatch(r'flow_\d+\.vtu',p.name) and complete(p)]
        hits=[(i,p) for i,p in hits if i>0 and (a.iteration is None or i==a.iteration)]
        if not hits:raise SystemExit('No complete positive-iteration VTU yet; run until next VTU output')
        it,path=max(hits)
    out=(a.out or run/'postprocessing'/f'it{it:06d}').resolve();out.mkdir(parents=True,exist_ok=True)
    grids=[('NodalS-lite S3 k-tau (1/7 inlet)',it,load(path),'C0',path)];missing=[]
    if not a.no_history:
        for label,folder,color in [
            ('Original DD6 two-GPU',Path.home()/'Downloads/NODALS_DD6_BLOCK/results/sudo90_dd6_delaunay_y50_20261209_102858_823419','C6'),
            ('Previous NodalS-lite AMG10',Path.home()/'Downloads/NODALS_SCALAR_S2_SERIAL/results/sudo90_amg10_20261209_170743_1567674','C7')]:
            previous=folder/'vtu'/f'flow_{it:06d}.vtu'
            if complete(previous):grids.append((label,it,load(previous),color,previous))
            else:missing.append(f'{label}: {previous} unavailable')
        specs=[('Previous k-tau (1/7 inlet)',1000,'20261202_113822_426073974','C1'),('Previous k-tau (mapped Y50)',800,'20261202_155633_498677500','C2'),('Previous k-tau (mapped Y150)',980,'20261202_142735_844076973','C4')]
        for label,j,suf,color in specs:
            d=Path.home()/'Downloads/NODALS_TAU_RE1M/results'/('SUDO90_MIRROR_Y50_TAU_'+suf);hits=[p for p in d.rglob(f'NODALS_SST_G2_CHECKPOINT_it{j}_flow.vtu') if complete(p)]
            if len(hits)==1:grids.append((label,j,load(hits[0]),color,hits[0]))
            else:missing.append(f'{label}: expected unique it{j} under {d}; found {len(hits)}')
        p=REF/'omega_it500.vtu'
        if complete(p):grids.append(('Previous k-omega (mapped inlet)',500,load(p),'C5',p))
        else:missing.append('Historical omega snapshot missing')
    print('LATEST',it,path,flush=True)
    for m in missing:print('OPTIONAL COMPARISON OMITTED:',m,flush=True)
    refs,meta=ref.read_refs(); stations=[('phi90_horizontal',False,0.)]+[(f'downstream_{d}D_vertical',True,float(d)) for d in (1,3,5,7,10)];xx=np.linspace(-.499,.499,401);metrics=[];rows=[]
    fig,axs=plt.subplots(2,3,figsize=(15,8),sharex=True,sharey=True)
    for ax,(st,vert,d) in zip(axs.flat,stations):
        c,t,e,z=post.section(90,d);axis=z if vert else e;ex=np.asarray(refs[st]['Sudo experiment']);r,eu=ex.T;ax.plot(r,eu,'ko-',mfc='none',ms=4,label='Sudo experiment');rows.extend((st,'Sudo experiment',x,y) for x,y in ex)
        for label,xy in refs[st].items():
            if 'OpenFOAM' not in label:continue
            xy=np.asarray(xy);ax.plot(*xy.T,'--',lw=1.4,label=label);v=ref.interpolate(r,xy);metrics.append((st,label,*ref.metrics(v,eu)));rows.extend((st,label,x,y) for x,y in xy)
        for label,j,g,color,p in grids:
            v=post.sample(g,c+post.D*r[:,None]*axis)@t/post.UB;dense=post.sample(g,c+post.D*xx[:,None]*axis)@t/post.UB;metrics.append((st,label,*ref.metrics(v,eu)));rows.extend((st,label,x,y) for x,y in zip(xx,dense));ax.plot(xx,dense,color=color,lw=1.8,label=label)
        ax.set(title='90° exit' if not vert else f'{d:g}D downstream',xlabel='z/D' if vert else 'r/D (inner to outer)',ylabel='U/Ub',xlim=(-.5,.5));ax.grid(alpha=.23)
    handles,labels=[],[]
    for ax in axs.flat:
        for h,l in zip(*ax.get_legend_handles_labels()):
            if l not in labels:handles.append(h);labels.append(l)
    fig.legend(handles,labels,loc='lower center',ncol=3,fontsize=8);fig.suptitle(f'Sudo bend axial profiles | NodalS-lite S3 it {it}');fig.tight_layout(rect=(0,.12,1,.95));save(fig,out,'axial_profiles_overlay')
    write(out/'profile_curves.csv',['station','curve','coordinate_over_D','U_over_Ub'],rows);write(out/'profile_metrics.csv',['station','curve','n_requested','n_valid','RMSE_over_Ub','MAE_over_Ub','max_abs_over_Ub','bias_over_Ub','within_10pct'],metrics)
    s=fp.stations();i0=np.flatnonzero(s==0).item();match=np.array([1.,2.,5.,10.]);dense=np.arange(1,12.01,.5);ex0=EX[EX[:,0]==0,1].item();exn=EX[:,1]/ex0;curves=[];rows=[];fits=[]
    def fit(x,y):
        if np.any(y<=0) or not np.all(np.isfinite(y)):return np.nan,np.nan,np.nan
        b,c=np.polyfit(x,np.log(y),1);return -b,np.exp(c),-float(x@np.log(y)/(x@x))
    def add(label,j,x,v,v0,color,source,areas=None,absolute=True):
        n=v/v0;ym=np.interp(match,x,n) if v0>0 else np.full(4,np.nan);b,c,ba=fit(match,ym);bd,cd,bad=fit(dense,np.interp(dense,x,n)) if x[-1]>=12 and v0>0 else (np.nan,)*3;rmse=np.sqrt(np.mean((ym-np.interp(match,EX[:,0],exn))**2));fits.append((label,j,v0 if absolute else '',b,c,ba,bd,cd,bad,rmse,np.interp(10,x,n),source));curves.append((label,x,v,n,b,c,color,absolute));rows.extend((label,j,z,y if absolute else '',yn,'' if areas is None else areas[i]) for i,(z,y,yn) in enumerate(zip(x,v,n)));print(f'{label}: I0={v0:.8g}' if absolute else f'{label}: I0 not available (normalized reference)',f'beta matched={b:.6g} dense={bd:.6g} RMSE={rmse:.6g}',flush=True)
    for label,j,g,color,p in grids:
        v,area=np.array([fp.integrate(g,x) for x in s]).T
        if v[i0]<=0: print('No positive exit secondary intensity; omit decay fit',label);continue
        add(label,j,s,v,v[i0],color,str(p),area)
    add('Sudo experiment','',EX[:,0],EX[:,1],ex0,'k','Sudo Fig9 digitized');add('Kim OpenFOAM RNG k-epsilon','',OF[:,0],OF[:,1],1.,'C3','Kim Fig17 normalized digitization (no absolute exit verified)',absolute=False)
    write(out/'intensity_curves.csv',['curve','iteration','s_over_D','Is','Is_over_Is0','area_over_nominal'],rows);write(out/'decay_fits.csv',['curve','iteration','Is0','beta_matched','C_matched','beta_anchored_matched','beta_dense_1_12D','C_dense','beta_anchored_dense','RMSE_vs_Sudo_normalized','I10_over_I0','source'],fits)
    for norm in (False,True):
        for decay in (False,True):
            fig,ax=plt.subplots(figsize=(11,6))
            for label,x,v,n,b,c,col,absolute in curves:
                if not norm and not absolute:continue
                ax.plot(x,n if norm else v,color=col,ls='--' if 'Kim' in label else '-',marker='o' if label=='Sudo experiment' else None,mfc='none',label=f'{label} (beta={b:.4f})',lw=1.7)
                if decay and np.isfinite(b):
                    xf=np.linspace(1,10,100);ax.plot(xf,c*np.exp(-b*xf)*(1 if norm else v[np.argmin(abs(x))]),':',color=col,lw=1)
            if not decay:ax.axvspan(-fp.BEND,0,color='gray',alpha=.12)
            ax.set(xlim=(0,12) if decay else (-5-fp.BEND,15),ylim=(0,None),xlabel='Centreline distance from bend exit, s/D',ylabel='Is / Is(0)' if norm else 'Is (absolute)',title=f'Sudo secondary-flow {"decay" if decay else "generation and decay"} | NodalS-lite S3 it {it}');ax.grid(alpha=.2);ax.legend(fontsize=8);fig.tight_layout();save(fig,out,('decay_' if decay else 'full_path_')+('normalized' if norm else 'absolute'))
    # Current run streamlines in the same sectional coordinate frame as archived postprocessor.
    g=grids[0][2];q=np.linspace(-.499,.499,81);X,Y=np.meshgrid(q,q);fig,axs=plt.subplots(2,3,figsize=(12,8),sharex=True,sharey=True);im=None
    for ax,(st,vert,d) in zip(axs.flat,stations):
        c,t,e,z=post.section(90,d);v=post.sample(g,c+post.D*(X[...,None]*e+Y[...,None]*z));v[X*X+Y*Y>=.25]=np.nan;im=ax.contourf(X,Y,v@t/post.UB,levels=np.linspace(0,1.5,31),extend='both');ax.streamplot(q,q,np.ma.masked_invalid(v@e/post.UB),np.ma.masked_invalid(v@z/post.UB),color='k',density=.8,linewidth=.6);ax.set(title='90° exit' if d==0 else f'{d:g}D',aspect='equal',xlabel='r/D',ylabel='z/D')
    fig.subplots_adjust(right=.87,hspace=.24);fig.colorbar(im,cax=fig.add_axes([.9,.16,.02,.68]),label='U/Ub');save(fig,out,'secondary_vortices')
    (out/'REFERENCE_NOTES.txt').write_text('P1 vertex only; no BF3 in comparison. Sudo (1998) Fig9 direct approximate absolute digitization; Kim (2014) Fig17 RNG k-epsilon normalized digitization. Axial OpenFOAM standard k-epsilon curves are distinct. No fabricated OpenFOAM exit profile or absolute RNG intensity. Fit common 1,2,5,10D; dense fit 1–12D where covered. Nominal Ub=8.7 for all.\n'+ '\n'.join(missing)+'\n')
    print('OUTPUT:',out,flush=True)
    if not a.no_open and (os.environ.get('DISPLAY') or os.environ.get('WAYLAND_DISPLAY')):
        for name in ('axial_profiles_overlay','full_path_absolute','full_path_normalized','decay_normalized','secondary_vortices'):subprocess.Popen(['xdg-open',str(out/(name+'.png'))],stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
if __name__=='__main__':main()
