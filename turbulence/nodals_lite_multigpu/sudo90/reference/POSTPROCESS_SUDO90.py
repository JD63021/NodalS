#!/usr/bin/env python3
"""Sudo 90 bend: sample native P1 vertex velocity, no BF3 reconstruction."""
import argparse, csv, re
from pathlib import Path
import numpy as np
import vtk
from vtk.util.numpy_support import numpy_to_vtk, vtk_to_numpy
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
P=Path(__file__).resolve().parent
D=.104; RC=.208; UB=8.7

def section(angle, downstream=0., upstream=0.):
    a=np.deg2rad(angle)
    t=np.array([np.cos(a),np.sin(a),0.]); e=np.array([np.sin(a),-np.cos(a),0.]); z=np.array([0.,0.,1.])
    c=np.array([RC*np.sin(a),RC*(1-np.cos(a)),0.])+D*(downstream-upstream)*t
    return c,t,e,z

def load(path):
    reader=vtk.vtkXMLUnstructuredGridReader(); reader.SetFileName(str(path)); reader.Update(); g=reader.GetOutput()
    if not g.GetNumberOfCells(): raise ValueError(f'Empty or unreadable VTU: {path}')
    name='velocity_Q1P1_vertex'
    if g.GetPointData().GetArray(name) is None: raise ValueError(f'Missing {name}; point arrays: {[g.GetPointData().GetArrayName(i) for i in range(g.GetPointData().GetNumberOfArrays())]}')
    return g

def sample(g,xyz):
    shape=xyz.shape[:-1]; pts=vtk.vtkPoints(); pts.SetData(numpy_to_vtk(np.ascontiguousarray(xyz.reshape(-1,3),dtype=np.float64),deep=True)); pd=vtk.vtkPolyData(); pd.SetPoints(pts)
    p=vtk.vtkProbeFilter(); p.SetInputData(pd); p.SetSourceData(g); p.Update(); out=p.GetOutput().GetPointData(); v=vtk_to_numpy(out.GetArray('velocity_Q1P1_vertex')).copy(); valid=vtk_to_numpy(out.GetArray('vtkValidPointMask')).astype(bool); v[~valid]=np.nan
    return v.reshape(*shape,3)

def line(g,ang,r,vertical=False,downstream=0.,upstream=0.):
    c,t,e,z=section(ang,downstream,upstream); v=sample(g,c+D*r[:,None]*(z if vertical else e)); return v@t/UB

def savecsv(path,header,rows):
    with path.open('w',newline='') as f:
        w=csv.writer(f); w.writerow(header); w.writerows(rows)

def main():
    p=argparse.ArgumentParser();p.add_argument('--run',type=Path,required=True);p.add_argument('--out',type=Path);p.add_argument('--resolution',type=int,default=151);a=p.parse_args()
    found={}
    for f in a.run.rglob('NODALS_SST_G2_CHECKPOINT_it*_flow.vtu'):
        m=re.fullmatch(r'NODALS_SST_G2_CHECKPOINT_it(\d+)_flow.vtu',f.name)
        if m and f.stat().st_size and (f.parent / f.name.replace('_flow.vtu','_sst.vtu')).is_file():
            # native VTUs use closing XML tag; skip a file still being written
            with f.open('rb') as h:
                h.seek(max(0,f.stat().st_size-512)); complete=b'</VTKFile>' in h.read()
            if complete: found[int(m.group(1))]=f
    if not found: raise SystemExit('No complete flow/SST checkpoint pairs found')
    latest=max(found); its=sorted({latest,*([300] if 300 in found else [])}); out=a.out or a.run/'postprocessing'/f'it{latest}';out.mkdir(parents=True,exist_ok=True)
    data=np.genfromtxt(P/'SUDO90_EXPERIMENT_PHI90.csv',delimiter=',',names=True); r=data['r_over_D']; exp=data['U_over_Ub']; xx=np.linspace(-.499,.499,401)
    fig,ax=plt.subplots(figsize=(8,5));ax.plot(r,exp,'ko',mfc='none',label='Sudo experiment (digitized)'); profiles={}; g=None
    print('SUDO90_POSTPROCESS: P1 vertex velocity only, no BF3 bubbles')
    for it in its:
        g=load(found[it]); print(f'ITERATION {it}: {found[it]}'); u=line(g,90,r); curve=line(g,90,xx); profiles[it]=u
        if not np.isfinite(u).all(): raise ValueError('Experimental sample(s) outside mesh; check coordinates')
        err=u-exp; print(f'  RMSE/Ub={np.sqrt(np.mean(err**2)):.5f}  MAE/Ub={np.mean(abs(err)):.5f}  max/Ub={np.max(abs(err)):.5f}  bias/Ub={np.mean(err):.5f}')
        savecsv(out/f'phi90_it{it}_comparison.csv',['r_over_D','experimental_U_over_Ub','NodalS_U_over_Ub','error_over_Ub'],zip(r,exp,u,err)); ax.plot(xx,curve,label=f'NodalS it {it}')
    if len(its)>1: print(f'  Iteration change RMSE/Ub={np.sqrt(np.mean((profiles[its[-1]]-profiles[its[0]])**2)):.5f}')
    ax.set(xlabel='r/D (inner −0.5 → outer +0.5)',ylabel='Streamwise velocity / Ub',title='Sudo 90° bend exit, Re = 60,000',xlim=(-.5,.5));ax.grid(alpha=.25);ax.legend();fig.tight_layout();fig.savefig(out/'sudo90_experiment_overlay.png',dpi=180);plt.close(fig)
    # Profile evolution and secondary velocities sampled using actual cells, not global interpolation.
    stations=[('upstream_1D',0,0,1),('phi0',0,0,0),('phi30',30,0,0),('phi60',60,0,0),('phi90',90,0,0),('downstream_1D',90,1,0),('downstream_2D',90,2,0),('downstream_5D',90,5,0),('downstream_10D',90,10,0)]
    q=np.linspace(-.5,.5,a.resolution); X,Y=np.meshgrid(q,q); mask=X**2+Y**2>=.25
    fig,axs=plt.subplots(3,3,figsize=(12,11),sharex=True,sharey=True); contour=None; symmetry=[]
    for ax,(label,ang,dn,up) in zip(axs.flat,stations):
        c,t,e,z=section(ang,dn,up); v=sample(g,c+D*(X[...,None]*e+Y[...,None]*z)); v[mask]=np.nan; w=v@t/UB; a1=v@e/UB; a2=v@z/UB
        contour=ax.contourf(X,Y,w,levels=np.linspace(0,1.5,31),extend='both'); ax.streamplot(q,q,np.ma.masked_invalid(a1),np.ma.masked_invalid(a2),color='k',density=.85,linewidth=.65,arrowsize=.65); ax.set_aspect('equal');ax.set_title(label); ax.set(xlim=(-.5,.5),ylim=(-.5,.5));
        hor=line(g,ang,xx,downstream=dn,upstream=up);ver=line(g,ang,xx,vertical=True,downstream=dn,upstream=up);savecsv(out/f'{label}_profiles.csv',['coordinate_over_D','horizontal_U_over_Ub','vertical_U_over_Ub'],zip(xx,hor,ver))
        # Reflection about the physical bend plane z=0. Axial and radial velocity
        # are even, transverse velocity is odd. Use a common interior disk to
        # avoid facet-dependent wall probe coverage.
        region=X**2+Y**2<=.45**2
        valid=region & np.isfinite(w) & np.isfinite(w[::-1]) & np.isfinite(a1) & np.isfinite(a1[::-1]) & np.isfinite(a2) & np.isfinite(a2[::-1])
        if np.any(valid):
            axial=np.sqrt(np.mean((w[valid]-w[::-1][valid])**2))
            secondary=np.sqrt(np.mean((a1[valid]-a1[::-1][valid])**2+(a2[valid]+a2[::-1][valid])**2))
        else: axial=secondary=np.nan
        symmetry.append((label,int(valid.sum()),int(region.sum()),axial,secondary))
        print(f'Z_MIRROR {label:18s} axial_RMS/Ub={axial:.6e} secondary_RMS/Ub={secondary:.6e} valid={valid.sum()}/{region.sum()}')
    savecsv(out/'z_mirror_symmetry.csv',['station','n_valid','n_requested','axial_mirror_RMS_over_Ub','secondary_mirror_RMS_over_Ub'],symmetry)
    fig.subplots_adjust(right=.86,wspace=.16,hspace=.24);cax=fig.add_axes([.89,.15,.022,.7]);fig.colorbar(contour,cax=cax,label='Streamwise U/Ub');fig.supxlabel('r/D (inner → outer)');fig.supylabel('z/D');fig.savefig(out/'sudo90_secondary_flow.png',dpi=180,bbox_inches='tight');plt.close(fig)
    print('OUTPUT:',out)
if __name__=='__main__':main()
