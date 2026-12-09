#!/usr/bin/env python3
"""Full-path secondary intensity for the four selected short Sudo bend cases.
Uses actual P1 VTU fields and exact integration on triangulated planar cuts.
"""
import argparse, csv
from pathlib import Path
import numpy as np
import vtk
from vtk.util.numpy_support import vtk_to_numpy
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

D, RC, UB = .104, .208, 8.7
BEND = np.pi*RC/(2*D)
# Reuse the digitized reference values from the existing comparison postprocessor.
EX=np.array([[0,1],[.5,.80851],[1,.70435],[2,.58685],[5,.29965],[10,.12988]])
OF=np.array([[0,1],[.5,.82],[1,.64894],[2,.49291],[3,.39362],[4,.31915],[5,.24823],[6,.20567],[7,.16667],[8,.14362],[9,.12057],[10,.09752],[11,.08688],[12,.07624],[13,.06738],[14,.05674]])
DEFAULTS=[
 ('Global axial symmetry','SUDO90_MIRROR_Y50_DEVELOPED_20261126_091022',400,129600),
 ('Local symmetry-preserving split','SUDO90_HEX24_LOCAL_DEVELOPED_20261126_094735',400,129600),
 ('Alfeld split','SUDO90_ALFELD_DEVELOPED_20261126_100908',400,129600),
 ('Barycentric split','SUDO90_BARYCENTRIC_DEVELOPED_20261126_102254',600,129024)]

def section(s):
    # s: signed centreline distance / D, relative to the bend exit.
    if s < -BEND:
        return np.array([D*(s+BEND),0.,0.]), np.array([1.,0.,0.])
    if s < 0:
        phi=(s+BEND)*D/RC
        return RC*np.array([np.sin(phi),1-np.cos(phi),0.]), np.array([np.cos(phi),np.sin(phi),0.])
    return np.array([RC,RC+s*D,0.]), np.array([0.,1.,0.])

def integrate(g,s):
    c,t=section(s)
    plane=vtk.vtkPlane(); plane.SetOrigin(*c); plane.SetNormal(*t)
    cut=vtk.vtkCutter(); cut.SetInputData(g); cut.SetCutFunction(plane); cut.GenerateTrianglesOn(); cut.Update()
    tr=vtk.vtkTriangleFilter(); tr.SetInputConnection(cut.GetOutputPort()); tr.PassVertsOff(); tr.PassLinesOff(); tr.Update(); p=tr.GetOutput()
    if not p.GetNumberOfPolys(): raise ValueError(f'Empty cut: s/D={s:.8f}')
    pts=vtk_to_numpy(p.GetPoints().GetData()).astype(float)
    vel=vtk_to_numpy(p.GetPointData().GetArray('velocity_Q1P1_vertex')).astype(float)
    polys=p.GetPolys(); offsets=vtk_to_numpy(polys.GetOffsetsArray()); idx=vtk_to_numpy(polys.GetConnectivityArray())
    if not np.all(np.diff(offsets)==3): raise ValueError('Nontriangular cut')
    idx=idx.reshape(-1,3); q=pts[idx]
    areas=.5*np.linalg.norm(np.cross(q[:,1]-q[:,0],q[:,2]-q[:,0]),axis=1)
    w=(vel-np.outer(vel@t,t))/UB; u=w[idx]
    mean=(np.sum(u*u,axis=(1,2))+np.sum(np.sum(u,axis=1)**2,axis=1))/12
    area=areas.sum(); ratio=area/(np.pi*D*D/4)
    if not np.isfinite(mean).all() or not .85<ratio<1.02:
        raise ValueError(f'Invalid cut s/D={s:.8f}; area ratio={ratio:.6f}')
    return float(areas@mean/area),float(ratio)

def stations():
    # Cuts slightly inside physical boundaries avoid cutter ambiguity exactly on boundary faces.
    eps=1e-4
    up=np.linspace(-5,0,21)-BEND; up[0]+=eps
    bend=np.linspace(-BEND,0,19)[1:]
    down=np.linspace(0,15,61)[1:]; down[-1]-=eps
    return np.concatenate([up,bend,down])

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--downloads',type=Path,default=Path.home()/'Downloads')
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args(); a.out.mkdir(parents=True,exist_ok=True)
    s=stations(); i0=np.flatnonzero(s==0).item(); rows=[]; fits=[]; data=[]
    for name,run,it,n in DEFAULTS:
        root=a.downloads/run; paths=list(root.rglob(f'NODALS_SST_G2_CHECKPOINT_it{it}_flow.vtu'))
        paths=[f for f in paths if f.stat().st_size>0]
        if len(paths)!=1: raise RuntimeError(f'{name}: expected one nonempty checkpoint it={it} under {root}; found {paths}')
        f=paths[0]; r=vtk.vtkXMLUnstructuredGridReader(); r.SetFileName(str(f)); r.Update(); g=r.GetOutput()
        if g.GetNumberOfCells()!=n or g.GetPointData().GetArray('velocity_Q1P1_vertex') is None: raise ValueError(f'Invalid grid {f}')
        print(f'{name}: {n} cells, it={it}, {f}',flush=True)
        v,area=np.array([integrate(g,z) for z in s]).T
        if v[i0]<=0: raise ValueError('Nonpositive exit intensity')
        y=v/v[i0]
        # Match the previous 0.5D sampling grid for the reported coefficients.
        sm=np.arange(1,12.01,.5); ym=np.interp(sm,s,y); b,a0=np.polyfit(sm,np.log(ym),1); beta=-b; C=np.exp(a0)
        data.append((name,v,y,beta)); fits.append((name,it,n,v[i0],C,beta,area.min(),area.max(),str(f)))
        for z,iv,yn,ar in zip(s,v,y,area): rows.append((name,it,z,'upstream' if z<-BEND else 'bend' if z<0 else 'downstream',iv,yn,ar))
        print(f'  I_in={v[0]:.6e} I_exit={v[i0]:.6e} I_out={v[-1]:.6e} beta={beta:.5f} area ratio={area.min():.6f}..{area.max():.6f}',flush=True)
    for fn,header,rr in [('full_path_swirl.csv',['mesh','iteration','s_over_D_from_bend_exit','region','Is','Is_over_Is0','area_over_nominal'],rows),('full_path_fits.csv',['mesh','iteration','cells','Is0','C_free','beta_free','min_area_ratio','max_area_ratio','flow_vtu'],fits)]:
        with (a.out/fn).open('w',newline='') as h:
            w=csv.writer(h); w.writerow(header); w.writerows(rr)
    plt.rcParams.update({'font.size':11,'axes.spines.top':False,'axes.spines.right':False})
    for normalized in [False,True]:
        fig,ax=plt.subplots(figsize=(12,7),layout='constrained')
        ax.axvspan(-BEND,0,alpha=.09,color='gray',zorder=0)
        for name,v,y,beta in data: ax.plot(s,y if normalized else v,lw=2.2,label=f'{name} ($\\beta$={beta:.4f})')
        if normalized:
            ax.plot(*OF.T,'k--',lw=2,label='OpenFOAM RNG $k$–$\\varepsilon$ (digitized, downstream only)')
            ax.plot(*EX.T,'ko',ms=6,label='Sudo experiment (digitized, downstream only)')
        for z in [-BEND,0]: ax.axvline(z,color='.45',lw=1,ls=':')
        ax.set(xlim=(-5-BEND,15),ylim=(0,None),xlabel='Centreline distance from bend exit, $s/D$',ylabel=r'$I_s(s)/I_s(0)$' if normalized else r'$I_s(s)$ (absolute dimensionless intensity)',title='Secondary-flow generation and decay | Sudo 90° bend | Re = 60,000')
        ax.set_xticks([-5-BEND,-BEND,0,3,6,9,12,15],['−8.14','−3.14','0','3','6','9','12','15']); ax.grid(alpha=.22)
        for z,t in [(-BEND-2.5,'Upstream'),(-BEND/2,'90° bend'),(7.5,'Downstream')]: ax.text(z,.98,t,transform=ax.get_xaxis_transform(),ha='center',va='top',fontsize=10)
        ax.legend(loc='upper right',bbox_to_anchor=(1,.91),fontsize=9,frameon=True)
        fig.savefig(a.out/('full_path_normalized.png' if normalized else 'full_path_absolute.png'),dpi=300); plt.close(fig)
    print('OUTPUT:',a.out)
if __name__=='__main__': main()
