#!/usr/bin/env python3
"""Straight +Z pure-tet pipe observer. Native pressure/traction are kinematic."""
import argparse,csv,json,math,sys
from pathlib import Path
from tools.nodals_live_monitor import KEYVAL, _safe_float

def mesh_geometry(source):
    import numpy as np
    from tools.msh2_to_hxt1 import read_msh2
    pts,tets,tris,_=read_msh2(Path(source))
    def areas(f):
        p=pts[f]; return .5*np.linalg.norm(np.cross(p[:,1]-p[:,0],p[:,2]-p[:,0]),axis=1)
    ai,ao,aw=(areas(tris[k]) for k in (1,2,3))
    zin,zout=(float(np.average(pts[tris[k],2].mean(axis=1),weights=w)) for k,w in ((1,ai),(2,ao)))
    L=zout-zin; A=float(ai.sum()); W=float(aw.sum())
    if L<=0 or not np.isclose(A,ao.sum(),rtol=1e-9) or any(np.ptp(pts[tris[k].ravel(),2])>1e-9*L for k in (1,2)):
        raise ValueError('Pipe monitor requires a straight +Z constant-section pipe with planar ends')
    # Only boundary-adjacent tets; match the native boundary_p face weights.
    end_faces={tuple(sorted(map(int,f))):None for k in (1,2) for f in tris[k]}
    zc=pts[tets,2].mean(axis=1)
    for j in range(4):
        ix=[i for i in range(4) if i!=j]
        for c in np.flatnonzero(np.any(np.isclose(pts[tets[:,ix],2],zin,rtol=0,atol=1e-10*L),axis=1)|np.any(np.isclose(pts[tets[:,ix],2],zout,rtol=0,atol=1e-10*L),axis=1)):
            key=tuple(sorted(map(int,tets[c,ix])))
            if key in end_faces: end_faces[key]=float(zc[c])
    def mean_cell(k,w):
        return float(np.average([end_faces[tuple(sorted(map(int,f)))] for f in tris[k]],weights=w))
    zi,zo=mean_cell(1,ai),mean_cell(2,ao)
    if not zo>zi: raise ValueError('Invalid pressure sampling span')
    return dict(inletArea=A,wallArea=W,length=L,hydraulicDiameter=4*A*L/W,
                pressureSampleLength=zo-zi,inletPressureZ=zi,outletPressureZ=zo)

def moody(re):
    if re<=0: raise ValueError('Re must be positive')
    if re<4000: return None # no circular laminar reference for arbitrary polygon
    f=.02
    for _ in range(80): f=(-2*math.log10(2.51/(re*math.sqrt(f))))**-2
    return f

class PipeObserver:
    def __init__(self, settings, geometry, every, output, traction=True):
        self.u=float(settings['bulk']); self.nu=float(settings['nu']); self.g=geometry
        self.every=int(every); self.output=Path(output); self.final=int(settings['outer_iteration_limit']); self.div={}; self.pending=None; self.last=None; self.traction=traction
        self.fields=['it','wallModelDarcy','appliedDarcy','pressureDarcy','slopeDarcy','moodyDarcy','wallErrorPct','appliedErrorPct','pressureErrorPct','slopeErrorPct','pressureDrop','wallYPlusMean','divRMS','meanDivRMS','subcellDivRMS','fluxImbalanceRel','bulkActual','reHydraulic','hydraulicDiameter','pressureSampleLength','tractionCoverage']
        if min(self.u,self.nu,self.every,geometry['hydraulicDiameter'],geometry['pressureSampleLength'])<=0: raise ValueError('Invalid pipe observer settings')
        self.output.parent.mkdir(parents=True,exist_ok=True)
        with self.output.open('w',newline='') as f: csv.DictWriter(f,fieldnames=self.fields).writeheader()
    def flush(self):
        if self.pending is None:return None
        row=self.pending; self.pending=None; self.last=row['it']; ref=row['moodyDarcy']
        for val,err in [('wallModelDarcy','wallErrorPct'),('appliedDarcy','appliedErrorPct'),('pressureDarcy','pressureErrorPct'),('slopeDarcy','slopeErrorPct')]:
            x=row.get(val); row[err]=None if x is None or ref is None else 100*(x/ref-1)
        with self.output.open('a',newline='') as f: csv.DictWriter(f,fieldnames=self.fields).writerow(row)
        return 'NODALS_PIPE50_MOODY '+' '.join(f'{k}={x:.10g}' for k,x in row.items() if x is not None)+'\n'
    def consume(self,line):
        if not line.startswith(('NODALS_FULL_GRAD_DIV_AUDIT ','NODALS_SST_G2 ','NODALS_F2_TRACTION_AUDIT ')): return None
        v={k:_safe_float(x) for k,x in KEYVAL.findall(line)}
        if v.get('it') is None:return None
        i=int(v['it'])
        if line.startswith('NODALS_FULL_GRAD_DIV_AUDIT '):
            self.div={k:v.get(k) for k in ('divRMS','meanDivRMS','subcellDivRMS')}; self.div['it']=i; return None
        if line.startswith('NODALS_F2_TRACTION_AUDIT '):
            if self.pending is None or self.pending['it']!=i or ' zone=FULL ' not in line:return None
            a=v.get('area'); f=v.get('fEffective')
            if a is not None and f is not None:
                coverage=a/self.g['wallArea']; self.pending['tractionCoverage']=coverage
                # Do not silently represent a partial audit as a full wall force.
                if abs(coverage-1)<1e-6:self.pending['appliedDarcy']=f*coverage*(self.u/self.pending['bulkActual'])**2
            return self.flush()
        previous=self.flush()
        if i==self.last or (i!=1 and i%self.every and i!=self.final and v.get('converged')!=1): return previous
        if v.get('wallDarcy') is None or v.get('pressureDrop') is None:return previous
        q=v.get('inletFlux'); u=None if q is None else q/self.g['inletArea']
        if u is None or u<=0: raise ValueError('Positive native inletFlux required for hydraulic Darcy')
        dh=self.g['hydraulicDiameter']; le=self.g['pressureSampleLength']; re=u*dh/self.nu; dp=v['pressureDrop']
        row=dict(it=i,wallModelDarcy=v['wallDarcy']*(self.u/u)**2,pressureDarcy=2*dh*dp/(le*u*u),slopeDarcy=None if v.get('pressureSlope') is None else -2*dh*v['pressureSlope']/u**2,moodyDarcy=moody(re),pressureDrop=dp,wallYPlusMean=v.get('wallYPlusMean'),fluxImbalanceRel=v.get('fluxImbalanceRel'),bulkActual=u,reHydraulic=re,hydraulicDiameter=dh,pressureSampleLength=le)
        if self.div.get('it')==i: row.update({k:self.div[k] for k in ('divRMS','meanDivRMS','subcellDivRMS')})
        self.pending=row
        if not self.traction:return (previous or '')+(self.flush() or '')
        return previous

def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('run',type=Path); p.add_argument('--every',type=int,default=None); a=p.parse_args()
    inv=json.loads((a.run/'invocation.json').read_text()); cfg=inv.get('pipe_monitor',{}); geom=cfg.get('geometry') or mesh_geometry(inv['mesh_source']); corrected=cfg.get('axial_traction_corrected',False)
    obs=PipeObserver(inv['settings'],geom,a.every if a.every is not None else cfg.get('report_every',10),a.run/'pipe50_moody_reprocessed.csv',traction=corrected and inv.get('environment_overrides',{}).get('NODALS_F2_TRACTION_AUDIT')=='1')
    with (a.run/'terminal.log').open() as f:
        for line in f:
            report=obs.consume(line)
            if report: print(report,end='')
    report=obs.flush()
    if report:print(report,end='')
if __name__=='__main__':main()
