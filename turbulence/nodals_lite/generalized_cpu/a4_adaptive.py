"""Host adaptive wall sampling with exact native state upload and auditable fallback."""
import ctypes as ct
from pathlib import Path
import numpy as np
from a1_reaction import geometry, LOCAL
P=ct.c_void_p
def ptr(a):return P(a.ctypes.data)
def contiguous(a,dtype):return np.ascontiguousarray(a,dtype=dtype)
def ensure_native_variant(backend):
    # The original run sets NODALS_BF3_MOMENTS before calling Native.
    # Compile exactly that arm, avoiding a change in assembly algorithm.
    import os,subprocess
    root=Path(__file__).resolve().parent
    arm=os.environ.get('NODALS_BF3_MOMENTS','stabilized')
    if arm not in ('full32','full32_direct','full32_wall_split') or backend!='gpu':raise RuntimeError('A4 adaptive supports the original full32 GPU variants; found '+str((arm,backend)))
    out=root/'build'/('librans_a4_adaptive_'+arm+'.so')
    src=root/'src_a4_adaptive';files=[p for p in src.rglob('*') if p.is_file()]+[p for p in (root/'vendor').rglob('*') if p.is_file()]+list((root.parent/'src').rglob('*.inc'))+list((root.parent/'vendor').rglob('*.inc'));fresh=out.exists() and out.stat().st_mtime>=max(p.stat().st_mtime for p in files)
    if not fresh:
        flags=['-DNODALS_BF3_LR','-DNODALS_BF3_STAB','-DNODALS_BF3_FULL32']
        if arm!='full32':flags+=['-DNODALS_SCALAR_DIRECT']
        if arm=='full32_wall_split':flags+=['-DNODALS_WALL_SPLIT']
        print('A4_ADAPTIVE building isolated GPU variant:',arm,flush=True)
        subprocess.run([os.environ.get('NVCC','nvcc'),'-std=c++17','-O3','-arch='+os.environ.get('CUDA_ARCH','sm_86'),'-x','cu','-shared','-Xcompiler=-fPIC','-I'+str(root.parent/'src'),'-I'+str(root.parent/'vendor/nodals_amg'),*flags,str(src/'rans_native.cpp'),'-o',str(out)],cwd=root,check=True)
    dll=ct.CDLL(str(out));assert dll.rans_is_cuda()==1 and dll.rans_a4_adaptive_set
    print('A4_ADAPTIVE native variant:',arm,flush=True)

class AdaptiveSampler:
    def __init__(self,c,X,E,wf,we,wo,phys,mask,native,m):
        self.c=c;self.X=contiguous(X,'f8');self.E=contiguous(E,'i4');self.mask=contiguous(mask,'i4');self.we=contiguous(we,'i4');self.wo=contiguous(wo,'i4');self.phys=contiguous(phys,'i4');self.native=native;self.lag=np.zeros(len(wf));self.low=float(c.get('adaptive_spalding_min_yplus',30));self.high=float(c.get('adaptive_spalding_max_yplus',300));self.target=float(c.get('adaptive_tau_yplus',300));self.maxdist=float(c.get('adaptive_ray_max_m',.025));self.threads=int(c.get('adaptive_threads',8));assert 0<self.low<self.high and self.target>=self.low and self.maxdist>0
        _,g,_,n,_,_=geometry(self.X[self.E]);self.g=contiguous(g,'f8');self.n=contiguous(n,'f8')
        keys=np.sort(self.E[:,LOCAL].reshape(-1,3),axis=1);order=np.lexsort(keys.T[::-1]);ks=keys[order];eq=np.all(ks[1:]==ks[:-1],axis=1);assert not np.any(eq[1:]&eq[:-1]);a=order[:-1][eq];b=order[1:][eq];adj=np.full(len(keys),-1,np.int32);adj[a]=b//4;adj[b]=a//4;self.adj=adj
        self.lookup=np.full(4*len(E),-1,np.int32);self.lookup[4*self.we+self.wo]=np.arange(len(wf),dtype=np.int32)
        # Align native face order with the mesh NPZ order used by independent postprocessor.
        key={tuple(row):j for j,row in enumerate(np.sort(wf,axis=1))};self.mesh_order=np.array([key[tuple(row)] for row in np.sort(m['wall_faces'],axis=1)])
        self.lib=ct.CDLL(str(Path(__file__).resolve().parent/'build/liba4_adaptive_sampler.so'));self.lib.a4_adaptive_sample.argtypes=[ct.c_int]+[P]*11+[ct.c_double,P]+[ct.c_double]*4+[ct.c_int,P,P];self.lib.a4_adaptive_sample.restype=ct.c_int
        self.set=native.lib.rans_a4_adaptive_set;self.set.argtypes=[ct.c_int,P,ct.c_int,P];self.set.restype=ct.c_int
        print('A4_ADAPTIVE ray geometry prepared',dict(faces=len(wf),physical=int(phys.sum()),spalding_yplus=[self.low,self.high],tau_target=self.target,max_distance_m=self.maxdist,threads=self.threads),flush=True)
    def compute(self,u,k,commit=False,upload=True):
        u=contiguous(u,'f8');k=contiguous(k,'f8');states=np.zeros((len(self.we),8));diag=np.zeros((len(self.we),9));lag=self.lag
        if self.lib.a4_adaptive_sample(len(self.we),*[ptr(a) for a in (self.X,self.E,self.g,self.n,self.adj,self.mask,self.we,self.wo,self.phys,u)],ptr(k),self.c['nu'],ptr(lag),self.low,self.high,self.target,self.maxdist,self.threads,ptr(states),ptr(diag)):
            raise RuntimeError('Adaptive wall sampler returned invalid state')
        if upload:
            code=self.set(len(self.lookup),ptr(self.lookup),len(states),ptr(states))
            if code:raise RuntimeError('Adaptive native state upload failed: '+str(code))
        if commit:self.lag=states[:,4].copy()
        return states,diag
    def report(self,diag,patch_ids,names,wa):
        ans={}
        for name,sel in [('all_physical',self.phys.astype(bool))]+[(name,(patch_ids==j)&self.phys.astype(bool)) for j,name in enumerate(names)]:
            if not sel.any():continue
            d=diag[sel];a=wa[sel];modes=lambda col:{str(i):int(np.count_nonzero(d[:,col]==i)) for i in range(5)};area_modes=lambda col:{str(i):float(100*a[d[:,col]==i].sum()/a.sum()) for i in range(5)};q=lambda v:np.quantile(v,[0,.25,.5,.75,1]).tolist()
            ans[name]=dict(faces=int(sel.sum()),spalding_modes=modes(0),tau_modes=modes(1),spalding_area_pct=area_modes(0),tau_area_pct=area_modes(1),spalding_low_yplus=q(d[:,5]),spalding_high_yplus=q(d[:,6]),tau_yplus=q(d[:,7]),centroid_yplus=q(d[:,8]),spalding_high_yplus_mean=float(np.average(d[:,6],weights=a)),tau_yplus_mean=float(np.average(d[:,7],weights=a)),spalding_inside_30_300_area_pct=float(100*a[(d[:,5]>=30)&(d[:,6]<=300)].sum()/a.sum()))
        return ans
