"""Compare actual frozen G3 compact momentum predictor; no production solver changes."""
import argparse,ctypes as ct,inspect,json,pathlib,time,textwrap,contextlib,sys
import numpy as np
from scipy.sparse import csr_matrix
import native
from native import Native,Desc,ptr,arr,P,ROOT
from mesh_input import pipe_case
from run_general import run
from run_pipe import desc

def compare(A,b,x,diag,off,ids,cfg,args):
    assert A.shape[0]%3==0
    b=arr(b);x=arr(x);diag=arr(diag);off=arr(off,np.int32);ids=arr(ids,np.int32)
    n=A.shape[0]//3;assert n>=args.threads
    r0=np.linalg.norm(b-A@x);assert r0>0
    keep=[];ad=desc(A,keep);out=np.empty_like(x);msg=ct.create_string_buffer(1024)
    cpu=ct.CDLL(str(ROOT/'build/libmom_cpu.so'))
    gpu=ct.CDLL(str(ROOT/'build/libmom_gpu.so')) if args.backend=='gpu' else None
    methods=[('CPU color GS 1',cpu,0,1,1,cfg['momentum_damping']),('CPU color GS 16',cpu,0,args.threads,1,cfg['momentum_damping']),('CPU halo GS exchange 1',cpu,1,args.threads,1,cfg['momentum_damping']),(f'CPU halo GS exchange {args.sweeps}',cpu,1,args.threads,args.sweeps,cfg['momentum_damping'])]
    if gpu:methods += [('GPU color GS',gpu,0,1,1,cfg['momentum_damping']),('GPU weighted Jacobi',gpu,2,1,1,args.jacobi_omega)]
    results=[];ref=None
    for name,lib,mode,nt,ex,w in methods:
        fn=lib.momentum_bench;fn.argtypes=[Desc,P,ct.c_int,P,P,P,P,P]+[ct.c_int]*6+[ct.c_double,P,P,ct.c_int];fn.restype=ct.c_int
        stats=np.zeros(6);status=fn(ad,ptr(off),len(off)-1,ptr(ids),ptr(b),ptr(diag),ptr(x),ptr(out),mode,nt,args.threads,args.sweeps,ex,args.repeats,w,ptr(stats),msg,1024)
        if status:raise RuntimeError(msg.value.decode())
        rel=float(np.linalg.norm(b-A@out)/r0);assert np.isfinite(rel)
        if ref is None:ref=out.copy()
        diff=float(np.linalg.norm(out-ref)/max(np.linalg.norm(ref),1e-30))
        row=dict(method=name.replace('GS 16',f'GS {args.threads}'),threads=int(stats[5]),halo_nodes=int(stats[4]),setup_s=stats[0],median_s=stats[1],min_s=stats[2],vector_roundtrip_s=stats[3],residual_ratio=rel,relative_vs_serial_color=diff,unknown_MIUPS=A.shape[0]*args.sweeps/1e6/stats[1],log_reduction_per_s=-np.log(max(rel,1e-300))/stats[1]);results.append(row)
        print(f"{row['method']:28s} threads={row['threads']:2d} halo={row['halo_nodes']:7d} setup={stats[0]:.5f}s sweeps={stats[1]:.6f}s vec_io={stats[3]:.6f}s r/r0={rel:.5e} MIUPS={row['unknown_MIUPS']:.2f} log_red/s={row['log_reduction_per_s']:.2f} diff={diff:.3e}",file=sys.__stdout__,flush=True)
        if mode==0 and diff>1e-10:raise RuntimeError('colored GS differs from serial reference')
    return dict(nfree=n,velocity_unknowns=A.shape[0],nnz=A.nnz,colors=len(off)-1,sweeps=args.sweeps,results=results)

def main():
    p=argparse.ArgumentParser();p.add_argument('--backend',choices=['gpu','cpu'],default='gpu');p.add_argument('--rings',nargs='+',type=int,default=[8,16]);p.add_argument('--threads',type=int,default=16);p.add_argument('--sweeps',type=int,default=4);p.add_argument('--repeats',type=int,default=7);p.add_argument('--jacobi-omega',type=float,default=.7);args=p.parse_args()
    assert args.threads>0 and args.sweeps>0 and args.repeats>0
    root=ROOT/'momentum_scaling'/time.strftime('%Y%m%d_%H%M%S');root.mkdir(parents=True)
    # Insert read-only hook after production color construction; do not edit native.py.
    source=textwrap.dedent(inspect.getsource(Native.simple));marker='off,ids=self.color_cache;self.record("schur_and_bc_setup",t);t=time.perf_counter()'
    if source.count(marker)!=1:raise RuntimeError('This add-on requires M6G3 Native.simple')
    source=source.replace(marker,'off,ids=self.color_cache;self.record("schur_and_bc_setup",t);_momentum_hook(self,A,G,f,uf,u,p,diag,off,ids,cfg);t=time.perf_counter()')
    def hook(self,A,G,f,uf,u,p,diag,off,ids,cfg):
        self._mom_calls=getattr(self,'_mom_calls',0)+1
        if self._mom_calls!=2:return
        print(f'Frozen outer 2 predictor: tets={self.ne} free_velocity={A.shape[0]} nnz={A.nnz}',file=sys.__stdout__,flush=True)
        result=compare(A,f-G@p,u[uf],diag,off,ids,cfg,args);result['tets']=self.ne
        pathlib.Path(cfg['output']).mkdir(parents=True,exist_ok=True);(pathlib.Path(cfg['output'])/'momentum_bench.json').write_text(json.dumps(result,indent=2))
    native._momentum_hook=hook;exec(compile(source,'<benchmark hook>','exec'),native.__dict__);Native.simple=native.simple
    base=json.loads((ROOT/'cases/rotated_coupled_single_cycle_block.case').read_text())
    for r in args.rings:
        mesh=root/f'mesh_r{r}.npz';pipe_case(mesh,r,5*r,rotated=True)
        cfg=dict(base,mesh=str(mesh),output=str(root/f'r{r}'),backend=args.backend,momentum_mode='segregated',compact_segregated=True,optimized_quadrature=True,fast_interior=2,compact_walls=True,persistent_flow=False,host_lean=True,host_parallel=True,host_threads=args.threads,wall_threads=args.threads,packed_wall_distance=True,amg_backend='pmis' if args.backend=='gpu' else 'legacy',direct_schur=True,amg_smoother='jacobi',outer_maxiter=2,fixed_iterations=True,simple_maxiter=1,momentum_sweeps=args.sweeps,report_every=2,checkpoint_every=2)
        with (root/f'r{r}.log').open('w') as log, contextlib.redirect_stdout(log):
            status=run(cfg)
        assert status==0;print(f'PASS full 2-cycle SST r={r}; production timings include benchmark hook, do not use for scaling',flush=True)
    print('Benchmark directory:',root)
if __name__=='__main__':main()
