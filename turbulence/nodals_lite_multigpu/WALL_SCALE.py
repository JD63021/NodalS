#!/usr/bin/env python3
"""Independent wall-distance scaling: same tagged mesh, fresh process per thread count."""
import argparse, hashlib, json, os, pathlib, resource, subprocess, sys, time
import numpy as np
from wall_distance import evaluate
from mesh_input import pipe_case,boundary
ROOT=pathlib.Path(__file__).resolve().parent
p=argparse.ArgumentParser();p.add_argument('--rings',nargs='+',type=int,default=[16,20,25]);p.add_argument('--threads',nargs='+',type=int,default=[1,4,8,16,32]);p.add_argument('--meshes',nargs='+');p.add_argument('--worker');p.add_argument('--nthreads',type=int,default=1);p.add_argument('--dense-reference',action='store_true');p.add_argument('--reference',action='store_true');a=p.parse_args()
if a.worker:
    with np.load(a.worker) as m:X=m['X'];E=m['E'];wf=m['wf'];mask=m['mask']
    d,off,info=evaluate(X,E,wf,mask,True,a.nthreads,not a.reference,a.reference)
    h=hashlib.sha256()
    if off is None:
        for i in range(0,len(E),65536):
            j=min(i+65536,len(E));valid=np.arange(27)[None,:]<np.where(mask[i:j,None]!=0,27,4);h.update(np.ascontiguousarray(d[i:j][valid]).view(np.uint8))
    else:h.update(d.view(np.uint8))
    info.update(tets=len(E),nodes=len(X),wall_faces=len(wf),wall_tets=int(np.count_nonzero(mask)),sha256=h.hexdigest(),peak_rss_MB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024/1e6)
    print(json.dumps(info));sys.exit(0)
os.chdir(ROOT);root=pathlib.Path('wall_scaling')/time.strftime('%Y%m%d_%H%M%S');root.mkdir(parents=True,exist_ok=False);allrows=[]
for nr,supplied in (enumerate(a.meshes,1) if a.meshes else [(r,None) for r in a.rings]):
    mesh=pathlib.Path(supplied).resolve() if supplied else root/f'mesh_r{nr}.npz'
    if not supplied:pipe_case(mesh,nr,5*nr,rotated=True)
    with np.load(mesh) as m:X=m['X'];E=m['E'].astype(np.int32);wf=m['wall_faces'].astype(np.int32)
    faces,owner,opp=boundary(E);key=lambda f:np.ascontiguousarray(np.sort(f,axis=1),dtype=np.int32).view(np.dtype([('a','i4'),('b','i4'),('c','i4')])).ravel()
    fk=key(faces);order=np.argsort(fk);w=key(wf);j=np.searchsorted(fk[order],w);assert np.all(j<len(fk)) and np.all(fk[order[j]]==w);ids=order[j];mask=np.zeros(len(E),np.int32);np.bitwise_or.at(mask,owner[ids],1<<opp[ids]);prepared=root/f'wall_r{nr}.npz';np.savez(prepared,X=X,E=E,wf=wf,mask=mask);del X,E,wf,faces,owner,opp,mask,fk,order,w,j,ids
    checks=[];base=None
    for threads,ref in ([(1,True)] if a.dense_reference else [])+[(t,False) for t in a.threads]:
        cmd=[sys.executable,str(ROOT/'WALL_SCALE.py'),'--worker',str(prepared),'--nthreads',str(threads)]+(['--reference'] if ref else [])
        d=json.loads(subprocess.check_output(cmd,text=True,env={**os.environ,'OPENBLAS_NUM_THREADS':'1','OMP_NUM_THREADS':'1'}));checks.append(d['sha256']);assert len(set(checks))==1,'wall distance changed with thread count/layout'
        if base is None:base=d['wall_distance_total_seconds']
        print(f"PASS tets={d['tets']} threads={d['wall_threads_actual']} layout={d['wall_distance_layout']} tree={d['wall_tree_seconds']:.4f}s query={d['wall_query_seconds']:.4f}s total={d['wall_distance_total_seconds']:.4f}s speedup={base/d['wall_distance_total_seconds']:.2f}x distance_MB={(d['wall_distance_value_bytes']+d['wall_distance_offset_bytes'])/1e6:.3f} RSS_MB={d['peak_rss_MB']:.2f}",flush=True);allrows.append(d);(root/'results.json').write_text(json.dumps(allrows,indent=2))
    prepared.unlink()
print('Wall scaling directory:',root)
