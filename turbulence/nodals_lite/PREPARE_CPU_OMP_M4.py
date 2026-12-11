#!/usr/bin/env python3
"""Import the actual validated GPU case/mesh; never regenerate the mesh."""
import argparse, json, hashlib
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parent
KIT=Path.home()/'Downloads/NODALS_PIPE50_INVARIANT'
DEFAULT=KIT/'cases/pipe50_structured_graded_centroid_re10m.case'
REFERENCE=KIT/'results/pipe50_structured_graded_centroid_re10m_20261211_110738_106502'

def resolve_mesh(raw, source, kit):
    p=Path(raw).expanduser()
    candidates=[p] if p.is_absolute() else [source.parent/p,source.parent.parent/p,kit/p,ROOT/p]
    for q in candidates:
        if q.is_file():return q.resolve()
    matches=sorted(set(q.resolve() for q in kit.rglob(p.name) if q.is_file() and 'results' not in q.relative_to(kit).parts))
    if len(matches)==1:return matches[0]
    raise SystemExit(f'Cannot resolve mesh {raw!r}; found {matches}. Edit source case to point at the original NPZ.')

def add_section_metadata(mesh, directory):
    """Derive exact planar triangular sections without changing any mesh DOF."""
    with np.load(mesh, allow_pickle=False) as m:
        needed={'section_nodes','section_tri','section_area','section_s'}
        if needed <= set(m.files):
            return mesh
        required={'X','E','wall_faces','inlet_faces','outlet_faces','initial_velocity','inlet_velocity','axis','diameter'}
        missing=required-set(m.files)
        if missing:raise SystemExit(f'Original NPZ lacks required geometry fields: {sorted(missing)}')
        X=np.asarray(m['X'],dtype=float); E=np.asarray(m['E']); axis=np.asarray(m['axis'],dtype=float).reshape(3)
        norm=np.linalg.norm(axis)
        if not np.isclose(norm,1.,rtol=1e-8,atol=1e-12):raise SystemExit(f'Expected unit pipe axis, norm={norm}')
        inlet=np.asarray(m['inlet_faces']);outlet=np.asarray(m['outlet_faces']);D=float(m['diameter'])
        z=X@axis; z-=np.mean(z[np.unique(inlet)])
        span=float(np.ptp(z)); tol=max(1e-11*max(span,D),128*np.finfo(float).eps*max(np.max(np.abs(X)),span,D))
        order=np.argsort(z,kind='stable'); cuts=np.r_[0,np.flatnonzero(np.diff(z[order])>tol)+1,len(X)]
        plane=np.empty(len(X),dtype=np.int32); zz=np.empty(len(cuts)-1)
        for j,(a,b) in enumerate(zip(cuts[:-1],cuts[1:])):
            ids=order[a:b];plane[ids]=j;zz[j]=np.mean(z[ids])
            if np.max(np.abs(z[ids]-zz[j]))>tol:raise SystemExit('Ambiguous axial plane grouping')
        if len(zz)<3 or not np.all(plane[inlet]==0) or not np.all(plane[outlet]==len(zz)-1):
            raise SystemExit('Expected structured axial planes with inlet/outlet at the ends')
        # Extract only actual tetrahedral faces lying in axial planes. Interior
        # faces are shared by two tets and are counted once, not twice.
        parts=[]
        for local in ((1,2,3),(0,2,3),(0,1,3),(0,1,2)):
            f=E[:,local]; p=plane[f]; mask=(p[:,0]==p[:,1])&(p[:,0]==p[:,2])
            parts.append(np.sort(f[mask],axis=1))
        F=np.unique(np.concatenate(parts,axis=0),axis=0)
        p=plane[F[:,0]]; ix=np.argsort(p,kind='stable'); F=F[ix];p=p[ix]
        bounds=np.searchsorted(p,np.arange(len(zz)+1));
        def areas(f):
            return np.linalg.norm(np.cross(X[f[:,1]]-X[f[:,0]],X[f[:,2]]-X[f[:,0]]),axis=1)/2
        def canonical(f):return np.unique(np.sort(f,axis=1),axis=0)
        if not np.array_equal(canonical(F[bounds[0]:bounds[1]]),canonical(inlet)) or not np.array_equal(canonical(F[bounds[-2]:bounds[-1]]),canonical(outlet)):
            raise SystemExit('Extracted end sections do not match original boundary triangles')
        refarea=np.sort(areas(inlet)); area0=float(refarea.sum()); count=len(refarea)
        if area0<=0 or np.any(refarea<=0):raise SystemExit('Invalid inlet triangle areas')
        # The existing solver expects one triangle table and one area vector.
        # Use a triangle-expanded node table: each row stores the actual three
        # global IDs of each triangle, ordered by area. This also supports
        # alternating connectivity/numbering of equal-area structured sections.
        rows=[]; positions=[]; skipped=[]; worst=0.
        for j in range(len(zz)):
            f=F[bounds[j]:bounds[j+1]]; a=areas(f); total=float(a.sum())
            if not np.isclose(total,area0,rtol=1e-9,atol=0):
                skipped.append(j);continue
            if len(f)!=count:raise SystemExit(f'Full section {j} has {len(f)} triangles, inlet has {count}; common diagnostic quadrature unsupported')
            k=np.argsort(a,kind='stable');a=a[k]
            if not np.allclose(a,refarea,rtol=1e-8,atol=1e-13*refarea.max()):
                raise SystemExit(f'Full section {j} has different triangle areas; common diagnostic quadrature unsupported')
            worst=max(worst,float(np.sum(np.abs(a-refarea))/area0));rows.append(f[k].reshape(-1));positions.append(zz[j]-zz[0])
        if len(rows)<3 or skipped and (0 in skipped or len(zz)-1 in skipped):raise SystemExit('Too few complete cross sections')
        s=np.asarray(positions); L=s[-1]
        if np.count_nonzero((s>=.4*L)&(s<=.8*L))<2:raise SystemExit('Too few complete sections for developed pressure slope')
        nodes=np.asarray(rows,dtype=np.int64); tri=np.arange(3*count,dtype=np.int64).reshape(-1,3)
        # Keep every original array exactly as stored, replacing only diagnostic metadata.
        data={k:m[k] for k in m.files if k not in needed}
        data.update(section_nodes=nodes,section_tri=tri,section_area=refarea,section_s=s)
    directory.mkdir(parents=True,exist_ok=True)
    dest=directory/(mesh.stem+'_m4_sections.npz');tmp=dest.with_suffix('.tmp.npz')
    np.savez(tmp,**data);tmp.replace(dest)
    print(f'Reconstructed {len(s)} actual cross sections, {count} triangles each, inlet area={area0:.12g}, max relative area-weight difference={worst:.3e}')
    if skipped:print(f'Skipped {len(skipped)} incomplete axial planes; full sections only are used for diagnostics')
    print('Original GPU mesh untouched:',mesh,'\nCPU diagnostic copy:',dest)
    return dest

def main():
    p=argparse.ArgumentParser();p.add_argument('--source-case',type=Path,default=DEFAULT);p.add_argument('--reference',type=Path,default=REFERENCE);p.add_argument('--output-case',type=Path,default=ROOT/'cases/cpu_omp_m4_pipe50_re10m.case');p.add_argument('--force',action='store_true');a=p.parse_args()
    src=a.source_case.expanduser().resolve();ref=a.reference.expanduser().resolve();dest=a.output_case.expanduser().resolve()
    if dest.exists() and not a.force:
        print('Existing editable case retained:',dest);return
    if not src.is_file():raise SystemExit(f'Missing validated source case: {src}\nUse --source-case /actual/path/to/graded-centroid.case')
    orig=json.loads(src.read_text());saved=ref/'case.json';source=src
    if saved.is_file():
        orig=json.loads(saved.read_text());source=saved
        print('Using resolved settings saved by GPU run:',saved)
    else:print('GPU result case.json not available; using editable GPU input case:',src)
    kit=src.parent.parent;original_mesh=resolve_mesh(orig['mesh'],source,kit)
    mesh=add_section_metadata(original_mesh,ROOT/'build/cpu_omp_m4/meshes')
    with np.load(mesh) as m:
        required={'X','E','wall_faces','inlet_faces','outlet_faces','initial_velocity','inlet_velocity','section_nodes','section_tri','section_area','section_s','axis','diameter'}
        if required-set(m.files):raise SystemExit(f'Original pipe NPZ lacks {sorted(required-set(m.files))}')
        X=m['X'];E=m['E'];F=m['inlet_faces'];ax=np.asarray(m['axis']).ravel();D=float(m['diameter']);s=m['section_s'];area=np.linalg.norm(np.cross(X[F[:,1]]-X[F[:,0]],X[F[:,2]]-X[F[:,0]]),axis=1)/2
        if 'inlet_speed' in orig:
            if 'inlet_direction' not in m:raise SystemExit('Source inlet_speed requires inlet_direction')
            ub=float(orig['inlet_speed'])*float(np.dot(np.asarray(m['inlet_direction']).ravel(),ax))
        else:ub=float(np.average(m['inlet_velocity'][F].mean(1)@ax,weights=area))
        Re=ub*D/float(orig['nu']);length=float(s[-1]-s[0]);nn,ne=len(X),len(E)
    if not np.isclose(Re,1e7,rtol=.02) or not np.isclose(length/D,50,rtol=.01) or ne!=583680:
        raise SystemExit(f'Not the expected validated Re10M mesh: Re={Re:g}, L/D={length/D:g}, tets={ne}. Check input.')
    required_form={'stabilization_metric':'invariant','stabilization_model':'bazilevs','wall_quadrature':'symmetric_degree6'}
    for k,v in required_form.items():
        if orig.get(k,v)!=v:raise SystemExit(f'GPU case has unexpected {k}={orig[k]!r}')
    if not orig.get('bf3',False):raise SystemExit('Expected BF3 enabled in reference')
    # This CPU route was tested in M3. Preserve all physical controls and nonlinear tolerances.
    cfg=dict(orig);cfg.update(required_form)
    cfg.update(mesh=str(mesh),output=str(ROOT/'results/cpu_omp_m4_pipe50_re10m'),backend='cpu',cpu_threads=32,
        host_parallel=True,host_threads=32,wall_threads=32,host_lean=True,packed_wall_distance=True,
        bf3_precision='full32',optimized_quadrature=True,fast_interior=2,scalar_reconstruction='direct',wall_profile='split',scalar_execution='split',nut_projection='dedicated',
        momentum_mode='coupled',compact_segregated=False,persistent_flow=False,compact_walls=True,
        amg_backend='legacy',amg_refresh='cached',schur_approximation='block_A',direct_schur=True,nodal_block_backend='native',
        pressure_cache_p1=True,pressure_cache_p2=True,g4b_backend='host',g4c_schur=False,g4c2=False,g4d1=False,
        audit_g4b=False,audit_g4c=False,audit_nodal_blocks=False,audit_g4d1=False,pressure_cache_audit=False,
        outer_maxiter=400,fixed_iterations=True,fixed_run_outputs=True,pipe50_diagnostics=True,report_every=10,checkpoint_every=100,archive_checkpoints=True,vtu_every=0)
    # Fresh run. Preserve original initial field, or original saved iteration-zero potential field if selected.
    cfg.pop('restart_checkpoint',None)
    if cfg.get('initialization')=='potential':
        cfg['potential_initial_file']=str(resolve_mesh(cfg['potential_initial_file'],source,kit))
    cfg['m4_reference_dir']=str(ref);cfg['m4_source_case']=str(source)
    cfg['m4_reference_recorded']={'iteration':400,'wall_friction_error_pct':-.021,'developed_moody_pct':-.616}
    with mesh.open('rb') as f:
        digest=hashlib.sha256()
        for chunk in iter(lambda:f.read(1<<20),b''):digest.update(chunk)
    cfg['m4_mesh_sha256']=digest.hexdigest()
    cfg['m4_original_mesh']=str(original_mesh)
    with original_mesh.open('rb') as f:
        original_digest=hashlib.sha256()
        for chunk in iter(lambda:f.read(1<<20),b''):original_digest.update(chunk)
    cfg['m4_original_mesh_sha256']=original_digest.hexdigest()
    cfg['m4_reference_physics']={k:cfg.get(k) for k in ('mesh','nu','inlet_speed','inlet_k','inlet_tau','bf3','graddiv','supg','pspg','stabilization_metric','stabilization_model','wall_quadrature')}
    dest.parent.mkdir(parents=True,exist_ok=True);dest.write_text(json.dumps(cfg,indent=2)+'\n')
    changed={k:{'gpu':orig.get(k),'cpu':cfg.get(k)} for k in sorted(set(orig)|set(cfg)) if orig.get(k)!=cfg.get(k)}
    dest.with_suffix('.changes.json').write_text(json.dumps(changed,indent=2)+'\n')
    print(f'M4 mesh: {mesh}\n{ne:,} tets, {nn:,} nodes, Re={Re:.8g}, L/D={length/D:.8g}\nEditable CPU case: {dest}\nGPU-to-CPU changes: {dest.with_suffix(".changes.json")}')
    print('Preserved original controls:',{k:cfg.get(k) for k in ('nu','inlet_k','inlet_tau','graddiv','supg','pspg','momentum_sweeps','momentum_damping','relaxation','flow_relaxation','pressure_relaxation','pressure_rtol','scalar_rtol','simple_maxiter')})
if __name__=='__main__':main()
