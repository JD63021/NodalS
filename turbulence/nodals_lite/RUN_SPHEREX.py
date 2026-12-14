#!/usr/bin/env python3
"""Mesh and run two independent centroid SST jobs using existing T9 launcher."""
import argparse,json,os,time
from pathlib import Path
import numpy as np
from SPHEREX_MESH import make

def latest(c):
    q=Path(c['output']);runs=[r for r in q.parent.glob(q.name+'_*') if all((r/(n+'.npz')).is_file() for n in ('hot','cold','solid')) and (r/'mesh_audit.json').is_file()]
    if not runs:raise RuntimeError('No completed mesh; run without --reuse-mesh')
    return max(runs,key=lambda r:(r/'mesh_audit.json').stat().st_mtime).resolve()

def vtu(out,meshes,flows):
    X=np.vstack([m['X'] for m in meshes]);off=np.cumsum([0]+[len(m['X']) for m in meshes]);E=np.vstack([m['E']+o for m,o in zip(meshes,off)]);reg=np.repeat([0,1,2],[len(m['E']) for m in meshes]);U=np.vstack([f['u'] for f in flows]+[np.zeros_like(meshes[2]['X'])]);p=np.concatenate([f['p'] for f in flows]+[np.zeros(len(meshes[2]['X']))]);nut=np.concatenate([f['nut'] for f in flows]+[np.zeros(len(meshes[2]['X']))])
    import xml.etree.ElementTree as ET
    root=ET.Element('VTKFile',type='UnstructuredGrid',version='0.1',byte_order='LittleEndian');piece=ET.SubElement(ET.SubElement(root,'UnstructuredGrid'),'Piece',NumberOfPoints=str(len(X)),NumberOfCells=str(len(E)))
    def add(parent,name,a,typ,components=1):
        el=ET.SubElement(parent,'DataArray',Name=name,type=typ,NumberOfComponents=str(components),format='ascii');el.text=' '.join(map(str,np.asarray(a).ravel()))
    add(ET.SubElement(piece,'Points'),'Points',X,'Float64',3);cells=ET.SubElement(piece,'Cells');add(cells,'connectivity',E,'Int64');add(cells,'offsets',4*np.arange(1,len(E)+1),'Int64');add(cells,'types',np.full(len(E),10),'UInt8');pd=ET.SubElement(piece,'PointData',Vectors='U');add(pd,'U',U,'Float64',3);add(pd,'U_magnitude',np.linalg.norm(U,axis=1),'Float64');add(pd,'p_kinematic',p,'Float64');add(pd,'nut',nut,'Float64');add(ET.SubElement(piece,'CellData'),'material_id',reg,'Int32');ET.ElementTree(root).write(out/'spherex_flow.vtu',encoding='utf-8',xml_declaration=True)

def main():
    p=argparse.ArgumentParser();p.add_argument('case');p.add_argument('--mesh-only',action='store_true');p.add_argument('--reuse-mesh',action='store_true',help='use most recent complete mesh, no mesh/property change');a=p.parse_args();c=json.loads(Path(a.case).read_text());out=Path(c['output']+'_'+time.strftime('%Y%m%d_%H%M%S')+'_'+str(os.getpid())).resolve();out.mkdir(parents=True);(out/'case.json').write_text(json.dumps(c,indent=2));print('OUTPUT',out,flush=True)
    if a.reuse_mesh:
        import shutil
        old=latest(c);prev=json.loads((old/'case.json').read_text());keys=('step_files','hmin_mm','hmax_mm','curvature_points')
        for key in keys:
            if prev[key]!=c[key]:raise ValueError('mesh setting changed: '+key)
        for name in ('hot','cold'):
            for key in ('Re','nu','inlet_port'):
                if prev[name][key]!=c[name][key]:raise ValueError('inlet setting changed; regenerate mesh: '+name+'.'+key)
        for name in ('hot.npz','cold.npz','solid.npz','spherex.msh','mesh_audit.json'):shutil.copy2(old/name,out/name)
        meshes=tuple(dict(np.load(out/(name+'.npz'))) for name in ('hot','cold','solid'))
    else:meshes=make(c,out)
    if a.mesh_only:return
    from run_t9 import setup,run_flows,flow_accept
    from thermal_t9 import load_flow
    cases=setup(c,out,meshes)
    if c.get('live_monitor',True) and (os.environ.get('DISPLAY') or os.environ.get('WAYLAND_DISPLAY')):
        import subprocess,sys
        with (out/'monitor.log').open('w') as log:subprocess.Popen([sys.executable,'MONITOR_SPHEREX.py',a.case,'--run',str(out)],stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
    paths=run_flows(c,out,cases);(out/'flow_runs.json').write_text(json.dumps([str(x) for x in paths],indent=2));fl=[load_flow(path,m) for path,m in zip(paths,meshes)];checks={k:flow_accept(c,f) for k,f in zip(('hot','cold'),fl)}
    results={}
    for name,path,f in zip(('hot','cold'),paths,fl):
        d=f['flow_result'];results[name]={**checks[name],**{k:d.get(k) for k in ('dp','yp','inlet_flux','outlet_flux','converged','steps','seconds','final_mom_rtol','final_cont_rtol')}}
    cp=[]
    for path in paths:
        with np.load(path/'checkpoint.npz') as d:cp.append({k:d[k] for k in ('u','p','nut')})
    vtu(out,meshes,cp);d=dict(stage='flow_only',flow=results,pass_flow=all(x['pass_flow'] for x in checks.values()),flow_runs=[str(x) for x in paths]);(out/'result.json').write_text(json.dumps(d,indent=2));print(json.dumps(d,indent=2));print('SPHEREX FLOW', 'PASS' if d['pass_flow'] else 'REVIEW',flush=True)
if __name__=='__main__':main()
