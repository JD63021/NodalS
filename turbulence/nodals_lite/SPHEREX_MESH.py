#!/usr/bin/env python3
"""Conforming OCC fragment mesh, independent SST meshes, exact interface correspondence."""
import argparse,json,time
from pathlib import Path
import numpy as np
from scipy.sparse import coo_matrix,diags
from scipy.sparse.linalg import cg
LOCAL=np.array([[1,2,3],[0,2,3],[0,1,3],[0,1,2]])
PORTS={'hot':{'side':(1,92.7),'axial':(2,73.3)},'cold':{'side':(0,-46.),'axial':(2,-77.3)}}

def geometry(X,E):
    J=(X[E[:,1:]]-X[E[:,:1]]).transpose(0,2,1);det=np.linalg.det(J)
    if np.any(det<=0):raise ValueError('nonpositive tet determinant')
    inv=np.linalg.inv(J);g=np.concatenate((-inv.sum(axis=1)[:,None,:],inv),axis=1)
    return g,det/6

def orient(X,E):
    E=E.copy();J=(X[E[:,1:]]-X[E[:,:1]]).transpose(0,2,1);d=np.linalg.det(J);neg=d<0;E[neg,1:3]=E[neg,1:3][:,::-1]
    if np.any(d==0):raise ValueError('degenerate tet')
    return E.astype(np.int32)

def faces(E):
    f,k=np.unique(np.sort(E[:,LOCAL].reshape(-1,3),axis=1),axis=0,return_counts=True)
    if np.any(k>2):raise ValueError('nonmanifold tetrahedral face')
    return f[k==1]

def area(X,F):return np.linalg.norm(np.cross(X[F[:,1]]-X[F[:,0]],X[F[:,2]]-X[F[:,0]]),axis=1)/2

def potential(X,E,I,O,direction,U):
    # Unit inlet speed potential, then scale; exact integrated Neumann balance.
    n=len(X);g,V=geometry(X,E);K=V[:,None,None]*np.einsum('eia,eja->eij',g,g);r=np.repeat(E,4,axis=1).ravel();c=np.tile(E,(1,4)).ravel();A=coo_matrix((K.ravel(),(r,c)),shape=(n,n)).tocsr();del K,r,c
    ai,ao=area(X,I),area(X,O);Q=U*ai.sum();b=np.zeros(n);np.add.at(b,I.ravel(),np.repeat(-U*ai/3,3));np.add.at(b,O.ravel(),np.repeat(Q/ao.sum()*ao/3,3));free=np.arange(1,n);M=A[free][:,free].tocsr();rhs=b[free]
    pre=diags(1/M.diagonal());method='Jacobi'
    try:
        import pyamg
        pre=pyamg.smoothed_aggregation_solver(M).aspreconditioner();method='AMG'
    except ImportError:pass
    try:v,info=cg(M,rhs,M=pre,rtol=1e-8,atol=0.,maxiter=4000)
    except TypeError:v,info=cg(M,rhs,M=pre,tol=1e-8,maxiter=4000)
    rel=float(np.linalg.norm(M@v-rhs)/max(np.linalg.norm(rhs),1e-300));print('POTENTIAL',method,'info',info,'residual',rel,flush=True)
    if info or rel>1e-6:raise RuntimeError('potential initialization did not converge')
    phi=np.r_[0.,v];ue=np.einsum('ei,eia->ea',phi[E],g);mass=np.bincount(E.ravel(),weights=np.repeat(V/4,4),minlength=n);u=np.column_stack([np.bincount(E.ravel(),weights=np.repeat(V*ue[:,j]/4,4),minlength=n)/mass for j in range(3)])
    bc=np.zeros_like(u);nodes=np.unique(I);bc[nodes]=U*direction;u[nodes]=bc[nodes]
    return u,bc,rel

def quality(X,E):
    vals=[];vol=0.
    for start in range(0,len(E),100000):
        e=E[start:start+100000];xx=X[e];d=np.linalg.det((xx[:,1:]-xx[:,:1]).transpose(0,2,1));V=d/6;vol+=V.sum();s=sum(np.sum((xx[:,i]-xx[:,j])**2,axis=1) for i in range(4) for j in range(i+1,4));vals.append(12*(3*V)**(2/3)/s)
    q=np.concatenate(vals);return dict(tets=len(E),nodes=len(X),volume_mm3=float(vol*1e9),mean_ratio_min=float(q.min()),mean_ratio_p01=float(np.quantile(q,.01)),mean_ratio_p05=float(np.quantile(q,.05)),mean_ratio_below_001=int(np.sum(q<.01)))

def make(c,out):
    import gmsh
    out=Path(out);out.mkdir(parents=True,exist_ok=True);gmsh.initialize()
    try:
        gmsh.model.add('spherex');gmsh.option.setNumber('General.NumThreads',int(c['gmsh_threads']));occ=gmsh.model.occ
        names=('hot','cold','solid');orig=[];vol0={}
        for name in names:
            file=Path(c['step_files'][name]).expanduser().resolve();print('IMPORT',name,file,flush=True);v=[t for t in occ.importShapes(str(file),highestDimOnly=True) if t[0]==3]
            if len(v)!=1:raise ValueError('expected one original CAD solid for '+name)
            orig.append(v[0]);vol0[name]=occ.getMass(*v[0])
        _,mapping=occ.fragment(orig[:2],orig[2:]);occ.synchronize()
        if len(mapping)!=3:raise ValueError('unexpected OCC provenance map')
        regions={name:sorted({tag for dim,tag in mp if dim==3}) for name,mp in zip(names,mapping)}
        if any(not v for v in regions.values()):raise ValueError('lost region in fragment')
        flat=sum(regions.values(),[])
        if len(flat)!=len(set(flat)) or set(flat)!={tag for dim,tag in gmsh.model.getEntities(3)}:raise ValueError('positive-volume overlap or unclassified fragment; inspect CAD')
        for name in names:
            v=sum(occ.getMass(3,t) for t in regions[name]);err=abs(v-vol0[name])/vol0[name];print('FRAGMENT',name,regions[name],'volume_mm3',v,'relative volume change',err,flush=True)
            if err>1e-5:raise ValueError('fragment volume changed '+name)
        if not 1e5<sum(vol0.values())<1e7:raise ValueError('unexpected STEP length units: expected mm')
        incid={}
        for name,vols in regions.items():
            for tag in vols:
                for dim,s in gmsh.model.getBoundary([(3,tag)],combined=False,oriented=False):incid.setdefault(s,[]).append(name)
        if any(len(a)>2 for a in incid.values()):raise ValueError('nonmanifold CAD surface')
        tags={}
        for name in ('hot','cold'):
            ports={p:[] for p in PORTS[name]};iface=[]
            for s,a in incid.items():
                if name not in a:continue
                if len(a)==2 and a[0]==a[1]:continue
                if sorted(a)==sorted([name,'solid']):iface.append(s);continue
                if a!=[name]:raise ValueError('direct fluid-fluid contact or unexpected adjacency')
                bb=gmsh.model.getBoundingBox(2,s);matches=[p for p,(ax,val) in PORTS[name].items() if max(abs(bb[ax]-val),abs(bb[ax+3]-val))<1e-3]
                if len(matches)!=1:raise ValueError('unclassified fluid boundary surface '+str((name,s,bb)))
                ports[matches[0]].append(s)
            if not iface or any(not v for v in ports.values()):raise ValueError('missing interface or port '+name)
            ip=c[name]['inlet_port'];op='axial' if ip=='side' else 'side'
            if ip not in ports:raise ValueError('invalid inlet_port')
            tags[name]={'inlet':ports[ip],'outlet':ports[op],'wall':iface};print('CAD SURFACES',name,{k:len(v) for k,v in tags[name].items()},flush=True)
        exterior=[s for s,a in incid.items() if a==['solid']];tags['solid']={'exterior':exterior}
        for name,vols in regions.items():p=gmsh.model.addPhysicalGroup(3,vols);gmsh.model.setPhysicalName(3,p,name)
        for name,d in tags.items():
            for label,ss in d.items():
                if ss:p=gmsh.model.addPhysicalGroup(2,ss);gmsh.model.setPhysicalName(2,p,name+'_'+label)
        for key,val in [('Mesh.MeshSizeMin',c['hmin_mm']),('Mesh.MeshSizeMax',c['hmax_mm']),('Mesh.MeshSizeFromCurvature',c['curvature_points']),('Mesh.MeshSizeExtendFromBoundary',1),('Mesh.Algorithm3D',1),('Mesh.ElementOrder',1),('Mesh.Optimize',1),('Mesh.MshFileVersion',4.1)]:gmsh.option.setNumber(key,float(val))
        gmsh.model.mesh.setSize(gmsh.model.getEntities(0),float(c['hmax_mm']));print('GENERATE CONFORMING MESH',flush=True);gmsh.model.mesh.generate(3);gmsh.write(str(out/'spherex.msh'))
        nt,xyz,_=gmsh.model.mesh.getNodes();order=np.argsort(nt);nt=np.asarray(nt)[order];X=np.asarray(xyz).reshape(-1,3)[order]*.001
        def cells(dim,ss,typ,n):
            parts=[]
            for s in ss:
                types,_,data=gmsh.model.mesh.getElements(dim,s)
                for t,a in zip(types,data):
                    if t!=typ:raise ValueError('unexpected element type '+str(t))
                    ids=np.searchsorted(nt,a);assert np.array_equal(nt[ids],a);parts.append(ids.reshape(-1,n))
            if not parts:raise ValueError('empty element selection')
            return np.vstack(parts)
        meshes={};audit={};global_parts={}
        for name in names:
            e=cells(3,regions[name],4,4);nodes=np.unique(e);x=X[nodes];E=orient(x,np.searchsorted(nodes,e));m=dict(X=x,E=E,global_node_tags=nt[nodes]);global_parts[name]=(nodes,m);audit[name]=quality(x,E)
            if name!='solid':
                allf=[]
                for label,ss in tags[name].items():
                    F=cells(2,ss,2,3);f=np.searchsorted(nodes,F);assert np.array_equal(nodes[f],F);m[label+'_faces']=f.astype(np.int32);allf.append(f)
                boundary=faces(E);tagged=np.vstack(allf);tagged=np.sort(tagged,axis=1);uniq=np.unique(tagged,axis=0)
                if len(uniq)!=len(tagged) or not np.array_equal(uniq,boundary):raise ValueError('fluid exterior boundary tags incomplete '+name)
                I,O=m['inlet_faces'],m['outlet_faces'];p=c[name];ax,val=PORTS[name][p['inlet_port']];direction=np.zeros(3);direction[ax]=-np.sign(val);Ai=area(x,I).sum();Ao=area(x,O).sum();D=np.sqrt(4*Ai/np.pi);U=p['Re']*p['nu']/D
                m.update(diameter=D,inlet_direction=direction,axis=direction);audit[name].update(inlet_area_mm2=float(Ai*1e6),outlet_area_mm2=float(Ao*1e6),inlet_D_m=float(D),inlet_U_m_s=float(U))
                # initialized below, after mesh audit and interface matching
            meshes[name]=m
        sn,sm=global_parts['solid'];sf=faces(sm['E']);skeys={tuple(sorted(sn[f])) for f in sf};used=set()
        for name in ('hot','cold'):
            nodes,m=global_parts[name];g=nodes[m['wall_faces']];keys=[tuple(sorted(f)) for f in g]
            if len(set(keys))!=len(keys) or not set(keys)<=skeys or set(keys)&used:raise ValueError('nonconforming/duplicate fluid-solid interface '+name)
            used.update(keys);sw=np.searchsorted(sn,g);assert np.array_equal(sn[sw],g);assert np.array_equal(sm['X'][sw],m['X'][m['wall_faces']]);sm[name+'_wall_ids']=np.arange(len(g),dtype=np.int32);sm[name+'_solid_faces']=sw.astype(np.int32);audit[name]['interface_triangles']=len(g);audit[name]['interface_area_m2']=float(area(m['X'],m['wall_faces']).sum())
        ext=cells(2,exterior,2,3);extkeys={tuple(sorted(f)) for f in ext}
        if used&extkeys or used|extkeys!=skeys:raise ValueError('solid boundary partition incomplete')
        audit['solid']['exterior_triangles']=len(extkeys);audit['total_tets']=sum(audit[n]['tets'] for n in names);audit['interface_pass']=True
        (out/'mesh_audit.json').write_text(json.dumps(audit,indent=2));print(json.dumps(audit,indent=2),flush=True)
        for name in names:
            m=meshes[name]
            if name!='solid':
                a=audit[name];U=a['inlet_U_m_s'];x=m['X'];E=m['E'];I,O=m['inlet_faces'],m['outlet_faces'];u,bc,rel=potential(x,E,I,O,m['inlet_direction'],U);m.update(initial_velocity=u,inlet_velocity=bc);a['potential_residual']=rel
            np.savez_compressed(out/(name+'.npz'),**m)
        (out/'mesh_audit.json').write_text(json.dumps(audit,indent=2));print('SPHEREX MESH AND INTERFACE PASS',out,flush=True)
        return tuple(meshes[n] for n in names)
    finally:gmsh.finalize()

def main():
    p=argparse.ArgumentParser();p.add_argument('case');a=p.parse_args();c=json.loads(Path(a.case).read_text());out=Path(c['output']+'_'+time.strftime('%Y%m%d_%H%M%S')).resolve();out.mkdir(parents=True);(out/'case.json').write_text(json.dumps(c,indent=2));make(c,out)
if __name__=='__main__':main()
