import math
import numpy as np
L,W,H,G,R,S=1.044,.389,.288,.05,.1,.222
XMIN,XMAX,YMAX,ZMAX,SPLIT=-6.5,8.5,.935,1.4,-3.4
def half_surface(scale,threads):
    angle=25
    try:import gmsh
    except ImportError:raise SystemExit('Gmsh Python module required: python -m pip install gmsh (Ubuntu may also require libglu1-mesa).')
    gmsh.initialize()
    try:
        gmsh.option.setNumber('General.NumThreads',threads);gmsh.model.add('Ahmed');o=gmsh.model.occ
        b=o.addBox(-L,-W/2,G,L,W,H);o.synchronize();edges=[]
        for d,e in gmsh.model.getBoundary(gmsh.model.getBoundary([(3,b)],False,False),False,False):
            bb=gmsh.model.getBoundingBox(d,e)
            if d==1 and abs(bb[0]+L)<1e-5 and abs(bb[3]+L)<1e-5:edges.append(e)
        edges=sorted(set(edges));assert len(edges)==4,edges
        bb=o.fillet([b],edges,[R],removeVolume=True);assert len(bb)==1 and bb[0][0]==3,bb;b=bb[0][1]
        # Remove the triangular wedge above the 222 mm rear slant.
        dx=S*math.cos(math.radians(angle));dz=S*math.sin(math.radians(angle));zt=G+H; y=-W/2-.02
        pts=[o.addPoint(x,y,z) for x,z in [(-dx,zt),(0,zt-dz),(0,zt)]]
        lines=[o.addLine(pts[i],pts[(i+1)%3]) for i in range(3)];f=o.addPlaneSurface([o.addCurveLoop(lines)])
        wedge=[t for d,t in o.extrude([(2,f)],0,W+.04,0) if d==3];assert len(wedge)==1
        body,_=o.cut([(3,b)],[(3,wedge[0])],removeObject=True,removeTool=True);assert len(body)==1,body
        body_volume=o.getMass(*body[0]);assert .07<body_volume<L*W*H
        up=o.addBox(XMIN,0,0,SPLIT-XMIN,YMAX,ZMAX);down=o.addBox(SPLIT,0,0,XMAX-SPLIT,YMAX,ZMAX)
        fluid,_=o.cut([(3,down)],body,removeObject=True,removeTool=True);assert len(fluid)==1
        volumes,_=o.fragment([(3,up)],fluid,removeObject=True,removeTool=True);o.synchronize();volumes=[v for v in volumes if v[0]==3];assert len(volumes)==2,volumes
        expected=(XMAX-XMIN)*YMAX*ZMAX-body_volume/2
        assert abs(sum(o.getMass(*v) for v in volumes)-expected)<1e-7
        groups={};tol=2e-5
        def flat(bb,axis,v):return abs(bb[axis]-v)<tol and abs(bb[axis+3]-v)<tol
        for d,t in gmsh.model.getBoundary(volumes,combined=True,oriented=False,recursive=False):
            bb=gmsh.model.getBoundingBox(d,t)
            if flat(bb,0,XMIN):name='inlet'
            elif flat(bb,0,XMAX):name='outlet'
            elif flat(bb,2,0):name='ground_upstream_slip' if bb[3]<=SPLIT+tol else 'ground'
            elif flat(bb,2,ZMAX):name='tunnel_roof'
            elif flat(bb,1,0):name='mirror_plane'
            elif flat(bb,1,YMAX):name='tunnel_side1'
            elif flat(bb,0,0):name='body_base'
            elif flat(bb,2,G):name='body_underbody'
            elif flat(bb,2,zt):name='body_roof'
            elif flat(bb,1,-W/2):name='body_side0'
            elif flat(bb,1,W/2):name='body_side1'
            elif abs(bb[0]+dx)<tol and abs(bb[3])<tol and abs(bb[2]-(zt-dz))<tol:name='body_slant'
            elif bb[0]>=-L-tol and bb[3]<=-L+R+tol:name='body_front'
            else:raise RuntimeError('Unclassified exterior surface '+str((t,bb)))
            groups.setdefault(name,[]).append(t)
        needed={'inlet','outlet','ground','ground_upstream_slip','tunnel_roof','mirror_plane','tunnel_side1','body_base','body_underbody','body_roof','body_side1','body_slant','body_front'}
        assert set(groups)==needed,groups
        for name,tags in groups.items():pg=gmsh.model.addPhysicalGroup(2,tags);gmsh.model.setPhysicalName(2,pg,name)
        pg=gmsh.model.addPhysicalGroup(3,[t for _,t in volumes]);gmsh.model.setPhysicalName(3,pg,'fluid')
        bodyfaces=[t for k,ts in groups.items() if k.startswith('body_') for t in ts]
        # Keep far-field maximum size identical to A4. Refine only the body, gap and wake.
        field=gmsh.model.mesh.field
        dist=field.add('Distance');field.setNumbers(dist,'SurfacesList',bodyfaces);field.setNumber(dist,'Sampling',150)
        def threshold(h,hmax,dmin,dmax):
            f=field.add('Threshold');field.setNumber(f,'InField',dist);field.setNumber(f,'SizeMin',h);field.setNumber(f,'SizeMax',hmax);field.setNumber(f,'DistMin',dmin);field.setNumber(f,'DistMax',dmax);return f
        outer=threshold(.016,.28,.025,.55)
        near=threshold(.0065*scale,.045,.002,.09)
        field.setNumber(near,'StopAtDistMax',1)
        def box(bounds,h,thickness):
            q=field.add('Box');field.setNumber(q,'VIn',h);field.setNumber(q,'VOut',.28);field.setNumber(q,'Thickness',thickness)
            for k,v in zip(('XMin','XMax','YMin','YMax','ZMin','ZMax'),bounds):field.setNumber(q,k,v)
            return q
        gap=box((-1.2,.25,-.29,.29,0,.10),.011*scale,.12)
        wake=box((-.3,2.0,-.45,.45,0,.6),.043*scale,.4)
        q=field.add('Min');field.setNumbers(q,'FieldsList',[outer,near,gap,wake]);field.setAsBackgroundMesh(q)
        for k,v in [('Mesh.MeshSizeFromPoints',0),('Mesh.MeshSizeFromCurvature',0),('Mesh.MeshSizeExtendFromBoundary',0),('Mesh.MeshSizeMax',.28),('Mesh.ElementOrder',1),('Mesh.Algorithm3D',1)]:gmsh.option.setNumber(k,v)
        h=.0065*scale
        field.setNumber(gap,'VIn',min(.016,.011*scale));field.setNumber(wake,'VIn',min(.065,.043*scale));gmsh.option.setNumber('Mesh.MeshSizeMin',min(h,.016))
        print('A7 half-surface meshing pass',dict(scale=scale,body_size_m=h,gap_size_m=.011*scale,wake_size_m=.043*scale),flush=True)
        gmsh.model.mesh.generate(2)
        ids,xyz,_=gmsh.model.mesh.getNodes();order=np.argsort(ids);ids=ids[order];X=np.asarray(xyz).reshape(-1,3)[order]
        faces={}
        for name,tags in groups.items():
            fs=[]
            for tag in tags:
                typ,_,nd=gmsh.model.mesh.getElements(2,tag);assert list(typ)==[2],(name,typ)
                a=np.asarray(nd[0]).reshape(-1,3);j=np.searchsorted(ids,a);assert np.array_equal(ids[j],a);fs.append(j.astype(np.int32))
            faces[name]=np.concatenate(fs)
        used=np.unique(np.concatenate(list(faces.values())));reindex=np.full(len(X),-1,np.int32);reindex[used]=np.arange(len(used));X=X[used];faces={k:reindex[v] for k,v in faces.items()}
        X[abs(X[:,1])<1e-10,1]=0.;assert X[:,1].min()>=-1e-10
        return X,faces,expected
    finally:gmsh.finalize()
