"""Portable binary VTU writer. P1 vertex velocity + BF3 face coefficients/centroid reconstruction."""
import numpy as np, pathlib, base64, struct, xml.etree.ElementTree as ET

def write_vtu(path,X,E,u,p,k,tau,nut,wall_owner,wall_opp,wall_normal,bf,partition=None):
    path=pathlib.Path(path);path.parent.mkdir(parents=True,exist_ok=True);N=len(X);C=len(E)
    root=ET.Element('VTKFile',type='UnstructuredGrid',version='0.1',byte_order='LittleEndian',header_type='UInt32');grid=ET.SubElement(root,'UnstructuredGrid');piece=ET.SubElement(grid,'Piece',NumberOfPoints=str(N),NumberOfCells=str(C))
    def data(parent,name,a,typ='Float64'):
        a=np.ascontiguousarray(a,dtype={'Float64':'<f8','Int32':'<i4','UInt8':'u1'}[typ]);raw=a.tobytes();assert len(raw)<2**32;d=ET.SubElement(parent,'DataArray',type=typ,Name=name,NumberOfComponents=str(a.shape[1] if a.ndim==2 else 1),format='binary');d.text=base64.b64encode(struct.pack('<I',len(raw))+raw).decode('ascii')
    pt=ET.SubElement(piece,'PointData',Vectors='U_P1',Scalars='p');data(pt,'U_P1',u);data(pt,'p',p);data(pt,'k',k);data(pt,'tau',tau);data(pt,'omega',1/np.maximum(tau,1e-30));data(pt,'nut',nut);data(pt,'global_node_id',np.arange(N),'Int32')
    cd=ET.SubElement(piece,'CellData',Vectors='U_centroid_BF3');coeff=np.zeros((C,4,3));local=np.array([[1,2,3],[0,2,3],[0,1,3],[0,1,2]])[wall_opp];trace=u[E[wall_owner[:,None],local]];alpha=-20/27*np.einsum('fja,fa->f',trace,wall_normal) if bf else np.zeros(len(wall_owner));coeff[wall_owner,wall_opp]=alpha[:,None]*wall_normal;data(cd,'U_centroid_BF3',u[E].mean(1)+27/64*coeff.sum(1));data(cd,'BF3_face_coefficients',coeff.reshape(C,12));data(cd,'wall_face_count',np.bincount(wall_owner,minlength=C),'Int32');data(cd,'global_cell_id',np.arange(C),'Int32');
    if partition is not None:data(cd,'partition',partition,'Int32')
    pts=ET.SubElement(piece,'Points');data(pts,'Points',X);cells=ET.SubElement(piece,'Cells');data(cells,'connectivity',E.ravel(),'Int32');data(cells,'offsets',4*np.arange(1,C+1),'Int32');data(cells,'types',np.full(C,10),'UInt8');tmp=path.with_suffix('.tmp');ET.ElementTree(root).write(tmp,encoding='utf-8',xml_declaration=True);tmp.replace(path)
