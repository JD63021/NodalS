"""Binary VTU for genuinely laminar P1 velocity and pressure."""
import base64,struct,xml.etree.ElementTree as ET
import numpy as np

def write_vtu(path,X,E,u,p,rho):
    path.parent.mkdir(parents=True,exist_ok=True)
    root=ET.Element('VTKFile',type='UnstructuredGrid',version='0.1',byte_order='LittleEndian',header_type='UInt32')
    piece=ET.SubElement(ET.SubElement(root,'UnstructuredGrid'),'Piece',NumberOfPoints=str(len(X)),NumberOfCells=str(len(E)))
    def add(parent,name,v,typ='Float64'):
        v=np.ascontiguousarray(v,dtype={'Float64':'<f8','Int32':'<i4','UInt8':'u1'}[typ]);raw=v.tobytes()
        node=ET.SubElement(parent,'DataArray',Name=name,type=typ,NumberOfComponents=str(v.shape[1] if v.ndim==2 else 1),format='binary')
        node.text=base64.b64encode(struct.pack('<I',len(raw))+raw).decode()
    pt=ET.SubElement(piece,'PointData',Vectors='U',Scalars='p_Pa')
    add(pt,'U',u);add(pt,'p_kinematic',p);add(pt,'p_Pa',rho*p)
    add(ET.SubElement(piece,'Points'),'Points',X);cells=ET.SubElement(piece,'Cells')
    add(cells,'connectivity',E.ravel(),'Int32');add(cells,'offsets',4*np.arange(1,len(E)+1),'Int32');add(cells,'types',np.full(len(E),10),'UInt8')
    tmp=path.with_suffix('.tmp');ET.ElementTree(root).write(tmp,encoding='utf-8',xml_declaration=True);tmp.replace(path)
