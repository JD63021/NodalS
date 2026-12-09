"""Compare simple reproducible geometric bisections, with node halo and BF3 work accounting.
No subdomain solves: cell ownership and shared-node maps for future distributed assembly."""
import argparse,json,pathlib,numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from vtu_output import write_vtu
from mesh_input import boundary

def main():
 p=argparse.ArgumentParser();p.add_argument('--mesh',default='meshes/shellsphere_82k.npz');p.add_argument('--output',default='partition/shellsphere_82k');p.add_argument('--wall-weight',type=float,default=93.);a=p.parse_args();m=np.load(a.mesh);X,E=m['X'],m['E'];N,C=len(X),len(E);o,n=m['internal_owner'],m['internal_neighbour'];w=np.bincount(m['wall_owner'],minlength=C)>0;weight=np.where(w,a.wall_weight,1.);center=X[E].mean(1);results=[];best=None
 def audit(part,label):
  nonlocal best
  part=np.asarray(part,np.int32);cells=[np.flatnonzero(part==i) for i in (0,1)];nodes=[np.unique(E[c]) for c in cells];shared=np.intersect1d(*nodes);cut=part[o]!=part[n];owner=np.ones(N,np.int32);owner[nodes[0]]=0;ghost=[v[owner[v]!=i] for i,v in enumerate(nodes)];halo=[];cc=[];work=[]
  for i,c in enumerate(cells):
   touched=np.zeros(N,bool);touched[nodes[i]]=True;g=np.flatnonzero((part!=i)&touched[E].any(1));halo.append(g);q=(part[o]==i)&(part[n]==i);adj=coo_matrix((np.ones(q.sum()),(o[q],n[q])),shape=(C,C)).tocsr()[c][:,c];cc.append(int(connected_components(adj,directed=False,return_labels=False)));work.append(float(weight[c].sum()))
  r=dict(method=label,cells=[len(c) for c in cells],wall_cells=[int(w[c].sum()) for c in cells],nodes=[len(v) for v in nodes],cut_faces=int(cut.sum()),shared_nodes=len(shared),node_overlap_cells=[len(g) for g in halo],owned_nodes=[int((owner==i).sum()) for i in (0,1)],ghost_nodes=[len(g) for g in ghost],components=cc,work=work,work_imbalance=max(work)/(sum(work)/2),cell_imbalance=max(map(len,cells))/(C/2),seven_field_bytes_one_exchange=56*len(shared));results.append(r)
  score=(max(r['work_imbalance'],r['cell_imbalance'])>1.15,sum(cc),max(r['work_imbalance'],r['cell_imbalance'])+0.001*len(shared)/N,r['cut_faces'])
  if best is None or score<best[0]:best=(score,part,owner,shared,halo,r)
 for axis in range(3):
  order=np.argsort(center[:,axis],kind='stable')
  for label,split in [('cells',C//2),('work',int(np.searchsorted(np.cumsum(weight[order]),weight.sum()/2))+1)]:
   part=np.ones(C,np.int32);part[order[:split]]=0;audit(part,'xyz'[axis]+'_'+label)
 for r in results:print(json.dumps(r))
 _,part,owner,shared,halo,r=best;out=pathlib.Path(a.output);out.parent.mkdir(parents=True,exist_ok=True);np.savez(out.with_suffix('.npz'),cell_partition=part,node_owner=owner,shared_nodes=shared,overlap_cells_0=halo[0],overlap_cells_1=halo[1]);out.with_suffix('.json').write_text(json.dumps({'selected':r,'candidates':results,'wall_weight_assumption':a.wall_weight},indent=2));print('SELECTED',r)
 faces,we,wo=boundary(E);key=lambda f:np.ascontiguousarray(np.sort(f,axis=1)).view(np.dtype([('a','i4'),('b','i4'),('c','i4')])).ravel();fk=key(faces);idx=np.searchsorted(fk,key(m['wall_faces']));assert np.array_equal(fk[idx],key(m['wall_faces']));f=faces[idx];v=np.cross(X[f[:,1]]-X[f[:,0]],X[f[:,2]]-X[f[:,0]]);v/=np.linalg.norm(v,axis=1)[:,None];u=np.zeros_like(X);z=np.zeros(N);write_vtu(out.with_suffix('.vtu'),X,E,u,z,z,np.ones(N),z,we[idx],wo[idx],v,False,part)
if __name__=='__main__':main()
