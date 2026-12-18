#pragma once
// PERF3 fixed-mesh cache. No velocity, viscosity, k, tau, coefficient or matrix
// VALUES are cached. Geo is the existing FP64 struct, not a new approximation.
static_assert(sizeof(Geo)==24*sizeof(double), "unexpected FP64 Geo layout");
struct Perf3Build {
 int np,ne;const Cell* cells;const V* points;CSR graph;
 Geo* geo;Face* faces;const int* offsets;int* slots;int* err;
};
RK void perf3_build_kernel(int ne,Perf3Build r){RLOOP(ne){
 const Cell c=r.cells[i];V x[4];bool ok=true;
 for(int j=0;j<4;j++){int n=c.node[j];if(n<0||n>=r.np){ok=false;break;}x[j]=r.points[n];}
 if(!ok){fail(r.err);continue;}
 Geo g;if(!geometry(x,g)){fail(r.err);continue;}r.geo[i]=g;
 int f=r.offsets[i];
 for(int j=0;j<4;j++)if(c.mask&(1<<j)){
  Face a{};if(!face_geometry(x,j,a)){fail(r.err);continue;}
  a.free_slip=bool(c.mask&(1<<(j+4)));r.faces[f++]=a;
 }
 if(f!=r.offsets[i+1])fail(r.err);
 if(r.slots)for(int j=0;j<4;j++)for(int l=0;l<4;l++){
  int row=c.node[j],col=c.node[l],p=lookup(r.graph,row,col);
  if(p<0){fail(r.err);continue;}
  r.slots[16*i+4*j+l]=p-r.graph.row[row];
 }
}}
inline std::vector<int> perf3_offsets(const Cell*c,int ne){
 std::vector<int> off(ne+1);for(int e=0;e<ne;e++){
  int n=0;for(int f=0;f<4;f++)n+=bool(c[e].mask&(1<<f));off[e+1]=off[e]+n;
 }return off;
}
struct Perf3Cache {
 int n,ne,mode;const Cell* host_cells;const V* host_points;
 Buf<Geo> geo;Buf<int> offsets,slots;Buf<Face> faces;
 Perf3Cache(int n_,int ne_,const Cell*c,const V*x,int nnz,const int*rp,const int*ci,int mode_,const std::vector<int>&off):
  n(n_),ne(ne_),mode(mode_),host_cells(c),host_points(x),geo(ne),offsets(ne+1,off.data()),slots(mode==2?16*ne:0),faces(off.back()){
  Buf<Cell> cells(ne,c);Buf<V> points(n,x);Buf<int> rows(mode==2?n+1:0,rp),cols(mode==2?nnz:0,ci),err(1);
  Perf3Build r{n,ne,cells.p,points.p,{n,n,rows.p,cols.p,nullptr},geo.p,faces.p,offsets.p,slots.p,err.p};
  RR(perf3_build_kernel,ne,r);int bad=0;err.get(&bad);if(bad)throw std::runtime_error("PERF3 geometry/face/CSR cache build failed");
 }
 double bytes()const{return double(geo.n)*sizeof(Geo)+(double(offsets.n)+double(slots.n))*sizeof(int)+double(faces.n)*sizeof(Face);}
};
static std::unique_ptr<Perf3Cache> perf3_cache;
static bool perf3_active=false;
inline void perf3_check_mesh(int n,int ne,const Cell*c,const V*x){
 if(perf3_cache&&(perf3_cache->n!=n||perf3_cache->ne!=ne||perf3_cache->host_cells!=c||perf3_cache->host_points!=x))throw std::runtime_error("PERF3 fixed mesh identity changed; create a new Native");
}
inline void perf3_attach(Request&r){
 if(!perf3_active)return;
 if(!perf3_cache||r.ne!=perf3_cache->ne||r.np!=perf3_cache->n)throw std::runtime_error("PERF3 cache shape mismatch");
 r.geo_cache=perf3_cache->geo.p;r.face_cache=perf3_cache->faces.p;r.face_cache_offsets=perf3_cache->offsets.p;r.slot_cache=perf3_cache->slots.p;
}
