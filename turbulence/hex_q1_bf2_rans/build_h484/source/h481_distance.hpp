struct H481Tree {
 struct Node {V lo,hi;int begin,end,left=-1,right=-1;};
 std::vector<DistTri> t;std::vector<Node> nodes;
 explicit H481Tree(std::vector<DistTri> v):t(std::move(v)){build(0,t.size());}
 int build(int a,int b){Node z{};z.begin=a;z.end=b;for(int d=0;d<3;d++){z.lo[d]=1e100;z.hi[d]=-1e100;for(int i=a;i<b;i++)for(V x:{t[i].a,t[i].b,t[i].c}){z.lo[d]=std::min(z.lo[d],x[d]);z.hi[d]=std::max(z.hi[d],x[d]);}}int id=nodes.size();nodes.push_back(z);if(b-a>8){int d=0;for(int j=1;j<3;j++)if(z.hi[j]-z.lo[j]>z.hi[d]-z.lo[d])d=j;int mid=(a+b)/2;std::nth_element(t.begin()+a,t.begin()+mid,t.begin()+b,[d](const DistTri& x,const DistTri&y){return x.a[d]+x.b[d]+x.c[d]<y.a[d]+y.b[d]+y.c[d];});int l=build(a,mid),r=build(mid,b);nodes[id].left=l;nodes[id].right=r;}return id;}
 double bound(V p,int id)const{double x=0;auto &z=nodes[id];for(int d=0;d<3;d++){double e=std::max({0.,z.lo[d]-p[d],p[d]-z.hi[d]});x+=e*e;}return x;}
 void visit(V p,int id,double&best)const{if(bound(p,id)>=best)return;auto&z=nodes[id];if(z.left<0){for(int i=z.begin;i<z.end;i++)best=std::min(best,tridist(p,t[i]));return;}int l=z.left,r=z.right;if(bound(p,l)>bound(p,r))std::swap(l,r);visit(p,l,best);visit(p,r,best);}
 double distance2(V p)const{double best=1e100;visit(p,0,best);return best;}
};
inline V h481_bilinear(const V*x,double u,double v){V r{};for(int d=0;d<3;d++)r[d]=(1-u)*(1-v)*x[0][d]+u*(1-v)*x[1][d]+u*v*x[2][d]+(1-u)*v*x[3][d];return r;}
