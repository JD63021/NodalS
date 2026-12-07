// Strong Dirichlet on all boundary velocity nodes and one pressure gauge.
// Two exact Q1 fields: polynomial on affine mesh, affine physical field on warped mesh.
void mms_test(bool warped){
 auto node=[](int i,int j,int k){return i+3*j+9*k;};
 V Xall[27];Vec exact(108);std::vector<bool> fixed(108);int map[108],nf=0;
 for(int k=0;k<3;k++)for(int j=0;j<3;j++)for(int i=0;i<3;i++){
  int n=node(i,j,k);V x={{i*.5,j*.5,k*.5}};if(warped&&n==13)x={{.57,.43,.54}};Xall[n]=x;
  V u=warped?V{{x[1],x[2],x[0]}}:V{{x[1]*x[2],x[0]*x[2],x[0]*x[1]}};
  for(int a=0;a<3;a++){exact[a*27+n]=u[a];fixed[a*27+n]=(i==0||i==2||j==0||j==2||k==0||k==2);}exact[81+n]=x[0]+2*x[1]-3*x[2];
 }fixed[81]=true;for(int i=0;i<108;i++)map[i]=fixed[i]?-1:nf++;
 System S;S.nv=3;S.H.resize(nf);S.b.resize(nf);Vec target(nf);
 for(int i=0;i<108;i++)if(map[i]>=0)target[map[i]]=exact[i];
 for(int k=0;k<2;k++)for(int j=0;j<2;j++)for(int i=0;i<2;i++){
  int h[8]={node(i,j,k),node(i+1,j,k),node(i+1,j+1,k),node(i,j+1,k),node(i,j,k+1),node(i+1,j,k+1),node(i+1,j+1,k+1),node(i,j+1,k+1)};V X[8];int id[32];for(int a=0;a<8;a++){X[a]=Xall[h[a]];for(int c=0;c<4;c++)id[8*c+a]=27*c+h[a];}
  Local L;for(int a=0;a<3;a++)for(int b=0;b<3;b++)for(int c=0;c<3;c++){Q q;if(!geometry(X,{{gp[a],gp[b],gp[c]}},q))throw std::runtime_error("MMS det");V w{};for(int l=0;l<8;l++)for(int d=0;d<3;d++)w[d]+=q.N[l]*exact[d*27+h[l]];V x=q.x;V force=warped?V{{x[2]+1,x[0]+2,x[1]-3}}:V{{x[0]*(x[1]*x[1]+x[2]*x[2])+1,x[1]*(x[0]*x[0]+x[2]*x[2])+2,x[2]*(x[0]*x[0]+x[1]*x[1])-3}};volume(L,q,w,.05,gw[a]*gw[b]*gw[c]*q.det,false,force);}
  for(int a=0;a<32;a++)if(map[id[a]]>=0){int r=map[id[a]];S.b[r]+=L.rhs[a];for(int b=0;b<32;b++){int c=map[id[b]];if(c>=0)S.H[r][c]+=L.H[a][b];else S.b[r]-=L.H[a][b]*exact[id[b]];}}
 }
 auto y=lu(S);auto r=matvec(S.H,target);double err=0,res=0;for(int i=0;i<nf;i++){err=std::max(err,fabs(y[i]-target[i]));res=std::max(res,fabs(r[i]-S.b[i]));}if(err>1e-10||res>1e-12)throw std::runtime_error("MMS fail");std::cout<<"H1_MMS PASS warped="<<warped<<" exact_residual_inf="<<res<<" LU_error_inf="<<err<<'\n';
}
