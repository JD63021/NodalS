// Included inside namespace hxt5b, after the original five-point ray cache.
struct RayIntegralCache {
  std::vector<::nodals::wall::rayfit::Node> nodes;
  std::vector<int> offsets;
};
inline RayIntegralCache build_tet_wall_ray_integral_cache(const HostMesh&M,
  const std::vector<TetFacePlan>&faces,double ymin,double ymax,int order,int maxCross,double tol){
  using namespace ::nodals::wall::ray;
  if(!(ymin>0&&ymax>ymin&&std::isfinite(ymax))||(order!=4&&order!=8))
    throw std::runtime_error("RAY_INTEGRAL invalid bounds/order");
  const double x4[]={-.8611363115940525752,-.3399810435848562648,.3399810435848562648,.8611363115940525752};
  const double w4[]={.3478548451374538574,.6521451548625461426,.6521451548625461426,.3478548451374538574};
  const double x8[]={-.9602898564975362317,-.7966664774136267396,-.5255324099163289858,-.1834346424956498049,.1834346424956498049,.5255324099163289858,.7966664774136267396,.9602898564975362317};
  const double w8[]={.1012285362903762592,.2223810344533744705,.3137066458778872873,.3626837833783619830,.3626837833783619830,.3137066458778872873,.2223810344533744705,.1012285362903762592};
  const double*gx=order==4?x4:x8,*gw=order==4?w4:w8;
  std::vector<P> vertices;vertices.reserve(M.points.size());
  for(const auto&p:M.points)vertices.push_back(P{double(p.x),double(p.y),double(p.z)});
  std::vector<T> tet;tet.reserve(M.tets.size());
  for(const auto&c:M.tets)tet.push_back(T{int(c.v[0]),int(c.v[1]),int(c.v[2]),int(c.v[3])});
  const TetRayTrace locator(std::move(vertices),std::move(tet));
  RayIntegralCache out;out.offsets.reserve(faces.size()+1);out.offsets.push_back(0);
  std::size_t nseg=0,maxNodes=0;double maxCoverageError=0,maxWeightError=0;
  double wsum=0;for(double w:HW12)wsum+=w;
  for(std::size_t fi=0;fi<faces.size();++fi){
    const auto&f=faces[fi];const auto&t=M.tets[f.cell];
    const int a0=hxt2::TET_FACE[f.lf][0],a1=hxt2::TET_FACE[f.lf][1],a2=hxt2::TET_FACE[f.lf][2];
    const auto &v0=M.points[t.v[a0]],&v1=M.points[t.v[a1]],&v2=M.points[t.v[a2]];
    P inward={-f.n[0],-f.n[1],-f.n[2]};inward=mul(1./std::sqrt(dot(inward,inward)),inward);
    double faceWeight=0;
    for(int q=0;q<12;++q){
      const P start={HL0[q]*v0.x+HL1[q]*v1.x+HL2[q]*v2.x,
                     HL0[q]*v0.y+HL1[q]*v1.y+HL2[q]*v2.y,
                     HL0[q]*v0.z+HL1[q]*v1.z+HL2[q]*v2.z};
      std::vector<Segment> segments;
      try{locator.trace_segments(f.cell,start,inward,ymax,maxCross,tol,segments);}
      catch(const std::exception&e){throw std::runtime_error("RAY_INTEGRAL face="+std::to_string(fi)+" q="+std::to_string(q)+" "+e.what());}
      double coverage=0;
      for(const auto&s:segments){
        const double a=std::max(ymin,s.lo),b=std::min(ymax,s.hi);
        if(!(b>a))continue;
        ++nseg;coverage+=b-a;
        for(int k=0;k<order;++k){
          const double y=.5*(a+b)+.5*(b-a)*gx[k];
          auto lam=locator.bary(s.cell,add(start,mul(y,inward)));
          if(*std::min_element(lam.begin(),lam.end())<-8*tol||*std::max_element(lam.begin(),lam.end())>1+8*tol)
            throw std::runtime_error("RAY_INTEGRAL quadrature point outside segment tetrahedron");
          ::nodals::wall::rayfit::Node p{};p.face=(int)fi;p.cell=s.cell;p.y=y;
          p.w=(HW12[q]/wsum)*(.5*(b-a)*gw[k]/(ymax-ymin));
          for(int j=0;j<4;++j)p.l[j]=lam[j];
          out.nodes.push_back(p);faceWeight+=p.w;
        }
      }
      double err=std::abs(coverage/(ymax-ymin)-1.);maxCoverageError=std::max(maxCoverageError,err);
      if(err>1.e-8)throw std::runtime_error("RAY_INTEGRAL incomplete segment coverage");
    }
    maxWeightError=std::max(maxWeightError,std::abs(faceWeight-1.));
    if(std::abs(faceWeight-1.)>1.e-8||out.nodes.size()>std::size_t(2147483647))throw std::runtime_error("RAY_INTEGRAL invalid face weight/count");
    maxNodes=std::max(maxNodes,out.nodes.size()-std::size_t(out.offsets.back()));
    out.offsets.push_back((int)out.nodes.size());
  }
  std::printf("NODALS_F2_RAY_CACHE faces=%zu rays=%zu segments=%zu nodes=%zu maxNodesPerFace=%zu gauss=%d yMin=%.12g yMax=%.12g coverageErr=%.3g weightErr=%.3g cacheMiB=%.3f status=PASS\n",
    faces.size(),12*faces.size(),nseg,out.nodes.size(),maxNodes,order,ymin,ymax,maxCoverageError,maxWeightError,
    double(out.nodes.size()*(sizeof(::nodals::wall::rayfit::Node)+sizeof(::nodals::wall::rayfit::Data))+out.offsets.size()*sizeof(int))/(1024.*1024.));
  return out;
}
