// Cache the exact legacy four-hop classifications once per geometry build.
// The sharp predicate follows all walks (including revisits), just as the
// legacy routine does. Three neighbours and depth four bound the frontier
// to 81 entries, below the legacy limit of 96.
struct AutoRayWallNeighbourhood {
  std::vector<std::vector<std::pair<int,int>>> rows;
  explicit AutoRayWallNeighbourhood(const std::vector<AutoFaceGeometry>&g):rows(g.size()) {
    struct State {int face; bool sharp;};
    for(std::size_t fi=0;fi<g.size();++fi){
      auto& row=rows[fi];
      std::vector<State> frontier{{int(fi),g[fi].sharpCorner}},next;
      row.reserve(121); next.reserve(81); frontier.reserve(81);
      for(int depth=1;depth<=4;++depth){
        next.clear();
        for(const auto& st:frontier)for(int nb:g[st.face].wallNeighbours)if(nb>=0){
          const bool sharp=st.sharp||g[nb].sharpCorner;
          if(nb!=int(fi))row.emplace_back(nb,sharp?1:2);
          next.push_back({nb,sharp});
        }
        frontier.swap(next);
      }
      std::sort(row.begin(),row.end());
      // 1 = sharp, 2 = local smooth. Sharp wins if any walk sees a crease.
      row.erase(std::unique(row.begin(),row.end(),[](const std::pair<int,int>&a,const std::pair<int,int>&b){return a.first==b.first;}),row.end());
    }
  }
  int classify(std::size_t fi,int other)const{
    if(int(fi)==other)return 0;
    const auto& row=rows[fi];
    auto it=std::lower_bound(row.begin(),row.end(),std::make_pair(other,0));
    return it==row.end()||it->first!=other?2:(it->second==1?1:0);
  }
};
// Native solver runs in the stage output directory. Keep every routine event
// in a buffered file; actual trace failures/recoveries/fallbacks stay visible.
struct AutoRayRestrictionLog {
  std::vector<char> buffer;
  std::FILE* fp=nullptr;
  explicit AutoRayRestrictionLog(bool active):buffer(active?1024*1024:0){
    if(active){
      fp=std::fopen("NODALS_AUTO_RAY_RESTRICTIONS.log","w");
      if(fp)std::setvbuf(fp,buffer.data(),_IOFBF,buffer.size());
      else std::printf("NODALS_AUTO_RAY_LOG_WARNING cannot open restriction log; using terminal\n");
    }
  }
  ~AutoRayRestrictionLog(){if(fp)std::fclose(fp);}
  AutoRayRestrictionLog(const AutoRayRestrictionLog&)=delete;
  AutoRayRestrictionLog& operator=(const AutoRayRestrictionLog&)=delete;
};
// Opt-in Method B: one common, certified prefix interval per physical face.
// Signed reportY: negative denotes an actual owner-cell centroid fallback.
struct AutoRayIntegralCache {
  RayIntegralCache integral;
  std::vector<double> reportY;
  std::vector<::nodals::wall::rayfit::Node> endpoints; // Q12, momentum upper endpoint
  std::vector<::nodals::wall::rayfit::Node> omegaPoints; // Q12, independent omega point
};
inline AutoRayIntegralCache build_tet_wall_auto_ray_cache(const HostMesh&M,
    const std::vector<TetFacePlan>&faces,const std::vector<AutoFaceGeometry>&geom,
    const std::vector<double>&lagged,double nu,double lowPlus,double highPlus,int order,int maxCross,double tol,int budget=0,int fitRays=12,double omegaPlus=0.){
  if(omegaPlus==0.)omegaPlus=highPlus;
  if(!(omegaPlus>0.&&omegaPlus<=highPlus))throw std::runtime_error("AUTO_RAY invalid omega target");
  using namespace ::nodals::wall::ray;
  using Node=::nodals::wall::rayfit::Node;
  if(geom.size()!=faces.size()||(!lagged.empty()&&lagged.size()!=faces.size())||
     !(nu>0&&lowPlus>0&&highPlus>lowPlus&&std::isfinite(highPlus))||
     (fitRays!=1&&fitRays!=12)||(order!=4&&order!=8)||(budget!=0&&(budget<2||budget>256||budget%2))||maxCross<1||!(tol>0&&tol<=1e-5))throw std::runtime_error("AUTO_RAY invalid configuration");
  const auto timeBegin=std::chrono::steady_clock::now();
  int restrictBisect=8;
  if(const char* raw=std::getenv("NODALS_AUTO_RAY_RESTRICT_BISECTIONS"))restrictBisect=std::stoi(raw);
  if(restrictBisect<1||restrictBisect>32)throw std::runtime_error("AUTO_RAY restrict bisections must be 1..32");
  const char* verboseRaw=std::getenv("NODALS_AUTO_RAY_VERBOSE");
  const bool verbose=verboseRaw&&std::string(verboseRaw)=="1";
  AutoRayRestrictionLog log(!lagged.empty());
  const std::vector<AutoFaceGeometry> emptyGeom;
  AutoRayWallNeighbourhood neighbourhood(lagged.empty()?emptyGeom:geom);
  const auto timeNeighbours=std::chrono::steady_clock::now();
  if(!lagged.empty()){
    std::printf("NODALS_AUTO_RAY_GEOMETRY_CONFIG restrictionBisections=%d verbose=%d restrictionLog=%s\n",restrictBisect,int(verbose),log.fp?"NODALS_AUTO_RAY_RESTRICTIONS.log":"terminal");std::fflush(stdout);
  }
  std::vector<P> vertices;for(const auto&p:M.points)vertices.push_back({double(p.x),double(p.y),double(p.z)});
  std::vector<T> tet;for(const auto&c:M.tets)tet.push_back({int(c.v[0]),int(c.v[1]),int(c.v[2]),int(c.v[3])});
  const TetRayTrace locator(std::move(vertices),std::move(tet));
  std::vector<::nodals::geometry::Triangle> triangles;triangles.reserve(faces.size());
  for(const auto&g:geom){P p[3];for(int j=0;j<3;++j){const auto&v=M.points[g.node[j]];p[j]={v.x,v.y,v.z};}
    triangles.push_back(::nodals::geometry::make_triangle(p[0],p[1],p[2]));}
  ::nodals::geometry::TriangleTree tree(std::move(triangles));
  const auto timeTrees=std::chrono::steady_clock::now();
  const double x4[]={-.8611363115940525752,-.3399810435848562648,.3399810435848562648,.8611363115940525752};
  const double w4[]={.3478548451374538574,.6521451548625461426,.6521451548625461426,.3478548451374538574};
  const double x8[]={-.9602898564975362317,-.7966664774136267396,-.5255324099163289858,-.1834346424956498049,.1834346424956498049,.5255324099163289858,.7966664774136267396,.9602898564975362317};
  const double w8[]={.1012285362903762592,.2223810344533744705,.3137066458778872873,.3626837833783619830,.3626837833783619830,.3137066458778872873,.2223810344533744705,.1012285362903762592};
  const double*gx=order==4?x4:x8,*gw=order==4?w4:w8;
  AutoRayIntegralCache out;auto&cache=out.integral;cache.offsets.push_back(0);
  out.reportY.resize(faces.size());out.endpoints.resize(faces.size()*12);out.omegaPoints.resize(faces.size()*12);
  double wsum=0;for(double w:HW12)wsum+=w;
  double area=0,fullArea=0,clipArea=0,centArea=0,weightErr=0,coverageErr=0;
  std::size_t full=0,clipped=0,cent=0,failed=0,recovered=0,restricted=0;
  std::size_t acceptedSegments=0,cappedRays=0,maxSegments=0,nearestQueries=0,sharpRestrictions=0,competingRestrictions=0;
  for(std::size_t fi=0;fi<faces.size();++fi){
    const auto&f=faces[fi];const auto&t=M.tets[f.cell];area+=f.area;
    const double h=geom[fi].centroidHeight,u=lagged.empty()?0.:lagged[fi];
    const double lo=u>1e-8?lowPlus*nu/u:0.,wanted=u>1e-8?highPlus*nu/u:0.;
    double hi=wanted;const char* reason=lagged.empty()?"INITIAL_CENTROID":"LOW_UTAU";
    const std::size_t begin=cache.nodes.size();
    P d={-f.n[0],-f.n[1],-f.n[2]};d=mul(1./std::sqrt(dot(d,d)),d);
    P origin[13];std::vector<Segment> seg[13];
    const int traceRays=fitRays==1?13:12;
    const auto&v0=M.points[t.v[hxt2::TET_FACE[f.lf][0]]];
    const auto&v1=M.points[t.v[hxt2::TET_FACE[f.lf][1]]];
    const auto&v2=M.points[t.v[hxt2::TET_FACE[f.lf][2]]];
    for(int q=0;q<12;++q)origin[q]={HL0[q]*v0.x+HL1[q]*v1.x+HL2[q]*v2.x,HL0[q]*v0.y+HL1[q]*v1.y+HL2[q]*v2.y,HL0[q]*v0.z+HL1[q]*v1.z+HL2[q]*v2.z};
    if(fitRays==1)origin[12]={(v0.x+v1.x+v2.x)/3.,(v0.y+v1.y+v2.y)/3.,(v0.z+v1.z+v2.z)/3.};
    bool useRay=std::isfinite(wanted)&&wanted>lo&&lo>0.;
    if(useRay){
      reason="INTERVAL_TOO_SHORT";
      for(int q=0;q<traceRays;++q){
        // No endpoint search: every candidate is traced from the owner through connected cells.
        const auto trace=[&](double end,std::vector<Segment>&s,bool logRecovery){
          s.clear();try{locator.trace_fast(f.cell,origin[q],d,{end},maxCross,tol,&s);}
          catch(const std::runtime_error&fast){
            s.clear();try{locator.trace_intervals(f.cell,origin[q],d,{end},maxCross,tol,&s);}
            catch(const std::runtime_error&slow){throw std::runtime_error(std::string("fast=")+fast.what()+" interval="+slow.what());}
            if(logRecovery){++recovered;std::printf("NODALS_AUTO_RAY_RECOVERED face=%zu q=%d requestedY=%.12g reason=%s\n",fi,q,end,fast.what());}
          }
          if(s.empty())throw std::runtime_error("empty trace");
        };
        double safe=wanted;
        try{trace(wanted,seg[q],true);}
        catch(const std::runtime_error&e){
          ++failed;double a=0,b=wanted;std::vector<Segment> trial,best;
          // Bisect only on failed rays. Retain the last complete certified prefix.
          for(int it=0;it<32;++it){double mid=.5*(a+b);if(!(mid>0))break;
            try{trace(mid,trial,false);a=mid;best=trial;}catch(const std::runtime_error&){b=mid;}}
          safe=a;seg[q]=std::move(best);
          std::printf("NODALS_AUTO_RAY_FAILURE face=%zu q=%d owner=%d requestedY=%.12g recoveredY=%.12g reason=%s\n",fi,q,f.cell,wanted,safe,e.what());
          std::fflush(stdout);
        }
        // Reuse existing corner/near-wall classifiers. Eight preflight probes,
        // then bisect the first detected competing-wall crossing.
        const auto obstruction=[&](double y,int&other){
          ++nearestQueries;
          const auto near=tree.nearest(add(origin[q],mul(y,d)));other=near.second;
          if(near.first>=.98*y||other==(int)fi)return 0;
          if(other<0||std::size_t(other)>=geom.size())throw std::runtime_error("AUTO_RAY nearest wall invalid");
          return neighbourhood.classify(fi,other);
        };
        double previous=0.;for(int k=1;k<=8&&safe>0;++k){
          const double y=safe*k/8.;int other=-1;int code=obstruction(y,other);
          if(code){double a=previous,b=y;for(int it=0;it<restrictBisect;++it){int tmp;double mid=.5*(a+b);if(obstruction(mid,tmp))b=mid;else a=mid;}
            ++restricted;if(code==1)++sharpRestrictions;else ++competingRestrictions;
            if(log.fp)std::fprintf(log.fp,"NODALS_AUTO_RAY_RESTRICTED face=%zu q=%d otherWall=%d requestedY=%.12g recoveredY=%.12g reason=%s\n",fi,q,other,wanted,a,code==1?"SHARP_CORNER":"COMPETING_WALL");
            if(verbose||!log.fp)std::printf("NODALS_AUTO_RAY_RESTRICTED face=%zu q=%d otherWall=%d requestedY=%.12g recoveredY=%.12g reason=%s\n",fi,q,other,wanted,a,code==1?"SHARP_CORNER":"COMPETING_WALL");safe=a;break;}
          previous=y;
        }
        hi=std::min(hi,safe);
      }
      // Leave a small margin inside an obstructed prefix, not inside a full ray.
      if(hi<wanted)hi*=1.-1e-6;
      useRay=hi>lo*1.01; // avoid nearly collapsed intervals
    }
    if(useRay){
      double faceW=0.;bool valid=true,omegaValid=true;
      std::size_t faceSegments=0,faceCapped=0,faceMaxSegments=0;
      for(int q=0;q<traceRays&&valid;++q){double cover=0.;int endCell=-1;
        std::vector<Segment> pieces;
        for(const auto&s:seg[q]){double a=std::max(lo,s.lo),b=std::min(hi,s.hi);if(!(b>a))continue;
          cover+=b-a;endCell=s.cell;pieces.push_back({s.cell,a,b});
        }
        const double err=std::abs(cover/(hi-lo)-1.);coverageErr=std::max(coverageErr,err);
        if(endCell<0||err>1e-8){valid=false;break;}
        const bool integrate=fitRays==12 || q==12;
        if(integrate){
        faceSegments+=pieces.size();faceMaxSegments=std::max(faceMaxSegments,pieces.size());
        const auto emit=[&](int cell,double y,double weight){
          Node p{};p.face=(int)fi;p.cell=cell;p.y=y;p.w=(fitRays==1?1.:HW12[q]/wsum)*weight;
          auto lam=locator.bary(cell,add(origin[q],mul(y,d)));
          for(int j=0;j<4;++j){p.l[j]=lam[j];if(!std::isfinite(lam[j])||lam[j]<-8*tol||lam[j]>1+8*tol)valid=false;}
          cache.nodes.push_back(p);faceW+=p.w;
        };
        if(budget>0&&(fitRays==1||pieces.size()*std::size_t(order)>std::size_t(budget))){
          // Composite GL2 on equal physical subintervals of the certified ray.
          // Each point is located in its actual traced tetrahedron. The geometry,
          // normalized face weights, endpoint and traction are unchanged.
          if(pieces.size()*std::size_t(order)>std::size_t(budget))++faceCapped;
          std::size_t j=0;const int panels=budget/2;
          const double invsqrt3=0.57735026918962576451;
          for(int k=0;k<panels;++k)for(int sign:{-1,1}){
            const double y=lo+(hi-lo)*(k+.5*(1.+sign*invsqrt3))/panels;
            while(j+1<pieces.size()&&y>pieces[j].hi)++j;
            if(y<pieces[j].lo||y>pieces[j].hi){valid=false;break;}
            emit(pieces[j].cell,y,1./budget);
          }
        }else{
          for(const auto&s:pieces)for(int k=0;k<order;++k)
            emit(s.cell,.5*(s.lo+s.hi)+.5*(s.hi-s.lo)*gx[k],.5*(s.hi-s.lo)*gw[k]/(hi-lo));
        }
        } // fitting nodes only; preserve Q12 endpoint geometry
        Node end{};end.face=(int)fi;end.cell=endCell;end.y=hi;
        auto lam=locator.bary(endCell,add(origin[q],mul(hi,d)));
        for(int j=0;j<4;++j){end.l[j]=lam[j];if(!std::isfinite(lam[j])||lam[j]<-8*tol||lam[j]>1+8*tol)valid=false;}
        if(q<12){
          out.endpoints[fi*12+q]=end;
          Node om=end;
          const double yo=std::min(hi,omegaPlus*nu/u);
          // Use the already certified prefix, including the region below lo.
          // Preserve the exact original record if the omega target equals hi.
          if(yo<hi){
            om.y=yo;om.cell=-1;
            for(const auto& s:seg[q])if(yo>=s.lo&&yo<=s.hi){om.cell=s.cell;break;}
            if(om.cell<0)omegaValid=false;
            else{
              const auto ol=locator.bary(om.cell,add(origin[q],mul(yo,d)));
              for(int j=0;j<4;++j){om.l[j]=ol[j];if(!std::isfinite(ol[j])||ol[j]<-8*tol||ol[j]>1+8*tol)omegaValid=false;}
            }
          }
          out.omegaPoints[fi*12+q]=om;
        }
      }
      if(valid&&!omegaValid){
        for(int q=0;q<12;++q)out.omegaPoints[fi*12+q]=out.endpoints[fi*12+q];
        std::printf("NODALS_AUTO_RAY_OMEGA_FALLBACK face=%zu reason=POINT_LOCATION_FAILED usingCertifiedUpperY=%.12g\n",fi,hi);
      }
      weightErr=std::max(weightErr,std::abs(faceW-1.));
      if(!valid||std::abs(faceW-1.)>1e-8){useRay=false;reason="QUADRATURE_OR_COVERAGE_FAILURE";cache.nodes.resize(begin);}
      else{acceptedSegments+=faceSegments;cappedRays+=faceCapped;maxSegments=std::max(maxSegments,faceMaxSegments);}
    }
    if(useRay){out.reportY[fi]=hi;if(hi<wanted){++clipped;clipArea+=f.area;if(log.fp)std::fprintf(log.fp,"NODALS_AUTO_RAY_CLIPPED face=%zu yMin=%.12g yMax=%.12g achievedUpperYplus=%.9g\n",fi,lo,hi,hi*u/nu);if(verbose||!log.fp)std::printf("NODALS_AUTO_RAY_CLIPPED face=%zu yMin=%.12g yMax=%.12g achievedUpperYplus=%.9g\n",fi,lo,hi,hi*u/nu);}else{++full;fullArea+=f.area;}}
    else{++cent;centArea+=f.area;out.reportY[fi]=-h;Node p{};p.face=(int)fi;p.cell=f.cell;p.y=h;p.w=1.;for(double&l:p.l)l=.25;cache.nodes.push_back(p);for(int q=0;q<12;++q){out.endpoints[fi*12+q]=p;out.omegaPoints[fi*12+q]=p;}
      if(!lagged.empty())std::printf("NODALS_AUTO_RAY_CENTROID face=%zu requestedY=%.12g recoveredY=%.12g centroidY=%.12g reason=%s\n",fi,wanted,hi,h,reason);}
    if(cache.nodes.size()>std::size_t(2147483647))throw std::runtime_error("AUTO_RAY node count overflow");
    cache.offsets.push_back((int)cache.nodes.size());
    if(!lagged.empty()&&((fi+1)%1000==0||fi+1==faces.size())){
      const double secs=std::chrono::duration<double>(std::chrono::steady_clock::now()-timeBegin).count();
      std::printf("NODALS_AUTO_RAY_PROGRESS faces=%zu/%zu restricted=%zu failed=%zu centroid=%zu nearestQueries=%zu seconds=%.3f\n",fi+1,faces.size(),restricted,failed,cent,nearestQueries,secs);
      if(log.fp)std::fflush(log.fp);std::fflush(stdout);
    }
  }
  std::printf("NODALS_AUTO_RAY_SUMMARY phase=%s faces=%zu full=%zu clipped=%zu centroid=%zu failedRays=%zu recoveredRays=%zu restrictedRays=%zu fullAreaPct=%.6g clippedAreaPct=%.6g centroidAreaPct=%.6g nodes=%zu attemptedCoverageErr=%.3g attemptedWeightErr=%.3g status=PASS\n",lagged.empty()?"INITIAL":"REFRESH",faces.size(),full,clipped,cent,failed,recovered,restricted,100*fullArea/area,100*clipArea/area,100*centArea/area,cache.nodes.size(),coverageErr,weightErr);
  std::printf("NODALS_AUTO_RAY_BUDGET budget=%d fitRays=%d certificationRays=%d acceptedSegments=%zu maxSegmentsPerRay=%zu cappedRays=%zu nodes=%zu\n",budget,fitRays,fitRays==1?13:12,acceptedSegments,maxSegments,cappedRays,cache.nodes.size());
  if(log.fp&&std::fflush(log.fp)!=0)std::printf("NODALS_AUTO_RAY_LOG_WARNING restriction log flush failed\n");
  const auto timeEnd=std::chrono::steady_clock::now();
  std::printf("NODALS_AUTO_RAY_GEOMETRY_TIMING neighbourhoodSeconds=%.6f treeSeconds=%.6f traceRestrictCacheSeconds=%.6f totalSeconds=%.6f nearestQueries=%zu sharpRestrictions=%zu competingRestrictions=%zu\n",
    std::chrono::duration<double>(timeNeighbours-timeBegin).count(),std::chrono::duration<double>(timeTrees-timeNeighbours).count(),std::chrono::duration<double>(timeEnd-timeTrees).count(),std::chrono::duration<double>(timeEnd-timeBegin).count(),nearestQueries,sharpRestrictions,competingRestrictions);
  std::fflush(stdout);return out;
}

// Persist only certified geometry, never flow values or fitted wall states.
// The active uTau CSV path is immutable for a scheduled sampling interval.
struct AutoRayCacheHash {
  std::uint64_t h=14695981039346656037ULL;
  void bytes(const void* p,std::size_t n){const unsigned char* b=static_cast<const unsigned char*>(p);for(std::size_t i=0;i<n;++i){h^=b[i];h*=1099511628211ULL;}}
  template<class T> void add(const T&v){bytes(&v,sizeof(v));}
  template<class T> void vec(const std::vector<T>&v){add(v.size());if(!v.empty())bytes(v.data(),v.size()*sizeof(T));}
};
inline std::uint64_t auto_ray_geometry_key(const HostMesh&M,const std::vector<TetFacePlan>&faces,
    const std::vector<AutoFaceGeometry>&geom,const std::vector<double>&lagged,
    double nu,double lo,double hi,int order,int maxCross,double tol,int budget,int fitRays,int bisect,double omegaPlus=0.){
  if(omegaPlus==0.)omegaPlus=hi;
  AutoRayCacheHash k;
  const char version[]="NODALS_AUTO_RAY_DISK_V2 " __DATE__ " " __TIME__;
  k.bytes(version,sizeof(version));
  k.add(nu);k.add(lo);k.add(hi);k.add(omegaPlus);k.add(order);k.add(maxCross);k.add(tol);k.add(budget);k.add(fitRays);k.add(bisect);
  k.add(M.points.size());for(const auto&p:M.points){k.add(double(p.x));k.add(double(p.y));k.add(double(p.z));}
  k.add(M.tets.size());for(const auto&t:M.tets)for(int j=0;j<4;++j)k.add(int(t.v[j]));
  k.add(faces.size());for(const auto&f:faces){k.add(int(f.cell));k.add(int(f.lf));k.add(double(f.area));for(int j=0;j<3;++j)k.add(double(f.n[j]));}
  k.add(geom.size());for(const auto&g:geom){k.add(g.centroidHeight);for(int j=0;j<3;++j){k.add(g.node[j]);k.add(g.wallNeighbours[j]);}k.add(g.sharpCorner);k.add(g.nearSharpCorner);}
  k.vec(lagged);return k.h;
}
inline std::uint64_t auto_ray_payload_hash(const AutoRayIntegralCache&c){
  AutoRayCacheHash h;h.vec(c.integral.nodes);h.vec(c.integral.offsets);h.vec(c.reportY);h.vec(c.endpoints);h.vec(c.omegaPoints);return h.h;
}
inline bool auto_ray_load_disk(const std::string&path,std::uint64_t key,std::size_t nf,std::size_t nt,double tol,AutoRayIntegralCache&out){
  using Node=::nodals::wall::rayfit::Node;
  std::ifstream in(path,std::ios::binary|std::ios::ate);if(!in)return false;
  const auto size=in.tellg();in.seekg(0);
  // Fixed header, then nodes, CSR offsets, signed report heights and Q12 endpoints.
  std::uint64_t hdr[8]{};in.read(reinterpret_cast<char*>(hdr),sizeof(hdr));
  if(!in||hdr[0]!=0x4e4f444152415932ULL||hdr[1]!=key||hdr[2]!=nf||hdr[3]>2147483647ULL||hdr[3]<nf||hdr[4]!=nf+1||hdr[5]!=12ULL*nf||hdr[6]!=sizeof(Node))return false;
  const std::uint64_t bytes=sizeof(hdr)+hdr[3]*sizeof(Node)+hdr[4]*sizeof(int)+nf*sizeof(double)+2*hdr[5]*sizeof(Node);
  if(size<0||static_cast<std::uint64_t>(size)!=bytes)return false;
  AutoRayIntegralCache c;c.integral.nodes.resize(hdr[3]);c.integral.offsets.resize(hdr[4]);c.reportY.resize(nf);c.endpoints.resize(hdr[5]);c.omegaPoints.resize(hdr[5]);
  const auto read=[&](auto&v){if(!v.empty())in.read(reinterpret_cast<char*>(v.data()),v.size()*sizeof(v[0]));};
  read(c.integral.nodes);read(c.integral.offsets);read(c.reportY);read(c.endpoints);read(c.omegaPoints);
  if(!in||auto_ray_payload_hash(c)!=hdr[7]||c.integral.offsets.front()!=0||c.integral.offsets.back()!=int(hdr[3]))return false;
  const auto validNode=[&](const Node&n,std::size_t f){
    if(n.face!=int(f)||n.cell<0||std::size_t(n.cell)>=nt||!std::isfinite(n.y)||n.y<=0||!std::isfinite(n.w))return false;
    double sum=0;for(double l:n.l){if(!std::isfinite(l)||l< -8*tol||l>1+8*tol)return false;sum+=l;}return std::abs(sum-1.)<1e-7;
  };
  for(std::size_t f=0;f<nf;++f){
    const int a=c.integral.offsets[f],b=c.integral.offsets[f+1];
    if(a<0||b<=a||std::uint64_t(b)>hdr[3]||!std::isfinite(c.reportY[f])||c.reportY[f]==0)return false;
    double w=0;for(int j=a;j<b;++j){const auto&n=c.integral.nodes[j];if(!validNode(n,f)||n.w<=0)return false;w+=n.w;}
    if(std::abs(w-1.)>1e-8)return false;
    for(int q=0;q<12;++q)if(!validNode(c.endpoints[12*f+q],f)||!validNode(c.omegaPoints[12*f+q],f)||c.omegaPoints[12*f+q].y>c.endpoints[12*f+q].y)return false;
  }
  out=std::move(c);return true;
}
inline bool auto_ray_save_disk(const std::string&path,std::uint64_t key,const AutoRayIntegralCache&c){
  using Node=::nodals::wall::rayfit::Node;
  const auto stamp=std::chrono::steady_clock::now().time_since_epoch().count();
  const std::string tmp=path+".tmp."+std::to_string(stamp);
  std::ofstream out(tmp,std::ios::binary|std::ios::trunc);if(!out)return false;
  const std::uint64_t hdr[]={0x4e4f444152415932ULL,key,c.reportY.size(),c.integral.nodes.size(),c.integral.offsets.size(),c.endpoints.size(),sizeof(Node),auto_ray_payload_hash(c)};
  out.write(reinterpret_cast<const char*>(hdr),sizeof(hdr));
  const auto write=[&](const auto&v){if(!v.empty())out.write(reinterpret_cast<const char*>(v.data()),v.size()*sizeof(v[0]));};
  write(c.integral.nodes);write(c.integral.offsets);write(c.reportY);write(c.endpoints);write(c.omegaPoints);out.close();
  if(!out||std::rename(tmp.c_str(),path.c_str())!=0){std::remove(tmp.c_str());return false;}return true;
}
inline AutoRayIntegralCache load_or_build_tet_wall_auto_ray_cache(const HostMesh&M,
    const std::vector<TetFacePlan>&faces,const std::vector<AutoFaceGeometry>&geom,
    const std::vector<double>&lagged,double nu,double lo,double hi,int order,int maxCross,double tol,int budget,int fitRays,const char*csv,double omegaPlus=0.){
  if(omegaPlus==0.)omegaPlus=hi;
  const auto build=[&](){return build_tet_wall_auto_ray_cache(M,faces,geom,lagged,nu,lo,hi,order,maxCross,tol,budget,fitRays,omegaPlus);};
  const char* enabled=std::getenv("NODALS_AUTO_RAY_DISK_CACHE");
  if(lagged.empty()||!csv||!*csv||(enabled&&std::string(enabled)=="0"))return build();
  int bisect=8;if(const char* raw=std::getenv("NODALS_AUTO_RAY_RESTRICT_BISECTIONS"))bisect=std::stoi(raw);
  if(bisect<1||bisect>32)throw std::runtime_error("AUTO_RAY restrict bisections must be 1..32");
  const auto start=std::chrono::steady_clock::now();
  const auto key=auto_ray_geometry_key(M,faces,geom,lagged,nu,lo,hi,order,maxCross,tol,budget,fitRays,bisect,omegaPlus);
  const std::string path=std::string(csv)+".raycache.v2";
  AutoRayIntegralCache c;
  if(auto_ray_load_disk(path,key,faces.size(),M.tets.size(),tol,c)){
    std::printf("NODALS_AUTO_RAY_CACHE_HIT source=%s faces=%zu nodes=%zu nearestQueries=0 seconds=%.6f path=%s\n",csv,faces.size(),c.integral.nodes.size(),std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count(),path.c_str());std::fflush(stdout);return c;
  }
  std::printf("NODALS_AUTO_RAY_CACHE_MISS source=%s reason=missing_changed_or_invalid path=%s\n",csv,path.c_str());std::fflush(stdout);
  c=build();
  const bool saved=auto_ray_save_disk(path,key,c);
  std::printf("NODALS_AUTO_RAY_CACHE_%s nodes=%zu path=%s\n",saved?"SAVED":"SAVE_WARNING",c.integral.nodes.size(),path.c_str());std::fflush(stdout);return c;
}
