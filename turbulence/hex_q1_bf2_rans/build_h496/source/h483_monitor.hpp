#pragma once
// Physical monitoring uses mapped 3x3 face quadrature, like the inlet/outlet audit.
struct H483Monitor {
 std::vector<std::pair<int,double>> weights[2]; double area[2]{},ub;
 std::ofstream file;
 H483Monitor(const Mesh&m,const std::string&out,double U):ub(U),file(out+"/physical_history.csv"){
  if(!file)throw std::runtime_error("H483 history open failed");
  std::vector<double> a[2];for(auto&v:a)v.resize(m.x.size());
  for(const auto&f:m.f)if(f.tag==1||f.tag==2){int t=f.tag-1;const auto&h=m.h[f.owner];V X[8];for(int i=0;i<8;i++)X[i]=m.x[h[i]];
   for(int i=0;i<3;i++)for(int j=0;j<3;j++){V r{};r[f.axis]=f.sign;r[(f.axis+1)%3]=gp[i];r[(f.axis+2)%3]=gp[j];Q q;if(!geometry(X,r,q))throw std::runtime_error("H483 bad boundary geometry");V n{};for(int d=0;d<3;d++)n[d]=q.I[f.axis][d];double w=gw[i]*gw[j]*q.det*sqrt(dot(n,n));area[t]+=w;for(int k=0;k<8;k++)a[t][h[k]]+=w*q.N[k];}}
  for(int t=0;t<2;t++){if(!(area[t]>0))throw std::runtime_error("H483 missing inlet/outlet");for(size_t i=0;i<a[t].size();i++)if(a[t][i]!=0)weights[t].emplace_back(i,a[t][i]/area[t]);}
  file<<"iteration,momentum,continuity,k,omega_or_tau,change,p_in,p_out,delta_p,wall_drag_magnitude,mean_wall_shear,cf_area_mean,yplus_mean\n"<<std::setprecision(17);
 }
 void record(int it,double mom,double cont,double kr,double wr,double change,const Vec&p,Walls4&W){double ps[2]{};for(int t=0;t<2;t++)for(auto x:weights[t])ps[t]+=x.second*p[x.first];auto ws=W.state.get();double drag=0,areaW=0,yp=0;for(size_t i=0;i<ws.size();i++){auto g=W.host[i];auto z=ws[i];V tr=z.traction3;if(g.warped){tr=V{};for(int a=0;a<3;a++)for(int j=0;j<4;j++)for(int d=0;d<3;d++)tr[a]+=g.tLoad[(4*a+j)*3+d]*z.traction3[d]/g.area;}drag+=g.area*sqrt(dot(tr,tr));areaW+=g.area;yp+=g.area*z.yp;}if(!(areaW>0))throw std::runtime_error("H483 no wall area");double dp=ps[0]-ps[1],shear=drag/areaW,cf=2*shear/(ub*ub);file<<it<<','<<mom<<','<<cont<<','<<kr<<','<<wr<<','<<change<<','<<ps[0]<<','<<ps[1]<<','<<dp<<','<<drag<<','<<shear<<','<<cf<<','<<yp/areaW<<std::endl;if(!file)throw std::runtime_error("H483 history write failed");std::cout<<"H483_PHYSICAL it="<<it<<" deltaP="<<dp<<" wallDrag="<<drag<<" meanShear="<<shear<<" Cf="<<cf<<" yplus="<<yp/areaW<<std::endl;}
};
inline void h483_vtu(const std::string&path,const Mesh&m,const std::vector<V>&v,const Vec&p,const Vec&k,const Vec&w,const Vec&nut,bool rec){
 std::ofstream f(path);if(!f)throw std::runtime_error("H483 VTU open failed");f<<std::setprecision(17)<<"<?xml version=\"1.0\"?>\n<VTKFile type=\"UnstructuredGrid\" version=\"0.1\" byte_order=\"LittleEndian\"><UnstructuredGrid><Piece NumberOfPoints=\""<<m.x.size()<<"\" NumberOfCells=\""<<m.h.size()<<"\">\n<PointData Vectors=\"velocity_Q1_vertex\">\n";
 auto scalar=[&](const char*name,const Vec&a){f<<"<DataArray type=\"Float64\" Name=\""<<name<<"\" format=\"ascii\">\n";for(double x:a)f<<x<<'\n';f<<"</DataArray>\n";};
 f<<"<DataArray type=\"Float64\" Name=\"velocity_Q1_vertex\" NumberOfComponents=\"3\" format=\"ascii\">\n";for(auto x:v)f<<x[0]<<' '<<x[1]<<' '<<x[2]<<'\n';f<<"</DataArray>\n";scalar("kinematic_pressure",p);scalar("k",k);scalar(rec?"tau":"omega",w);scalar("nut_projected",nut);f<<"</PointData><Points><DataArray type=\"Float64\" NumberOfComponents=\"3\" format=\"ascii\">\n";for(auto x:m.x)f<<x[0]<<' '<<x[1]<<' '<<x[2]<<'\n';f<<"</DataArray></Points><Cells><DataArray type=\"Int64\" Name=\"connectivity\" format=\"ascii\">\n";for(auto h:m.h){for(int i:h)f<<i<<' ';f<<'\n';}f<<"</DataArray><DataArray type=\"Int64\" Name=\"offsets\" format=\"ascii\">\n";for(size_t i=1;i<=m.h.size();i++)f<<8*i<<'\n';f<<"</DataArray><DataArray type=\"UInt8\" Name=\"types\" format=\"ascii\">\n";for(size_t i=0;i<m.h.size();i++)f<<"12\n";f<<"</DataArray></Cells></Piece></UnstructuredGrid></VTKFile>\n";f.close();if(!f)throw std::runtime_error("H483 VTU write failed");
}
