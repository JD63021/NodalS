#pragma once
#include "hex_geometry.hpp"
#include <array>
#include <vector>
#include <map>
#include <fstream>
#include <sstream>
#include <algorithm>
#include <stdexcept>
#include <string>
namespace hx {
using Hex=std::array<int,8>;using Quad=std::array<int,4>;
struct Face{Quad nodes;int tag,owner=-1,axis=-1,sign=0;};
struct Mesh{std::vector<V> x;std::vector<Hex> h;std::vector<Face> f;};
inline void topology(Mesh&m){
 const int faces[6][4]={{0,3,7,4},{1,2,6,5},{0,1,5,4},{3,2,6,7},{0,1,2,3},{4,5,6,7}};
 std::map<Quad,std::pair<int,int>> own;std::map<Quad,int> count;
 for(int e=0;e<(int)m.h.size();e++)for(int f=0;f<6;f++){Quad k;for(int i=0;i<4;i++)k[i]=m.h[e][faces[f][i]];std::sort(k.begin(),k.end());own[k]={e,f};if(++count[k]>2)throw std::runtime_error("nonmanifold hex face");}
 for(auto& f:m.f){auto k=f.nodes;std::sort(k.begin(),k.end());if(count[k]!=1)throw std::runtime_error("boundary not exterior or duplicate");auto p=own.at(k);f.owner=p.first;f.axis=p.second/2;f.sign=p.second%2?1:-1;count[k]=0;}
 for(auto p:count)if(p.second==1)throw std::runtime_error("untagged exterior face");
}
inline Mesh read_mesh(const std::string& path){std::ifstream in(path);if(!in)throw std::runtime_error("mesh open failed");Mesh m;std::map<int,int> ids;std::string line;bool fmt=false;
 while(std::getline(in,line)){
 if(line=="$MeshFormat"){std::getline(in,line);std::istringstream s(line);double v;int b,d;s>>v>>b>>d;if(v!=2.2||b!=0||d!=8)throw std::runtime_error("require Gmsh 2.2 ASCII");fmt=true;}
 if(line=="$Nodes"){int n;in>>n;for(int i=0;i<n;i++){int id;V p;in>>id>>p[0]>>p[1]>>p[2];if(!ids.emplace(id,i).second)throw std::runtime_error("duplicate node");m.x.push_back(p);}std::getline(in,line);}
 if(line=="$Elements"){int n;in>>n;std::getline(in,line);for(int i=0;i<n;i++){std::getline(in,line);std::istringstream s(line);int id,t,nt,tag=0,v;s>>id>>t>>nt;for(int j=0;j<nt;j++){s>>v;if(j==0)tag=v;}if(t==5){Hex h;for(auto& a:h){if(!(s>>v))throw std::runtime_error("bad hex");a=ids.at(v);}if(tag!=4)throw std::runtime_error("expected fluid tag 4");m.h.push_back(h);}else if(t==3){Face f;f.tag=tag;for(auto& a:f.nodes){if(!(s>>v))throw std::runtime_error("bad quad");a=ids.at(v);}if(tag<1||tag>3)throw std::runtime_error("unsupported boundary tag");m.f.push_back(f);}else if(t!=1&&t!=15)throw std::runtime_error("unsupported element type");}}
 }
 if(!fmt||m.h.empty()||m.x.empty()||m.f.empty())throw std::runtime_error("incomplete mesh");
 topology(m);return m;
}
}
