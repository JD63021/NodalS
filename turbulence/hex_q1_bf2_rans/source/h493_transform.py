#!/usr/bin/env python3
"""Add a fixed 5x25 SUPG continuation schedule to the H492 host driver."""
from pathlib import Path
p=Path('build_h493/source/pcd_export.cpp');s=p.read_text()
def replace(a,b):
 global s
 if s.count(a)!=1:raise RuntimeError(f'Unexpected H492 source: {a[:90]} ({s.count(a)} occurrences)')
 s=s.replace(a,b)
replace('#include "h483_monitor.hpp"','#include "h483_monitor.hpp"\n#include <sstream>\n')
replace('std::cout<<"H483_STABILIZATION supg_tau_scale="', '''std::vector<double> h493_scales;
 if(const char* raw=std::getenv("H493_SUPG_SCHEDULE")){
   std::string line(raw);std::replace(line.begin(),line.end(),',',' ');std::istringstream input(line);double value;
   while(input>>value){if(!std::isfinite(value)||value<0)throw std::runtime_error("invalid H493 scale");h493_scales.push_back(value);}
   if(!input.eof()||h493_scales.size()!=5||h493_scales[0]!=1.)throw std::runtime_error("H493 requires exactly five nonnegative SUPG scales starting at 1");
   if(std::getenv("H458_RESTART")||!std::getenv("H483_FORCE_OUTER")||std::stoi(argv[6])!=125||!std::getenv("MOMENTUM_SUPG")||std::getenv("SUPG_PRECOND_ONLY")||!h492_skip_legacy())throw std::runtime_error("H493 requires fresh native H492 run, full momentum SUPG, 125 forced updates");
   h483_tau_scale=h493_scales[0];
   std::cout<<"H493_STAGE_BEGIN stage=1 first_update=1 last_update=25 supg="<<h483_tau_scale<<" pspg="<<h483_pspg_tau_scale<<std::endl;
 }
 std::cout<<"H483_STABILIZATION supg_tau_scale="''')
replace('if((!fixedOuter&&std::max({flow,kr,wr,change})<=o.outer)||it==maxouter)break;', '''if(!h493_scales.empty()&&it>0&&it%25==0){
   int stage=it/25;
   std::cout<<"H493_STAGE_END stage="<<stage<<" it="<<it<<" supg="<<h483_tau_scale<<" pspg="<<h483_pspg_tau_scale<<" momentum="<<mom<<" continuity="<<cont<<" k="<<kr<<" tau="<<wr<<" change="<<change<<" target_met="<<(std::max({flow,kr,wr,change})<=o.outer)<<std::endl;
   if(stage<5){double next=h493_scales.at(stage);std::cout<<"H493_STAGE_BEGIN stage="<<stage+1<<" first_update="<<it+1<<" last_update="<<it+25<<" supg="<<next<<" pspg="<<h483_pspg_tau_scale<<std::endl;
     if(next!=h483_tau_scale){h483_tau_scale=next;{H471Timer tt{"H493_supg_switch_assembly"};P.assemble();}double switched=P.residual();std::cout<<"H493_SWITCH_RESIDUAL it="<<it<<" flow="<<switched<<" momentum="<<norm(P.ru,P.sum)/P.bn0<<" continuity="<<norm(P.rp,P.sum)/P.bn1<<std::endl;}
   }
 }
 if((!fixedOuter&&std::max({flow,kr,wr,change})<=o.outer)||it==maxouter)break;''')
p.write_text(s)
