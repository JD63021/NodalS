"""Extract unchanged arbitrary-CSR PMIS / HybridAMG algorithms, excluding mesh-bound wrappers."""
from pathlib import Path
import re, shutil
base=Path('vendor/upstream/gpu/serial_cuda'); dst=Path('vendor/nodals_amg'); dst.mkdir(parents=True,exist_ok=True)
for name in ('foam_mesh_g2.hpp','g2_host.hpp','g3_host.hpp','g4_host.hpp','g5_sa_host.hpp'):
    shutil.copyfile(base/name,dst/name)
s=(base/'g8_cf_hierarchy_host.hpp').read_text().replace('#include "h2b_fine_csr.cuh"','')
a=s.index('inline CSRHost g8_build_exact_fine_csr('); b=s.index('inline G8CFSplit g8_build_pmis_split_reference',a);s=s[:a]+s[b:]
s=s[:s.index('inline SAHierarchyHost build_cf_hierarchy(')]+'\n} // namespace nodals_gpu\n'
(dst/'g8_cf_hierarchy_host.hpp').write_text(s)
shutil.copyfile(base/'hybrid_hxt5b/hybrid_cf_overload.inc',dst/'hybrid_cf_overload.inc')
s=(base/'hybrid_hxt5b/hybrid_amg.cuh').read_text().replace('../g8_cf_hierarchy_host.hpp','g8_cf_hierarchy_host.hpp')
a=s.index('inline double hxc_host_schur_entry(');b=s.index('template<class T>\n__global__ void refresh_schur_kernel',a);s=s[:a]+s[b:]
a=s.index('  void refresh(const hxt4a::BDevice<T>&B,const T*rau){');b=s.index('\n  }\n};',a);s=s[:a]+s[b+4:]
s=s.replace('  void refresh(const hxt4a::BDevice<T>&B,const T*rau){fine.refresh(B,rau);}', '')
s=s[:s.index('template<class T,class Action>')]+'\n} // namespace hxt4c\n'
assert 'hxt3a::' not in s and 'hxt4a::' not in s
(dst/'hybrid_amg.cuh').write_text(s)
print('Imported original PMIS and HybridAMG from pinned NodalS source')
