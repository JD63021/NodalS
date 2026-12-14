"""Compile exact original momentum arm, with direct omega scalar changes only."""
import os,subprocess,ctypes as ct
from pathlib import Path
ROOT=Path(__file__).resolve().parent

def build(arm,backend):
    if arm not in ('full32','full32_direct','full32_wall_split'):raise ValueError('A9 supports full32 arms; got '+arm)
    if backend not in ('cpu','gpu'):raise ValueError(backend)
    src=ROOT/'src_a9_omega';out=ROOT/'build'/('librans_a9_omega_'+arm+('_cpu' if backend=='cpu' else '')+'.so')
    flags=['-DNODALS_BF3_LR','-DNODALS_BF3_STAB','-DNODALS_BF3_FULL32']
    if arm!='full32':flags+=['-DNODALS_SCALAR_DIRECT']
    if arm=='full32_wall_split':flags+=['-DNODALS_WALL_SPLIT']
    files=[p for p in src.rglob('*') if p.is_file()]+[p for p in (ROOT/'vendor').rglob('*') if p.is_file()]+list((ROOT.parent/'src').rglob('*.inc'))+list((ROOT.parent/'vendor').rglob('*.inc'))
    if not out.exists() or out.stat().st_mtime<max(p.stat().st_mtime for p in files):
        cmd=([os.environ.get('NVCC','nvcc'),'-std=c++17','-O3','-arch='+os.environ.get('CUDA_ARCH','sm_86'),'-x','cu','-shared','-Xcompiler=-fPIC'] if backend=='gpu' else [os.environ.get('CXX','g++'),'-std=c++17','-O3','-shared','-fPIC'])
        print('A9_BUILD',arm,backend,flush=True);subprocess.run([*cmd,'-I'+str(ROOT.parent/'src'),'-I'+str(ROOT.parent/'vendor/nodals_amg'),*flags,str(src/'rans_native.cpp'),'-o',str(out)],cwd=ROOT,check=True)
    lib=ct.CDLL(str(out));assert lib.rans_a9_direct_omega()==1 and lib.rans_is_cuda()==int(backend=='gpu')
    return out

def ensure_native_variant(backend):
    return build(os.environ.get('NODALS_BF3_MOMENTS','stabilized'),backend)
