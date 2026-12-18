"""Build the imported wall-SST native variants without modifying existing libraries."""
import os, subprocess, sys, hashlib, json
from pathlib import Path
ROOT=Path(__file__).resolve().parent
PARENT=ROOT.parent
BUILD=ROOT/'build'

def compile_if_changed(output,cmd,deps):
    output=Path(output)
    signature=hashlib.sha256(json.dumps(cmd).encode())
    for p in sorted(set(map(Path,deps))):
        if p.is_file():signature.update(str(p).encode());signature.update(p.read_bytes())
    stamp=output.with_suffix(output.suffix+'.sha256')
    digest=signature.hexdigest()
    if output.is_file() and stamp.is_file() and stamp.read_text()==digest:return False
    print('WALL_SST_BUILD',output.name,flush=True)
    temp=output.with_suffix(output.suffix+'.tmp')
    subprocess.run([*cmd,'-o',str(temp)],cwd=ROOT,check=True)
    temp.replace(output);stamp.write_text(digest);return True

def prepare(cfg,casefile):
    BUILD.mkdir(exist_ok=True)
    cxx=os.environ.get('CXX','g++');nvcc=os.environ.get('NVCC','nvcc');arch=os.environ.get('CUDA_ARCH','sm_86')
    common=[cxx,'-std=c++17','-O3','-shared','-fPIC']
    gpu=[nvcc,'-std=c++17','-O3','-arch='+arch,'-x','cu','-shared','-Xcompiler=-fPIC']
    src=PARENT/'src';vendor=PARENT/'vendor';incs=[src/'pmis_session.inc',vendor/'nodals_amg/hybrid_cf_overload.inc']
    for p in incs:
        if not p.is_file():raise FileNotFoundError('Required published source include missing: '+str(p))
    deps=[*src.rglob('*'),*vendor.rglob('*')]
    compile_if_changed(BUILD/'libsimple.so',gpu+['-Xcompiler=-pthread','-DSMP_PMIS',str(src/'simple_native.cpp')],deps)
    compile_if_changed(BUILD/'libhostcsr.so',common+['-ffp-contract=off','-fopenmp',str(src/'host_csr.cpp')],[src/'host_csr.cpp'])
    vs=ROOT/'src_a4_adaptive'
    compile_if_changed(BUILD/'libdistance.so',common+['-fopenmp',str(vs/'wall_distance.cpp')],list(vs.glob('*.hpp'))+[vs/'wall_distance.cpp'])
    for n in ('a4','a7'):
        p=ROOT/(n+'_adaptive_sampler.cpp')
        changed=compile_if_changed(BUILD/('lib'+n+'_adaptive_sampler.so'),common+['-fopenmp',str(p)],[p])
        if changed:(BUILD/'sampler_audit.ok').unlink(missing_ok=True)
    if not (BUILD/'sampler_audit.ok').is_file():
        for p in ('AUDIT_A4_ADAPTIVE.py','AUDIT_A7.py','AUDIT_TARGET_SELECTION.py'):
            subprocess.run([sys.executable,str(ROOT/p)],cwd=ROOT,check=True)
        (BUILD/'sampler_audit.ok').touch()
    for name,header in [('tau','src_a4_adaptive'),('omega','src_a9_omega')]:
        source=ROOT/'AUDIT_WALL_MODE.cpp'
        audit_source=BUILD/('audit_wall_mode_'+name+'.cpp')
        body=source.read_text().replace('src_a4_adaptive/tet_assembly.hpp',header+'/tet_assembly.hpp')
        if not audit_source.exists() or audit_source.read_text()!=body:audit_source.write_text(body)
        output=BUILD/('audit_wall_mode_'+name)
        if compile_if_changed(output,[cxx,'-std=c++17','-O2','-I'+str(ROOT),str(audit_source)], [audit_source,* (ROOT/header).glob('*.hpp')]):subprocess.run([str(output)],check=True)
    arm='full32_direct' if cfg['scalar_reconstruction']=='direct' else 'full32'
    if cfg.get('wall_profile','fused')=='split':arm='full32_wall_split'
    os.environ['NODALS_BF3_MOMENTS']=arm
    if cfg['turbulence_model']=='komega_sst':
        from a9_native_build import build
        lib=build(arm,'gpu'); audit=BUILD/(lib.name+'.audit.ok')
        if not audit.exists() or audit.stat().st_mtime<lib.stat().st_mtime:
            subprocess.run([sys.executable,str(ROOT/'AUDIT_A12_OMEGA.py'),str(casefile)],cwd=ROOT,check=True)
            audit.touch()
    else:
        from a4_adaptive import ensure_native_variant
        ensure_native_variant('gpu')
    if cfg.get('scalar_preconditioner')=='mcfgs':
        p=ROOT/'a4_scalar_fgs.cpp';compile_if_changed(BUILD/'liba4_scalar_fgs_gpu.so',gpu+[str(p),'-lcublas'],[p])
