#!/usr/bin/env python3
import os,sys,runpy,pathlib,configparser
root=pathlib.Path(__file__).resolve().parent;os.chdir(root)
if len(sys.argv)!=2:raise SystemExit('usage: python3 RUN_H493.py cases/NAME.case')
c=configparser.ConfigParser();c.read(sys.argv[1]);s=c['pcd'];backend=os.getenv('H470_BACKEND','cuda')
if backend not in ('cuda','host'):raise ValueError('H470_BACKEND must be cuda or host')
os.environ['H470_BACKEND']=backend;os.environ['H470_LIB']=str(root/f'libh483_volume_{backend}.so');os.environ['H470_AUDIT_CALLS']=s.get('volume_audit_calls','3')
os.environ['H470C_LIB']=str(root/f'libh491_aux_{backend}.so');os.environ['H470C_AUDIT_CALLS']=s.get('pressure_audit_calls','3')
os.environ['H471A_LIB']=str(root/f'libh481_wall_{backend}.so');os.environ['H471A_AUDIT_CALLS']=s.get('wall_sst_audit_calls','3')
os.environ['H471B_LIB']=str(root/f'libh478_scalar_{backend}.so');os.environ['H471B_AUDIT_CALLS']=s.get('scalar_audit_calls','3')
for key,var,default in [('cache_static_operators','H473_CACHE_STATIC',True),('mixed_quadrature','H473_MIXED',False)]:
 os.environ.pop(var,None)
 if s.getboolean(key,default):os.environ[var]='1'
if s.getboolean('mixed_quadrature',False):
 if not s.getboolean('cache_static_operators',True):raise ValueError('mixed quadrature requires cached constant grad-div (27 points)')
 if not s.getboolean('general_geometry',False):raise ValueError('mixed quadrature requires cached general wall distance')
 for key in ('H470_AUDIT_CALLS','H470C_AUDIT_CALLS','H471A_AUDIT_CALLS','H471B_AUDIT_CALLS'):os.environ[key]='0'
 print('H473 mixed nonlinear rule: interior 8, BF2 27; uniform CPU matrix parity audits disabled; scalar residual audits retained',flush=True)
for key,var,default in [('geometry_cache_mib','H473C_GEOM_MIB',128),('pressure_geometry_cache_mib','H473C_AUX_MIB',32)]:
 value=s.getfloat(key,default)
 if not 0<=value<=16384:raise ValueError(key+' must be between 0 and 16384 MiB')
 os.environ[var]=str(value)
for key,var,default in [('volume_scatter_mib','H474_VOLUME_SCATTER_MIB',64),('pressure_scatter_mib','H474_PRESSURE_SCATTER_MIB',32),('scalar_scatter_mib','H474_SCALAR_SCATTER_MIB',32)]:
 value=s.getfloat(key,default)
 if not 0<=value<=16384:raise ValueError(key+' must be between 0 and 16384 MiB')
 os.environ[var]=str(value)
interval=s.getint('schur_rebuild_interval',0)
if interval<0:raise ValueError('schur_rebuild_interval must be >=0')
os.environ['H474_SCHUR_REBUILD_INTERVAL']=str(interval)
os.environ['H474_SCHUR_REBUILD_ON_MISS']='1' if s.getboolean('schur_rebuild_on_miss',False) else '0'
os.environ['H469_BACKEND']=backend
os.environ['OPENBLAS_NUM_THREADS']='1';os.environ['OMP_NUM_THREADS']='1'
os.environ['H472_LIB']=str(root/f'libh479_pcd_{backend}.so');os.environ['H472_LINEAR_RTOL']=s['linear_rtol']
if s.get('momentum_precond')!='block_true' or s.getfloat('pcd_inner_rtol',0)!=0 or s.get('schur_mode') not in ('insidefinal','postline') or s.get('aux_smoother')!='jacobi' or s.get('schur_smoother')!='sgs' or s.get('pcd_frame_file','').strip() or s.getboolean('diagnostic_frozen_lu',False) or s.getboolean('momentum_only',False):raise ValueError('H472A supports H469 native PCD configuration only')
for key,var in [('direct_pressure_handoff','H475_DIRECT_F'),('device_block_inverse','H475_DEVICE_BLOCKS')]:
 os.environ.pop(var,None)
 if s.getboolean(key,True):os.environ[var]='1'
for key,var in [('direct_momentum_handoff','H476_DIRECT_MOMENTUM'),('skip_legacy_schur','H476_SKIP_LEGACY_SCHUR')]:
 os.environ.pop(var,None)
 if s.getboolean(key,True):os.environ[var]='1'
if s.getboolean('direct_momentum_handoff',True) and not s.getboolean('device_block_inverse',True):raise ValueError('H476 direct momentum requires device_block_inverse')
for key,var in [('device_field_updates','H477_FIELDS'),('batched_krylov','H478_BATCHED')]:
 os.environ.pop(var,None)
 if s.getboolean(key,True):os.environ[var]='1'
if s.getboolean('device_field_updates',True):
 if any(int(os.environ[key]) for key in ('H470_AUDIT_CALLS','H470C_AUDIT_CALLS','H471A_AUDIT_CALLS','H471B_AUDIT_CALLS')):raise ValueError('H477 shared fields require audit-free assembly; independent residual checks remain enabled')
 if not s.getboolean('general_geometry',False) or s.get('wall_normal_mode')!='bf2_integrated':raise ValueError('H477 requires general BF2 geometry')
for key,var in [('fp32_momentum','H479_MOMENTUM'),('fp32_amg','H479_AMG')]:
 os.environ.pop(var,None)
 if s.getboolean(key,True):os.environ[var]='1'
profile=s.get('inlet_profile','uniform').lower()
if profile not in ('uniform','power','mapped_q1'):raise ValueError('inlet_profile must be uniform, power or mapped_q1')
for key in ('H481_POWER','H481_ENAYET_START','H484_MAPPED'):os.environ.pop(key,None)
if profile=='mapped_q1':
 if (root/'build_h491/DEVELOPED_INLET_ID.json').read_bytes()!=(root/'build_h492/DEVELOPED_INLET_ID.json').read_bytes():raise ValueError('H491 auxiliary inlet changed; rebuild H492 driver')
 if not (root/'build_h492/DEVELOPED_INLET_ID.json').is_file():raise ValueError('Build the developed inlet first')
 if (root/'source/h491_developed.json').read_bytes()!=(root/'build_h492/DEVELOPED_INLET_ID.json').read_bytes():raise ValueError('Developed inlet changed: rebuild H491 stitch')
 if not s.getboolean('general_geometry',False):raise ValueError('mapped_q1 requires general_geometry')
 if s.getint('nonlinear_gauss_order',3)!=3:raise ValueError('mapped_q1 uses the 3x3 inlet quadrature')
 os.environ['H484_MAPPED']='1'
if profile=='power':
 if not s.getboolean('general_geometry',False):raise ValueError('power inlet requires general_geometry')
 os.environ['H481_POWER']=s.get('inlet_power_denominator','7')
for key,var,default in [('inlet_radius','H481_RADIUS','.5'),('inlet_bulk_velocity','H481_BULK','1'),('inlet_turbulence_intensity','H481_INTENSITY','.05'),('inlet_turbulence_length','H481_LENGTH','.07'),('wall_distance_tolerance','H481_DISTANCE_TOL','2e-5'),('bend_radius','H481_BEND_RADIUS','2.8')]:
 value=s.getfloat(key,float(default))
 if not 0<value<float('inf'):raise ValueError(key+' must be finite and positive')
 os.environ[var]=str(value)
if profile=='uniform' and float(os.environ['H481_BULK'])!=1.:raise ValueError('uniform profile retains unit bulk velocity; use power for other values')
if s.getboolean('enayet_tangent_initialization',False):os.environ['H481_ENAYET_START']='1'
tau=s.getfloat('tau_scale',1.)
if not 0<=tau<float('inf'):raise ValueError('tau_scale (SUPG) must be finite and nonnegative')
pspg=s.getfloat('pspg_tau_scale',1.)
if not 0<pspg<float('inf'):raise ValueError('pspg_tau_scale must be finite and positive')
os.environ['H483_TAU_SCALE']=str(tau)
os.environ['H483_PSPG_TAU_SCALE']=str(pspg)
os.environ.pop('H483_FORCE_OUTER',None)
os.environ.pop('PCD_HISTORY',None)
if s.getboolean('force_outer_iterations',True):os.environ['H483_FORCE_OUTER']='1'
print(f'H492_BACKEND {backend}: in-process PCD, direct final momentum handoff and optional legacy Schur skip; host mirrors retained',flush=True)
# H493 is an independent experiment, not a change to H492.
values=[float(x.strip()) for x in s['supg_tau_schedule'].split(',')]
if len(values)!=5 or values[0]!=1 or any(not 0<=x<float('inf') for x in values):raise ValueError('supg_tau_schedule needs five finite nonnegative numbers; first=1')
if s.getint('max_outer')!=125 or s.getint('checkpoint_interval')!=25 or not s.getboolean('force_outer_iterations') or s.get('restart_from','').strip():raise ValueError('H493 requires 125 forced updates, checkpoint_interval=25 and fresh start')
if not s.getboolean('momentum_supg') or not s.getboolean('skip_legacy_schur'):raise ValueError('H493 requires momentum_supg=true and skip_legacy_schur=true')
os.environ['H493_SUPG_SCHEDULE']=','.join(map(str,values));os.environ['H483_TAU_SCALE']='1.0'
print('H493 SUPG schedule',values,'25 updates each; PSPG fixed',pspg,flush=True)
runpy.run_path(str(root/'RUN_50D_H493.py'),run_name='__main__')
