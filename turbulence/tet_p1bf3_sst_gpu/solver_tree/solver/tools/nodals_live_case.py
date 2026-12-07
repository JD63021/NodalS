#!/usr/bin/env python3
"""Checkpoint-driven NodalS case reload (no CUDA modifications).

At the end of each *completed* Stage31 checkpoint, launch the next native
segment with a fresh, auditable snapshot of the operator-edited .case.
The original .case and the original run outputs are never modified.

The complete checkpoint stores BF3 U, P0 p, masked-P1 k/omega and mean nut.
Derived matrices/AMG/preconditioner are rebuilt on restart. This is a warm
restart, not an identical continuation of one continuously running process.
"""
from __future__ import annotations
import argparse
import configparser
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time

CHK_RE = re.compile(r'NODALS_STAGE31_STATE_it([0-9]+)\.ckpt$')
STAGE_RE = re.compile(r'^stage_(\d+)_(\d+)$')


def report(key: str, value) -> None:
    print(f'{key}={value}', flush=True)


def read_case(path: Path) -> configparser.ConfigParser:
    cp = configparser.ConfigParser(interpolation=None, inline_comment_prefixes=('#', ';'), strict=True)
    # Atomic editor saves are common; retry brief partial writes.
    for attempt in range(5):
        try:
            cp = configparser.ConfigParser(interpolation=None, inline_comment_prefixes=('#', ';'), strict=True)
            cp.read_string(path.read_text(encoding='utf-8'))
            for name in ('mesh', 'physics', 'inlet.main', 'simple', 'sst', 'solver.u'):
                if not cp.has_section(name):
                    raise ValueError(f'Missing [{name}] in {path}')
            return cp
        except (OSError, ValueError, configparser.Error):
            if attempt == 4:
                raise
            time.sleep(0.25)
    raise AssertionError('unreachable')


def get(cp: configparser.ConfigParser, section: str, key: str, default: str) -> str:
    return cp.get(section, key, fallback=default).strip()


def check_int(cp, section, key, default, lower=1):
    n = int(get(cp, section, key, str(default)))
    if n < lower:
        raise ValueError(f'{section}.{key} must be >= {lower}')
    return n


def enabled(cp, section, key, default='false'):
    s = get(cp, section, key, default).lower()
    if s not in ('1', '0', 'yes', 'no', 'true', 'false', 'on', 'off'):
        raise ValueError(f'Invalid boolean {section}.{key}={s}')
    return s in ('1', 'yes', 'true', 'on')


def path_abs(raw: str, parent: Path) -> str:
    p = Path(os.path.expandvars(os.path.expanduser(raw)))
    return str((p if p.is_absolute() else parent/p).resolve())


def physical_identity(cp, case_parent):
    """Reject changes which alter the checkpoint's mesh/physical identity.

    Also protects inlet speed/direction, which are not included in the native
    Stage31 mesh/physical-parameter fingerprint when no inlet CSV is used.
    """
    ids = {}
    for section in ('mesh', 'physics', 'inlet.main', 'initialization'):
        ids[section] = sorted([[k, v.strip()] for k, v in cp.items(section)]) if cp.has_section(section) else []
    for section, key in [('mesh', 'path'), ('mesh', 'patch_map'), ('inlet.main', 'profile_csv')]:
        if cp.has_section(section) and cp.has_option(section, key):
            v = get(cp, section, key, '')
            ids[section] = [[k, path_abs(v, case_parent) if k == key and v else x]
                            for k, x in ids[section]]
    ids['sst.state_space'] = get(cp, 'sst', 'state_space', 'q1')
    return ids


def resolve_external_paths(cp, parent):
    # A durable case snapshot lives in the stage, not alongside the original.
    # Paths originally relative to the editable case are canonicalized first.
    for sec, opt in [('mesh', 'path'), ('mesh', 'patch_map'), ('inlet.main', 'profile_csv')]:
        if cp.has_section(sec) and cp.has_option(sec, opt):
            v = get(cp, sec, opt, '')
            if v:
                cp.set(sec, opt, path_abs(v, parent))
    if cp.has_section('restart'):
        cp.set('restart', 'path', '')
    else:
        cp.add_section('restart')
        cp.set('restart', 'path', '')


def adaptive_config(cp):
    active = enabled(cp, 'adaptive_sampling', 'enabled', 'false')
    first = check_int(cp, 'adaptive_sampling', 'first_refresh', 50)
    every = check_int(cp, 'adaptive_sampling', 'refresh_every', 500)
    count = check_int(cp, 'adaptive_sampling', 'max_refreshes', 1, lower=-1)
    sp = float(get(cp, 'adaptive_sampling', 'target_spalding_yplus', '300'))
    om = float(get(cp, 'adaptive_sampling', 'target_omega_yplus', '300'))
    mn = float(get(cp, 'adaptive_sampling', 'min_scale', '0.05'))
    mx = float(get(cp, 'adaptive_sampling', 'max_scale', '0.90'))
    if not (0 < sp <= 500 and 0 < om <= 500 and 0 < mn <= mx <= 1):
        raise ValueError('Adaptive y+ targets must be in (0,500], scale bounds in (0,1]')
    mode = get(cp, 'adaptive_sampling', 'mode', '').lower()
    if mode not in ('', 'point', 'line'):
        raise ValueError('adaptive_sampling.mode must be point or line')
    # Existing cases without an explicit mode retain their native flags.
    native_mode = get(cp, 'environment', 'nodals_spalding_sampling_mode', 'discrete5').lower()
    effective_mode = mode or ('line' if native_mode == 'ray_integral_auto' else 'point')
    lo = float(get(cp, 'adaptive_sampling', 'min_yplus',
                   get(cp, 'environment', 'nodals_spalding_ray_yplus_min', '30')))
    if active and effective_mode == 'line':
        if not (0 < lo < sp and 0 < om <= sp):
            raise ValueError('Line adaptive sampling requires 0 < min_yplus < momentum target and 0 < omega target <= momentum target')
        if (get(cp, 'wall_sampling', 'initial_distance', 'legacy_scale').lower() != 'first_cell_centroid'
                or get(cp, 'wall_function', 'spalding_sample_scale', 'auto').lower() != 'auto'
                or get(cp, 'omega_wall', 'sample_scale', 'auto').lower() != 'auto'):
            raise ValueError('Line adaptive sampling requires first_cell_centroid and both sample scales auto')
    if active:
        if (get(cp, 'wall_sampling', 'mode', 'ray_trace').lower() != 'ray_trace'
                or get(cp, 'wall_function', 'samples', '1') != '1'
                or not enabled(cp, 'wall_function', 'face_spalding', 'true')
                or get(cp, 'omega_wall', 'sample_index', '3') != '3'):
            raise ValueError('Adaptive mode requires ray_trace, one-point face Spalding, omega point 3')
    return {'enabled':active, 'first':first, 'every':every, 'count':count,
            'sp':sp,'omega':om,'min':mn,'max':mx,
            'mode':effective_mode,'explicit_mode':mode,'lo':lo}


def refresh_due(it, adaptive):
    if not adaptive['enabled'] or adaptive['count'] == 0 or it < adaptive['first']:
        return False
    delta = it - adaptive['first']
    n = delta // adaptive['every']
    return delta % adaptive['every'] == 0 and (adaptive['count'] == -1 or n < adaptive['count'])


def next_refresh_after(it, adaptive):
    if not adaptive['enabled'] or adaptive['count'] == 0:
        return None
    first, every = adaptive['first'], adaptive['every']
    n = max(0, (it-first)//every + 1)
    if adaptive['count'] != -1 and n >= adaptive['count']:
        return None
    return first + n*every


def apply_sampling_mode(cp, adaptive):
    if not adaptive['enabled'] or not adaptive['explicit_mode']:
        return
    if not cp.has_section('environment'):
        cp.add_section('environment')
    if adaptive['mode'] == 'line':
        cp.set('environment','nodals_spalding_sampling_mode','ray_integral_auto')
        cp.set('environment','nodals_omega_trace_target','independent_bf3_ray')
        cp.set('environment','nodals_spalding_ray_yplus_min',str(adaptive['lo']))
    else:
        cp.set('environment','nodals_spalding_sampling_mode','discrete5')
        cp.set('environment','nodals_omega_trace_target','legacy')


def nearest_face_source(checkpoint: Path, begin: int, first: int, adaptive=None):
    """Prefer originally active sample at the initial y+ refresh (it50).

    Fall back to a recent exported fit. The fallback changes the sampling
    initialization and therefore is always disclosed to the user.
    """
    base = checkpoint.parent
    roots = (base, base.parent)
    preferred = first
    if adaptive and adaptive['count'] != 0 and begin >= first:
        n = (begin-first)//adaptive['every']
        if adaptive['count'] != -1:
            n = min(n, adaptive['count']-1)
        preferred = first+n*adaptive['every']
    for folder in roots:
        opts = list(folder.glob(f'**/NODALS_FACE_UTAU_it{preferred}.csv'))
        if opts:
            return str(sorted(opts)[0].resolve()), f'SCHEDULED_REFRESH_it{preferred}'
    arr = []
    for folder in roots:
        for f in folder.glob('**/NODALS_FACE_UTAU_it*.csv'):
            m=re.search(r'_it(\d+)\.csv$', f.name)
            if m and int(m.group(1))<=begin and f.is_file() and f.stat().st_size:
                arr.append((int(m.group(1)),f))
    if arr:
        it,p = max(arr,key=lambda x:x[0])
        return str(p.resolve()),f'FALLBACK_MOST_RECENT_it{it}'
    return '', 'NONE'


def write_json_atomic(path, payload):
    tmp=path.with_name(path.name+'.tmp')
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True)+'\n')
    os.replace(tmp,path)


def key_values(cp):
    return {f'{s}.{k}':v for s in cp.sections() for k,v in cp.items(s)}


def diffs(before, after):
    return {k: {'old':before.get(k), 'new':after.get(k)}
            for k in sorted(set(before)|set(after)) if before.get(k) != after.get(k)}


def backfill_session_log(out: Path) -> None:
    """Import prior segment history when adopting an old patchwork live run.

    Do this only when the cumulative session log is absent; never duplicate
    existing samples. Retain the exact native residual and physical metric
    lines, including their absolute SIMPLE iterations.
    """
    log=out/'terminal.log'
    if log.exists():
        return
    stages=[]
    for item in out.iterdir():
        m=STAGE_RE.fullmatch(item.name)
        if m and item.is_dir():
            stages.append((int(m.group(1)),int(m.group(2)),item))
    history=0
    prefixes=('NODALS_SST_RESIDUALS ', 'NODALS_SST_PLOT_METRICS ',
              'NODALS_SST_G2 ', 'NODALS_SST_COMPACT_ABS ',
              'NODALS_SST_COMPACT_REL ', 'NODALS_SST_COMPACT_PHYS ')
    with log.open('w',encoding='utf-8') as output:
        for _begin,_end,stage in sorted(stages):
            file=stage/'terminal.log'
            if not file.is_file():
                continue
            with file.open('r',encoding='utf-8',errors='replace') as inp:
                for line in inp:
                    if line.startswith(prefixes):
                        output.write(line)
                        history+=1
    if history:
        report('NODALS_LIVE_PLOT_HISTORY_BACKFILLED',history)


def run(args, start_monitor=None):
    case=args.case.expanduser().resolve()
    root=args.root.expanduser().resolve()
    out=args.output.expanduser().resolve()
    if not (case.is_file() and (root/'nodals.py').is_file()):
        raise FileNotFoundError('Case file or APP/nodals.py missing')
    if args.final<1:
        raise ValueError('--final must be positive')
    binary=(args.binary.expanduser().resolve() if getattr(args,'binary',None) else root/'build'/'nodals_sst')
    if not args.dry_run and not binary.is_file():
        raise FileNotFoundError(f'{binary} not built')
    if out == root or out == Path.home() or out == Path('/'):
        raise ValueError('Unsafe output directory')
    state_path=out/'live_case_state.json'
    manifest_path=out/'live_case_manifest.json'
    cp0=read_case(case)
    identity=physical_identity(cp0,case.parent)

    if args.continue_run:
        if args.restart:
            raise ValueError('Use --continue OR --restart; not both')
        if not state_path.is_file() or not manifest_path.is_file():
            raise FileNotFoundError('No existing live-case manifest to continue')
        state=json.loads(state_path.read_text())
        manifest=json.loads(manifest_path.read_text())
        if str(case) != manifest['case'] or str(root) != manifest['root']:
            raise ValueError('Continue with the same case and app paths')
        if identity!=manifest['physical_identity']:
            raise ValueError('Mesh/physics/inlet was modified: checkpoint state cannot be reused')
        begin=int(state['iteration'])
        previous=Path(state['checkpoint'])
        face=state.get('active_face','')
        recent=state.get('latest_face','')
        old_adaptive=state.get('adaptive',None)
        old_vals=state.get('values',{})
    else:
        if out.exists() and any(out.iterdir()):
            raise FileExistsError(f'{out} exists and is not empty. Use a new --output or --continue.')
        out.mkdir(parents=True,exist_ok=True)
        previous=args.restart.expanduser().resolve() if args.restart else None
        if previous:
            m=CHK_RE.fullmatch(previous.name)
            if not m or not previous.is_file():
                raise ValueError('Restart must be a saved NODALS_STAGE31_STATE_itNNN.ckpt')
            begin=int(m.group(1))
        else:
            begin=0
        a0=adaptive_config(cp0)
        face=''
        if args.face_csv:
            face=str(args.face_csv.expanduser().resolve())
        elif previous and a0['enabled'] and begin >= a0['first']:
            face,origin=nearest_face_source(previous,begin,a0['first'],a0)
            report('LIVE_CASE_FACE_SOURCE',origin)
        if face and not Path(face).is_file():
            raise FileNotFoundError(f'Adaptive face CSV missing: {face}')
        recent=face
        old_adaptive=None
        old_vals={}
        manifest={'version':1,'case':str(case),'root':str(root),'physical_identity':identity,
                  'initial_checkpoint':str(previous) if previous else '',
                  'initial_iteration':begin,'created':time.strftime('%Y-%m-%d %H:%M:%S')}
        if not args.dry_run:
            write_json_atomic(manifest_path,manifest)

    # The GUI is owned by the entire live session, not by individual stages.
    # On --continue the same session lock prevents duplicate windows.
    monitor_attempted=False
    if not args.dry_run:
        backfill_session_log(out)
    if begin>=args.final:
        raise ValueError(f'Already at iteration {begin}; --final must be higher')
    report('LIVE_CASE_EDIT_FILE',case)
    report('LIVE_CASE_OUTPUT',out)
    report('LIVE_CASE_START',begin)
    report('LIVE_CASE_FINAL',args.final)
    report('LIVE_CASE_CHECKPOINT_RELOAD','ENABLED')
    
    while begin < args.final:
        cp=read_case(case)
        if not args.dry_run and start_monitor and not monitor_attempted and enabled(cp,'output','live_monitor','false'):
            (out/'terminal.log').touch(exist_ok=True)
            start_monitor(cp, out, session_lock=out/'nodals_monitor_session.lock')
            monitor_attempted=True
        if physical_identity(cp,case.parent)!=identity:
            raise ValueError('Refusing modified [mesh], [physics], [inlet.main], [initialization], or sst.state_space: cannot reuse Stage31 state')
        # Retain user-facing settings (before stage-only monitor override).
        user_vals=key_values(cp)
        adaptive=adaptive_config(cp)
        cadence=args.interval or check_int(cp,'output','checkpoint_every',100)
        if not 1<=cadence<=1000000:
            raise ValueError('Checkpoint interval must be between 1 and 1000000')
        end=min(args.final,(begin//cadence+1)*cadence)
        next_refresh = next_refresh_after(begin, adaptive)
        if next_refresh is not None:
            end = min(end, next_refresh)
        if end<=begin:
            raise RuntimeError('Invalid checkpoint schedule')

        # At activation, read F2 u_tau from the *previous* completed state.
        old_target=(old_adaptive['sp'],old_adaptive['omega'],old_adaptive.get('lo',30.),old_adaptive.get('mode',adaptive['mode'])) if old_adaptive else None
        new_target=(adaptive['sp'],adaptive['omega'],adaptive['lo'],adaptive['mode'])
        target_changed=(old_target is not None and old_target!=new_target)
        if adaptive['enabled'] and adaptive['count']!=0 and begin>=adaptive['first']:
            if not recent:
                raise RuntimeError(f'No face u_tau CSV available at it{begin}; rerun prior stage with NODALS_FACE_YPLUS_EXPORT=1 or specify --face-csv')
            if refresh_due(begin,adaptive) or target_changed or not face:
                face=recent
                report('NODALS_ADAPTIVE_REFRESH',f'it={begin} mode={adaptive["mode"]} source={face}')
            if not Path(face).is_file():
                raise FileNotFoundError(f'Active face CSV missing: {face}')
            use_face=face
        else:
            use_face=''

        stage=out/f'stage_{begin:04d}_{end:04d}'
        if stage.exists():
            if not args.continue_run:
                raise FileExistsError(f'Unexpected stage {stage}; refuse to overwrite data')
            # State records only *completed, verified* checkpoints. A leftover
            # stage means the supervisor was interrupted after the previous
            # verified checkpoint. Preserve diagnostics and retry safely.
            n = 1
            while True:
                saved = stage.with_name(stage.name+f'_INCOMPLETE_{n:03d}')
                if not saved.exists():
                    break
                n += 1
            if not args.dry_run:
                stage.rename(saved)
            report('LIVE_CASE_RETRY_INCOMPLETE',f'{stage} archived={saved}')
        stage.mkdir(parents=True,exist_ok=False) if not args.dry_run else None
        segment_case=stage/'CASE_AT_LAUNCH.case'
        resolve_external_paths(cp,case.parent)
        if not cp.has_section('output'):
            cp.add_section('output')
        # Ensure end-of-segment always yields a checkpoint and a matching flow VTU.
        cp.set('output','checkpoint_every',str(cadence if end%cadence==0 else end))
        # NODALS_INDEPENDENT_VTU_CADENCE_V2
        vtu_cadence = check_int(cp,'output','vtu_every',100)
        cp.set('output','vtu_every',str(vtu_cadence))
        cp.set('output','checkpoint_dir','.')
        cp.set('output','vtu_dir','.')
        # The session GUI follows the cumulative root terminal.log.
        # Never open a new plot window for a stage.
        cp.set('output','live_monitor','false')
        if not cp.has_section('environment'):
            cp.add_section('environment')
        apply_sampling_mode(cp, adaptive)
        # Keep the editable output setting authoritative in live snapshots.
        cp.set('environment','SST_G2_VTU_EVERY',str(vtu_cadence))
        cp.set('environment','SST_G2_VTU_STAGE_END','1')
        cp.set('environment','SST_G2_VTU_DIR','.')
        cp.set('environment','NODALS_FACE_YPLUS_EXPORT','1' if adaptive['enabled'] else '0')
        cp.set('environment','NODALS_FACE_YPLUS_SP',str(adaptive['sp']))
        cp.set('environment','NODALS_FACE_YPLUS_OMEGA',str(adaptive['omega']))
        cp.set('environment','NODALS_FACE_YPLUS_MIN_SCALE',str(adaptive['min']))
        cp.set('environment','NODALS_FACE_YPLUS_MAX_SCALE',str(adaptive['max']))
        cp.set('environment','NODALS_FACE_YPLUS_UTAU_CSV',use_face)
        curr_vals=user_vals
        changed=diffs(old_vals,curr_vals) if old_vals else {}
        command=[sys.executable,'-u',str(root/'nodals.py'),'run',
                 '--case',str(segment_case),'--output',str(stage),'--binary',str(binary),
                 '--steps',str(end-begin)]
        if previous is not None:
            command+=['--restart',str(previous)]
        report('LIVE_CASE_STAGE',f'{begin}->{end}')
        report('LIVE_CASE_VTU_SCHEDULE',f'every={vtu_cadence} stageEnd={end} checkpointEvery={cadence}')
        if adaptive['enabled']:
            report('NODALS_ADAPTIVE_MODE',f'{adaptive["mode"]} next_refresh={next_refresh} active_csv={use_face or "INITIAL_CENTROID"}')
        report('LIVE_CASE_TRACE_GAMMA',get(cp,'omega_wall','trace_gamma','50'))
        report('LIVE_CASE_PRESSURE_UR',get(cp,'simple','ur_p','0.7'))
        report('LIVE_CASE_MOM_SWEEPS',get(cp,'solver.u','sweeps','5'))
        report('LIVE_CASE_K_OMEGA_SWEEPS',
               get(cp,'sst','k_sweeps','8')+'/'+get(cp,'sst','omega_sweeps','8'))
        report('LIVE_CASE_PRESSURE_RTOL',get(cp,'solver.p','rtol','0.5'))
        report('LIVE_CASE_FACE_CSV',use_face if use_face else 'INITIAL_CENTROID')
        if changed:
            report('LIVE_CASE_CHANGED_OPTIONS',json.dumps(changed,sort_keys=True))
        if args.dry_run:
            report('LIVE_CASE_DRY_RUN_CMD',' '.join(command))
            return 0
        with segment_case.open('w') as f:
            f.write('# AUTO-SNAPSHOT at checkpoint boundary; original editable .case unchanged\n')
            cp.write(f)
        write_json_atomic(stage/'live_case_applied.json',{
            'begin':begin,'end':end,'case':str(case),'changed':changed,
            'face_source':use_face,'command':command,'snapshot':str(segment_case),
            'case_sha256':hashlib.sha256(segment_case.read_bytes()).hexdigest(),
        })
        # In addition to each stage's own terminal.log, maintain ONE append-only
        # stream for the whole live session. The existing Matplotlib plotter
        # follows this file in real time; x is the absolute SIMPLE iteration.
        # Forward each child's compact console lines without changing the
        # solver's own full diagnostic output or its file descriptors.
        with (out/'terminal.log').open('a',encoding='utf-8',buffering=1) as live_log:
            live_log.write(f'NODALS_LIVE_CASE_STAGE_BEGIN start={begin} end={end}\n')
            with subprocess.Popen(command,cwd=root,stdout=subprocess.PIPE,
                                  stderr=subprocess.STDOUT,text=True,
                                  encoding='utf-8',errors='replace',bufsize=1) as proc:
                assert proc.stdout is not None
                for line in proc.stdout:
                    live_log.write(line)
                    print(line,end='',flush=True)
                rc=proc.wait()
            live_log.write(f'NODALS_LIVE_CASE_STAGE_EXIT start={begin} end={end} code={rc}\n')
        ck=stage/f'NODALS_STAGE31_STATE_it{end}.ckpt'
        flow=stage/f'NODALS_SST_G2_CHECKPOINT_it{end}_flow.vtu'
        csv=stage/f'NODALS_FACE_UTAU_it{end}.csv'
        if rc not in (0,3):
            raise RuntimeError(f'NodalS stage {begin}->{end} exited {rc}; inspect {stage}/terminal.log')
        if not ck.is_file() or not ck.stat().st_size:
            log=stage/'terminal.log'
            if rc==0 and log.exists() and re.search(r'NODALS_SOFTWARE_COMPLETION=COMPLETE[^\n]*converged=1',log.read_text(errors='replace')):
                report('LIVE_CASE_EARLY_CONVERGENCE',f'at stage {stage}; no end checkpoint')
                return 0
            raise RuntimeError(f'Stage {begin}->{end} did not write {ck} (exit={rc})')
        if not flow.is_file() or not flow.stat().st_size:
            raise RuntimeError(f'Stage {begin}->{end} did not write matching flow VTU {flow}')
        if adaptive['enabled'] and (not csv.is_file() or not csv.stat().st_size):
            raise RuntimeError(f'Stage {begin}->{end} did not export face u_tau CSV {csv}')
        if begin>0 and previous and (stage/'terminal.log').is_file():
            log=(stage/'terminal.log').read_text(errors='replace')
            if 'STAGE31_RESTART_LOAD=PASS' not in log:
                raise RuntimeError('Restart was not acknowledged by native Stage31')
            if use_face and 'NODALS_FACE_YPLUS_LOADED' not in log:
                raise RuntimeError('Adaptive wall-face data were not acknowledged by native solver')
        previous=ck
        recent=str(csv) if adaptive['enabled'] else ''
        # old_adaptive preserves the previous *applied* target to notice edits.
        old_adaptive=adaptive
        old_vals=curr_vals
        begin=end
        write_json_atomic(state_path,{
            'iteration':begin,'checkpoint':str(ck),'active_face':face,
            'latest_face':recent,'adaptive':old_adaptive,'values':old_vals})
        report('LIVE_CASE_CHECKPOINT_COMPLETE',f'it={begin} checkpoint={ck}')
        report('LIVE_CASE_NEXT_ACTION','REREAD_EDITED_CASE')
    report('LIVE_CASE_COMPLETE',f'iteration={begin} output={out}')
    return 0


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--case',type=Path,required=True,help='Editable .case file; keep open in editor')
    ap.add_argument('--root',type=Path,default=Path(__file__).resolve().parents[1])
    ap.add_argument('--output',type=Path,required=True,help='New dedicated run root (never overwrites old run)')
    ap.add_argument('--binary',type=Path,help='Native CUDA executable override')
    ap.add_argument('--final',type=int,default=3000,help='Absolute final SIMPLE iteration')
    ap.add_argument('--interval',type=int,help='Optional fixed checkpoint interval overriding case output.checkpoint_every')
    ap.add_argument('--restart',type=Path,help='Take over from a completed Stage31 checkpoint of a stopped run')
    ap.add_argument('--face-csv',type=Path,help='Optional adaptive wall u_tau CSV for external restart')
    ap.add_argument('--continue',dest='continue_run',action='store_true',help='Continue a previously interrupted live-case run')
    ap.add_argument('--dry-run',action='store_true',help='Preview first stage without running CUDA')
    a=ap.parse_args()
    try:
        # Direct-script use remains supported, but the preferred integrated
        # interface is `python3 nodals.py live ...`, which injects this callback.
        sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
        try:
            from nodals import maybe_launch_plot_monitor
        except ImportError:
            maybe_launch_plot_monitor=None
        return run(a, start_monitor=maybe_launch_plot_monitor)
    except (OSError, ValueError, RuntimeError, configparser.Error) as e:
        report('LIVE_CASE_ERROR',str(e))
        return 2

if __name__=='__main__':
    sys.exit(main())
