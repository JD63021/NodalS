"""Generate editable PERF10 cases from a local Pair_S pipe case."""
import argparse
import json
from pathlib import Path
from wall_sst.run_wall_sst import resolve

def make_cases(source, dest, mesh=None):
    original = json.loads(source.read_text())
    if mesh is None:
        mesh = Path(original['mesh']).expanduser()
        if not mesh.is_absolute():
            mesh = source.parent / mesh
    mesh = mesh.expanduser().resolve(strict=True)
    if not (original.get('perf5_mode') == 2 and original.get('scalar_solver') == 'fgs-fixed'
            and original.get('perf3_cache_mode') == 2 and original.get('perf4_mode') == 4):
        raise ValueError('Expected a PERF9 Pair_S or PERF10 resident pipe case')
    dest.mkdir(parents=True, exist_ok=True)
    cases = {}
    for name, single in [('fp64', False), ('fp32', True)]:
        cfg = dict(original, mesh=str(mesh), output=str(dest.resolve()/('pipe_'+name)),
                   perf10_pair_s=True, fp32_bulk_momentum=single, fp32_bulk_scalar=single,
                   fp32_bulk_nut=single, outer_maxiter=1000, pressure_maxiter=20,
                   amg_rebuild_every=50, amg_refresh_fine=True, perf3_audit=True,
                   checkpoint_every=100, archive_checkpoints=True, report_every=100,
                   diagnostics_enabled=True, diagnostics_every=100, final_diagnostics=True,
                   nonlinear_residual_every=10, perf6_verify=True, perf6_profile_simple=True)
        cfg.pop('perf10_checkpoint', None)
        cfg.pop('output_prefix', None)
        cases[dest/('pipe_'+name+'.case')] = resolve(cfg)
    for path in cases:
        if path.exists():
            raise FileExistsError(f'Preserving {path}. Choose another --dest.')
    for path, cfg in cases.items():
        with path.open('x') as f:
            json.dump(cfg, f, indent=2)
            f.write('\n')
        print(path)

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path, nargs='?')
    parser.add_argument('--mesh', type=Path, help='Override the original NPZ mesh path')
    parser.add_argument('--dest', type=Path, default=Path('perf10_local'))
    args = parser.parse_args()
    if args.source is None:
        base = Path.home()/'NodalS_LITE_PERF9/turbulence/nodals_lite/perf9/pair1000'
        args.source = next(iter(sorted(base.glob('*/Pair_S_AMG50_PCG20.case'), reverse=True)), None)
        if args.source is None:
            parser.error('Supply the path to your Pair_S_AMG50_PCG20.case')
    make_cases(args.source, args.dest, args.mesh)
