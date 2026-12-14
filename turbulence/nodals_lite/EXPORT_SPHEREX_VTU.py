#!/usr/bin/env python3
"""Read atomic flow checkpoints; export independent or combined binary VTU snapshots.
Only NumPy is required. Does not import the solver or alter its files.
"""
import argparse
import json
from pathlib import Path
import os
import struct
import xml.etree.ElementTree as ET
import numpy as np

REGIONS = ('hot', 'cold', 'solid')


def find_run(case, explicit):
    if explicit:
        return Path(explicit).expanduser().resolve()
    c = json.loads(Path(case).read_text())
    q = Path(c['output']).expanduser()
    candidates = [r for r in q.parent.glob(q.name + '_*')
                  if r.is_dir() and any(r.glob('*_flow_*/launch.case'))]
    if not candidates:
        raise RuntimeError('No launched flow run found. Use --run PATH for an explicit run.')
    return max(candidates, key=lambda r: r.name).resolve()


def read_region(run, name):
    with np.load(run / (name + '.npz'), allow_pickle=False) as m:
        X, E = m['X'], m['E']
    n = len(X)
    if name == 'solid':
        return dict(X=X, E=E, it=-1, U=np.zeros((n, 3)),
                    **{k: np.zeros(n) for k in ('p_kinematic', 'nut', 'k', 'tau')})
    dirs = sorted(p for p in run.glob(name + '_flow_*') if p.is_dir())
    if not dirs:
        raise RuntimeError(f'{name}: no flow directory in {run}')
    cp = dirs[-1] / 'checkpoint.npz'
    if not cp.is_file():
        raise RuntimeError(f'{name}: no checkpoint yet: {cp}. Wait for the next saved checkpoint or export the other side using --region.')
    # The SST writer atomically replaces checkpoint.npz; an open file descriptor
    # continues to refer to the same snapshot even if a new one is published.
    with cp.open('rb') as f, np.load(f, allow_pickle=False) as d:
        x, e = d['X'], d['E']
        if not np.array_equal(x, X) or e.shape != E.shape:
            raise ValueError(f'{name}: checkpoint mesh differs from run mesh')
        if not np.array_equal(e, E):
            for i in range(0, len(E), 65536):
                sl = slice(i, i + 65536)
                if not np.array_equal(np.sort(e[sl], axis=1), np.sort(E[sl], axis=1)):
                    raise ValueError(f'{name}: checkpoint tetrahedra differ from run mesh')
        data = dict(X=x, E=e, it=int(d['it']), U=d['u'], p_kinematic=d['p'],
                    nut=d['nut'], k=d['k'], tau=d['tau'])
    if data['U'].shape != (n, 3) or any(data[k].shape != (n,) for k in ('p_kinematic','nut','k','tau')):
        raise ValueError(f'{name}: unexpected field dimensions')
    if not all(np.isfinite(data[k]).all() for k in ('X','U','p_kinematic','nut','k','tau')):
        raise ValueError(f'{name}: nonfinite checkpoint values')
    print(f'{name.upper()} checkpoint {data["it"]}: {len(e):,} tets, {n:,} nodes, {cp}', flush=True)
    return data


def write_vtu(dst, regions):
    # VTK XML appended raw binary, UInt64 byte counts, one-component connectivity.
    # Regions have separate point IDs even where their coordinates coincide.
    n = sum(len(d['X']) for _, d in regions)
    ne = sum(len(d['E']) for _, d in regions)
    root = ET.Element('VTKFile', type='UnstructuredGrid', version='1.0',
                      byte_order='LittleEndian', header_type='UInt64')
    piece = ET.SubElement(ET.SubElement(root, 'UnstructuredGrid'), 'Piece',
                          NumberOfPoints=str(n), NumberOfCells=str(ne))
    pd = ET.SubElement(piece, 'PointData', Vectors='U', Scalars='U_magnitude')
    cd = ET.SubElement(piece, 'CellData', Scalars='material_id')
    pts = ET.SubElement(piece, 'Points')
    cells = ET.SubElement(piece, 'Cells')
    arrays = []
    offset = 0
    def add(parent, name, parts, dtype, vtk_type, components=1):
        nonlocal offset
        parts = [np.ascontiguousarray(x, dtype=dtype) for x in parts]
        size = sum(a.nbytes for a in parts)
        ET.SubElement(parent, 'DataArray', Name=name, type=vtk_type,
                      NumberOfComponents=str(components), format='appended', offset=str(offset))
        arrays.append((size, parts))
        offset += 8 + size
    add(pts, 'Points', [d['X'] for _, d in regions], '<f8', 'Float64', 3)
    conn = []; shift = 0
    for _, d in regions:
        e = d['E']
        if e.ndim != 2 or e.shape[1] != 4 or e.min() < 0 or e.max() >= len(d['X']):
            raise ValueError('Invalid tetrahedral connectivity')
        conn.append(np.asarray(e, dtype=np.int64) + shift)
        shift += len(d['X'])
    add(cells, 'connectivity', conn, '<i8', 'Int64')
    add(cells, 'offsets', [4*np.arange(1, ne+1, dtype=np.int64)], '<i8', 'Int64')
    add(cells, 'types', [np.full(ne, 10, np.uint8)], 'u1', 'UInt8')
    add(pd, 'U', [d['U'] for _, d in regions], '<f8', 'Float64', 3)
    add(pd, 'U_magnitude', [np.linalg.norm(d['U'], axis=1) for _, d in regions], '<f8', 'Float64')
    for k in ('p_kinematic', 'nut', 'k', 'tau'):
        add(pd, k, [d[k] for _, d in regions], '<f8', 'Float64')
    add(cd, 'material_id', [np.full(len(d['E']), REGIONS.index(name), np.int32) for name,d in regions], '<i4', 'Int32')
    add(cd, 'checkpoint_it', [np.full(len(d['E']), d['it'], np.int32) for _,d in regions], '<i4', 'Int32')
    add(cd, 'flow_valid', [np.full(len(d['E']), name != 'solid', np.uint8) for name,d in regions], 'u1', 'UInt8')
    head = ET.tostring(root, encoding='utf-8')
    assert head.endswith(b'</VTKFile>')
    tmp = dst.with_name(dst.name + f'.{os.getpid()}.tmp')
    try:
        with tmp.open('wb') as f:
            f.write(b'<?xml version="1.0"?>\n' + head[:-len(b'</VTKFile>')])
            f.write(b'\n<AppendedData encoding="raw">_')
            for size, parts in arrays:
                f.write(struct.pack('<Q', size))
                for a in parts:
                    a.tofile(f)
            f.write(b'\n</AppendedData>\n</VTKFile>\n')
        os.replace(tmp, dst)
    finally:
        tmp.unlink(missing_ok=True)
    print(f'PASS: {n:,} points, {ne:,} tetrahedra, {dst.stat().st_size/1e6:.1f} MB')
    print('ParaView:', dst.resolve())


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('case', nargs='?', default='cases/spherex_T10A.case')
    p.add_argument('--run', help='explicit parent run directory')
    p.add_argument('--region', choices=('all','hot','cold'), default='all')
    a = p.parse_args()
    run = find_run(a.case, a.run)
    print('Run:', run, flush=True)
    names = REGIONS if a.region == 'all' else (a.region,)
    regions = [(name, read_region(run, name)) for name in names]
    label = '_'.join(f'{name}{d["it"]:06d}' for name,d in regions if name != 'solid')
    dst = run / f'spherex_snapshot_{label}.vtu'
    write_vtu(dst, regions)
    if len(regions) == 3 and regions[0][1]['it'] != regions[1][1]['it']:
        print('NOTE: independent GPUs have different saved iteration numbers; this is not a synchronized snapshot.')
    print('Flow-only P1 nodal fields; steel velocity and other flow fields are zero placeholders (flow_valid=0). No temperature solved yet.')

if __name__ == '__main__':
    try:
        main()
    except (RuntimeError, ValueError, OSError, KeyError) as e:
        raise SystemExit(str(e))
