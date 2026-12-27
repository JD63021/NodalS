"""Algebraic interpolation and symbolic Galerkin plans. Built once per mesh."""

import ctypes as ct
import numpy as np
from scipy import sparse as sp

I, P = ct.c_int, ct.c_void_p


class Plan(ct.Structure):
    _fields_ = [(k, I) for k in "n e np nt".split()] + [
        (k, P) for k in "row col diag mask pr pc pv rr rc rv ptr src weight".split()
    ]


def laplacian(n, data):
    xyz, _, tet = data[:3]
    x = xyz[tet].astype(float)
    nodes = data[16][tet]
    j = x[:, 1:] - x[:, :1]
    g = np.linalg.inv(j).transpose(0, 2, 1)
    g = np.concatenate((-g.sum(axis=1, keepdims=True), g), axis=1)
    vals = (g @ g.transpose(0, 2, 1)) * (np.linalg.det(j) / 6)[:, None, None]
    a = sp.csr_matrix(
        (vals.ravel(), (np.repeat(nodes, 4, axis=1).ravel(), np.tile(nodes, (1, 4)).ravel())),
        shape=(n, n),
    )
    a.sort_indices()
    return a


def interpolate(a, mask, theta, width):
    # Greedy maximal independent set on the symmetric strong graph.
    # Avoid selecting the pressure gauge as an interpolation seed.
    n = a.shape[0]
    w = (-a).tocsr()
    w.setdiag(0)
    w.data = np.maximum(w.data, 0)
    w.eliminate_zeros()
    w.sort_indices()
    mx = w.max(axis=1).toarray().ravel()
    strong = w.copy()
    strong.data[strong.data < theta * np.repeat(mx, np.diff(w.indptr))] = 0.0
    strong.eliminate_zeros()
    strong = strong.maximum(strong.T).tocsr()
    active = (mask & 8) != 0
    seeds = np.zeros(n, bool)
    order = np.lexsort((np.arange(n), -np.diff(strong.indptr), -(mask == 15).astype(int)))
    for i in order:
        if active[i]:
            seeds[i] = True
            active[strong.indices[strong.indptr[i] : strong.indptr[i + 1]]] = False
    ids = np.flatnonzero(seeds)
    if not len(ids) or len(ids) >= n:
        raise ValueError("No reduction in scalar coarsening")
    # Direct interpolation truncated to the largest weights. If the isolated
    # gauge has no seed neighbor, it can interpolate via one intermediate node.
    b = w[:, ids].tocsr()
    rows = [0]
    cols = []
    values = []
    for i in range(n):
        if seeds[i]:
            cols.append(np.searchsorted(ids, i))
            values.append(1.0)
        else:
            lo, hi = b.indptr[i : i + 2]
            col, val = b.indices[lo:hi], b.data[lo:hi]
            if hi == lo:
                alt = (w[i : i + 1] @ b).tocsr()
                col, val = alt.indices, alt.data
                if not len(col):
                    raise ValueError("isolated interpolation row")
            keep = np.argsort(-val, kind="stable")[:width]
            cols.extend(col[keep])
            values.extend(val[keep] / val[keep].sum())
        rows.append(len(cols))
    p = sp.csr_matrix((values, cols, rows), shape=(n, len(ids)))
    p.sort_indices()
    assert np.max(np.abs(p.sum(axis=1).A.ravel() - 1)) < 1.0e-10
    return p, mask[ids]


def symbolic(g, p):
    # Group fine edges by destination edge. One list of scalar products
    # drives all 16 blocks, avoiding a separate sparse product per block.
    left = np.repeat(np.arange(g.shape[0]), np.diff(g.indptr))
    right = g.indices
    width = np.diff(p.indptr)
    sizes = width[left] * width[right]
    offsets = np.cumsum(sizes, dtype=np.int64)
    if offsets[-1] >= 2**31:
        raise ValueError("RAP plan exceeds 32-bit indexing")
    src = np.repeat(np.arange(g.nnz, dtype=np.int32), sizes)
    k = np.arange(src.size) - (offsets - sizes)[src]
    l = p.indptr[left[src]] + k // width[right[src]]
    r = p.indptr[right[src]] + k % width[right[src]]
    nc = p.shape[1]
    key = nc * p.indices[l].astype(np.int64) + p.indices[r]
    weight = p.data[l] * p.data[r]
    perm = np.argsort(key, kind="stable")
    key = key[perm]
    ptr = np.r_[0, 1 + np.flatnonzero(np.diff(key)), len(key)]
    unique = key[ptr[:-1]]
    q = sp.csr_matrix((np.ones(len(unique), bool), (unique // nc, unique % nc)), shape=(nc, nc))
    return q, ptr, src[perm], weight[perm]


def build(m, data, c):
    if c["solver"] == "simple":
        return None, []
    a = laplacian(m.n, data)
    g = sp.csr_matrix((np.ones(len(data[4]), bool), data[4], data[3]), shape=a.shape)
    mask = data[7] | 8
    if c["periodic"]:
        mask[0] &= 7
    levels = []
    keep = []
    while True:
        n = g.shape[0]
        diagonal = g.diagonal()
        if not diagonal.all() or g.nnz * 16 >= 2**31:
            raise ValueError("invalid coarse graph")
        diag = g.indptr[:-1] + np.asarray((sp.tril(g, k=-1, format="csr")).sum(axis=1)).ravel()
        assert np.all(g.indices[diag] == np.arange(n))
        arrays = [g.indptr, g.indices, diag, mask]
        if n <= c["terminal_nodes"] and levels:
            counts = (n, g.nnz, 0, 0)
            arrays += [None] * 9
            stop = True
        else:
            p, coarse_mask = interpolate(a, mask, c["strength"], c["interp_width"])
            r = p.T.tocsr()
            gc, ptr, src, weight = symbolic(g, p)
            arrays += [p.indptr, p.indices, p.data, r.indptr, r.indices, r.data, ptr, src, weight]
            counts = (n, g.nnz, p.nnz, len(src))
            a = (r @ a @ p).tocsr()
            a.sort_indices()
            g, mask = gc, coarse_mask
            stop = False
        buf = [
            (
                None
                if x is None
                else np.ascontiguousarray(x, dtype=np.float32 if i in (6, 9, 12) else np.int32)
            )
            for i, x in enumerate(arrays)
        ]
        keep.append(buf)
        if c["N"] == 128:
            print(f"AMG level {len(levels)} | {counts[0]:,} nodes | {counts[1]:,} blocks | "
                  f"{counts[3]:,} RAP terms", flush=True)
        levels.append(Plan(*counts, *[None if x is None else x.ctypes.data for x in buf]))
        if stop:
            break
        if len(levels) > 16:
            raise ValueError("too many levels")
    return (Plan * len(levels))(*levels), keep
