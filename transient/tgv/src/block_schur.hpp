#pragma once
namespace smp {
#ifdef __CUDACC__
#define SC_K __global__
#define SC_LOOP for (int k = blockIdx.x * blockDim.x + threadIdx.x; k < nnz; k += blockDim.x * gridDim.x)
#else
#define SC_K inline
#define SC_LOOP for (int k = 0; k < nnz; k++)
#endif
// Derived from NodalS refresh_schur_kernel: merge sorted node-index rows.
// Add the PSPG block and a full symmetric 3x3 inverse at each velocity node.
SC_K void block_schur_kernel(int nnz, const int *er, const int *col, const int *br, const int *bc,
                             const float *b, const float *h, int bn, const float *c, float *s) {
    SC_LOOP {
        int i = er[k], j = col[k];
        if (i > j) {
            int t = i;
            i = j;
            j = t;
        }
        int a = br[i], ae = br[i + 1], d = br[j], de = br[j + 1];
        float v = c[k];
        while (a < ae && d < de) {
            int x = bc[a], y = bc[d];
            if (x < y) {
                ++a;
                continue;
            }
            if (y < x) {
                ++d;
                continue;
            }
            const float *q = h + 9 * x;
            // Canonical (i,j) order ensures symmetric arithmetic for both entries.
            float z = 0;
            for (int u = 0; u < 3; u++) {
                float w = 0;
                for (int t = 0; t < 3; t++)
                    w += q[3 * u + t] * b[t * bn + d];
                z += b[u * bn + a] * w;
            }
            v += z;
            ++a;
            ++d;
        }
        s[k] = v;
    }
}
inline float schur_peak = 0;
inline void block_schur(Desc B, const float *xyz, const float *h, int nf, Desc C, const int *er,
                        float *out) {
    reset_profile();
    Buf<int> br(B.n + 1, B.r), bc(B.nnz, B.c), sr(C.nnz, C.c), rows(C.nnz, er);
    Buf<float> b(3 * B.nnz, xyz), H(9 * nf, h), c(C.nnz, C.v), s(C.nnz);
#ifdef __CUDACC__
    if (C.nnz) {
        block_schur_kernel<<<(C.nnz + 127) / 128, 128>>>(C.nnz, rows.p, sr.p, br.p, bc.p, b.p, H.p,
                                                         B.nnz, c.p, s.p);
        ck(cudaGetLastError());
    }
#else
    block_schur_kernel(C.nnz, rows.p, sr.p, br.p, bc.p, b.p, H.p, B.nnz, c.p, s.p);
#endif
    s.get(out);
    schur_peak = float(peak_bytes);
}
#undef SC_K
#undef SC_LOOP
} // namespace smp
