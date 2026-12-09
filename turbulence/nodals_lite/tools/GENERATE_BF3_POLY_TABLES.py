from pathlib import Path
from math import factorial,prod
from itertools import combinations
from fractions import Fraction
s=[tuple(int(i==j) for i in range(4)) for j in range(4)]+[tuple(int(i!=j) for i in range(4)) for j in range(4)]
d=[(0,0,0,0)]+[tuple(int(i in p) for i in range(4)) for p in combinations(range(4),2)]
def m(*a):
 p=list(map(sum,zip(*a)));return Fraction(6*prod(factorial(i) for i in p),factorial(3+sum(p)))
# Normalized barycentric integrals. Shape factors 27 for each bubble value.
c=[m(x,y,z)*(27 if i>=4 else 1)*(27 if j>=4 else 1) for i,x in enumerate(s) for j,y in enumerate(s) for z in d]
v=[m(x,y,z) for x in d for y in d for z in s[:4]]
lines=['// Generated universal normalized tetrahedral polynomial moments; no per-cell cache.', '// C[test shape,wind shape,derivative monomial], V[derivative,derivative,viscosity node].']
for name,vals in [('conv',c),('visc',v)]:
  txt=', '.join(f'{float(x):.17g}' for x in vals)
  lines += [f'#define LR_{name.upper()}_VALUES {{ {txt} }}',f'static constexpr double lr_{name}_host[{len(vals)}]=LR_{name.upper()}_VALUES;', '#ifdef __CUDACC__',f'__device__ __constant__ double lr_{name}_device[{len(vals)}]=LR_{name.upper()}_VALUES;', '#endif',f'#undef LR_{name.upper()}_VALUES',f'AD double lr_{name}_table(int i){{', '#ifdef __CUDA_ARCH__',f' return lr_{name}_device[i];','#else',f' return lr_{name}_host[i];','#endif','}']
Path('src/bf3_poly_tables.hpp').write_text('\n'.join(lines)+'\n')
