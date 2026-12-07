#!/usr/bin/env python3
"""Read same-iteration production F2 fits; never use legacy wall/y+ fields."""
import csv,json,math,re,sys
from pathlib import Path
run=Path(sys.argv[1]); log=run/'terminal.log'; src=run/'pipe50_moody.csv'
if not log.is_file() or not src.is_file():
    print('Production log or pipe CSV not available yet.'); sys.exit(0)
inv=json.loads((run/'invocation.json').read_text()); bulk=float(inv['settings']['bulk']); nu=float(inv['settings']['nu']); area=float(inv['pipe_monitor']['geometry']['wallArea'])
def kv(line): return dict(re.findall(r'(\w+)=([^\s]+)',line))
fits={}; height=None
with log.open() as f:
    for line in f:
        if line.startswith('NODALS_F2_TRACTION_AUDIT ') and ' zone=FULL ' in line:
            v=kv(line)
            if v.get('status')=='PASS': fits[int(v['it'])]=v
        if line.startswith('NODALS_AUTO_Q12_PREFLIGHT ') and ' field=SPALDING ' in line:
            v=kv(line)
            try:
                lo,mid,hi=(float(v['requestedY'+k]) for k in ('Min','Mean','Max'))
                height=mid if lo>0 and abs(hi-lo)<=1e-8*mid and all(int(v[k])==0 for k in ('cornersFallbackQuads','thinFallbackQuads','smoothNeighbourQuads')) else None
            except (KeyError,ValueError): height=None
print('\n===== CORRECTED WHOLE PIPE: PRODUCTION F2 MOODY ERRORS (%) =====')
print('F2 fit is frozen pre-momentum; applied traction is corrected post-momentum. y+ RMS is estimated from the uniform requested sample height, not a legacy mean.')
print(f'{"Iter":>6} {"Wall F2":>12} {"Applied":>12} {"Pressure":>12} {"P-slope":>12} {"Moody":>12} {"y+ RMS est":>12}')
def fmt(v): return 'N/A' if v is None else f'{v:+.3f}'
rows=[]
with src.open() as f:
    for row in csv.DictReader(f):
        try:
            i=int(row['it']); actual=float(row['bulkActual']); ref=float(row['moodyDarcy'])
            if actual<=0 or ref<=0: continue
            fit=fits.get(i); fm=fa=yp=None
            if fit and abs(float(fit['area'])/area-1)<1e-6:
                scale=(bulk/actual)**2
                fm=float(fit['fModelScalar'])*scale; fa=float(fit['fEffective'])*scale
                if height is not None and fm>=0: yp=height*actual*math.sqrt(fm/8)/nu
            pe=float(row['pressureErrorPct']) if row.get('pressureErrorPct') else None
            se=float(row['slopeErrorPct']) if row.get('slopeErrorPct') else None
        except (KeyError,ValueError,TypeError,ZeroDivisionError): continue
        wm=None if fm is None else 100*(fm/ref-1); ap=None if fa is None else 100*(fa/ref-1)
        print(f'{i:6d} {fmt(wm):>12} {fmt(ap):>12} {fmt(pe):>12} {fmt(se):>12} {ref:12.8f} '+(f'{yp:12.2f}' if yp is not None else f'{"N/A":>12}'))
        rows.append(dict(it=i,wallF2Darcy=fm,appliedF2Darcy=fa,moodyDarcy=ref,wallF2ErrorPct=wm,appliedF2ErrorPct=ap,pressureErrorPct=pe,slopeErrorPct=se,yPlusRmsEstimate=yp))
if rows:
    with (run/'pipe50_moody_production_f2.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
else: print('No completed report rows yet.')
files=[]
for p in run.glob('NODALS_FACE_UTAU_it*.csv'):
    m=re.fullmatch(r'NODALS_FACE_UTAU_it(\d+)\.csv',p.name)
    if m: files.append((int(m[1]),p))
if files:
    i,p=max(files); vals=[]
    with p.open() as f:
        for line in f:
            if not line.startswith('#'):
                try: vals.append(float(line.strip().split(',')[4]))
                except (ValueError,IndexError): pass
    if vals: print(f'Production face y+ export it={i}: faces={len(vals)} min={min(vals):.4g} max={max(vals):.4g} unweighted_face_mean={sum(vals)/len(vals):.4g} (not area-weighted)')
