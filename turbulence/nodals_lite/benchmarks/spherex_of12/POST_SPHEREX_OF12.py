#!/usr/bin/env python3
"""Report latest common function-object record; signed mass flux out of each patch."""
from pathlib import Path
import re, json, sys
root=Path(sys.argv[1] if len(sys.argv)>1 else '.')

def records(name):
    out={}
    for f in sorted((root/'postProcessing').glob(f'{name}/**/*.dat')):
        for line in f.read_text(errors='replace').splitlines():
            if not line.strip() or line.lstrip().startswith('#'): continue
            t=line.split()
            try: out[float(t[0])]=float(t[-1])
            except (ValueError,IndexError): pass
    # Some region function objects put the region in the path.
    if not out:
        for f in (root/'postProcessing').glob(f'**/{name}/**/*.dat'):
            for line in f.read_text(errors='replace').splitlines():
                if line.strip() and not line.lstrip().startswith('#'):
                    t=line.split()
                    try:out[float(t[0])]=float(t[-1])
                    except (ValueError,IndexError):pass
    return out
names=[f'{r}_{s}_{f}' for r in ('hot','cold') for s in ('inlet','outlet') for f in ('pressure','bulkT','mass')]
a={n:records(n) for n in names}
common=set.intersection(*(set(x) for x in a.values()))
if not common:
    print('No common complete diagnostics yet. Missing:',[n for n in names if not a[n]])
else:
    t=max(common); v={n:x[t] for n,x in a.items()}; print('Iteration',t)
    Q={}
    for r in ('hot','cold'):
        P1,P2,Ti,To,mi,mo=[v[f'{r}_{s}_{f}'] for s,f in [('inlet','pressure'),('outlet','pressure'),('inlet','bulkT'),('outlet','bulkT'),('inlet','mass'),('outlet','mass')]]
        Q[r]=1000*(mi*Ti+mo*To)
        print(f'{r:5} dP={P1-P2:.7g} Pa Tin={Ti:.7g} K Tout={To:.7g} K m_in={-mi:.7g} kg/s m_out={mo:.7g} kg/s imbalance={100*(mi+mo)/max(abs(mi),1e-30):+.4g}% net advective heat out={Q[r]:+.7g} W')
    print('Hot advective loss:',-Q['hot'],'W; cold advective gain:',Q['cold'],'W; net:',sum(Q.values()),'W')
    print('Advective balance omits conductive port fluxes and mechanical energy terms.')
for r in ('hot','cold','solid'):
    print('\n',r,'wallHeatFlux (native sign convention; raw last records):')
    fs=list((root/'postProcessing').glob(f'**/{r}_heatFlux/**/*.dat'))
    for f in fs:
        lines=[l for l in f.read_text(errors='replace').splitlines() if l.strip()]; print(f, '\n'+'\n'.join(lines[-(3 if r=='solid' else 1):]))
log=root/'log.foamMultiRun'
if log.exists():
    lines=log.read_text(errors='replace').splitlines(); print('\nLatest solver diagnostics:'); print('\n'.join([l for l in lines if 'ExecutionTime =' in l or l.startswith('Time =')][-8:]))
