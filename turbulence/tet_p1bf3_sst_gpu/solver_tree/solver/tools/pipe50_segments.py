"""Live four-quarter Darcy observer for the straight 50D pipe."""
import csv
import re
from pathlib import Path
from tools.nodals_live_monitor import KEYVAL, _safe_float
from tools.pipe50_postprocess import moody

ZONES = ('0-12.5D', '12.5-25D', '25-37.5D', '37.5-50D')
FIELDS = ('it','segment','wallErrorPct','appliedErrorPct','pressureSlopeErrorPct',
          'wallDarcy','appliedDarcy','pressureSlopeDarcy','moodyDarcy',
          'wallArea','wallCoverage','pressureCells','bulkActual','reHydraulic')

class QuarterObserver:
    def __init__(self, settings, geometry, every, output, traction=True):
        self.u = float(settings['bulk']); self.nu = float(settings['nu'])
        self.g = geometry; self.every = int(every); self.traction = traction
        # PIPE100_QUARTERS_V1
        self.zones = ('0-25D','25-50D','50-75D','75-100D') if geometry.get('quarter_length_D')==25 else ZONES
        self.output = Path(output); self.state = None
        with self.output.open('w', newline='') as f:
            csv.DictWriter(f, fieldnames=FIELDS).writeheader()

    def flush(self):
        s = self.state; self.state = None
        if not s or s.get('bulk') is None: return ''
        u = s['bulk']; dh = self.g['hydraulicDiameter']; ref = moody(u*dh/self.nu)
        def err(x): return None if x is None or ref is None else 100*(x/ref-1)
        def fmt(x): return 'N/A' if x is None else f'{x:+.3f}'
        rows = []
        for j, zone in enumerate(self.zones, 1):
            wall = s['walls'].get(zone, {}); a = wall.get('area')
            coverage = None if a is None else a/(self.g['wallArea']/4)
            valid = coverage is not None and abs(coverage-1)<1e-6
            fw = wall.get('fModelScalar') if valid else None
            fa = wall.get('fEffective') if valid else None
            fw = None if fw is None else fw*(self.u/u)**2
            fa = None if fa is None else fa*(self.u/u)**2
            slope = s['p'].get(f'slope{j}')
            fp = None if slope is None else -2*dh*slope/u**2
            rows.append(dict(it=s['it'],segment=zone,wallErrorPct=err(fw),appliedErrorPct=err(fa),
                             pressureSlopeErrorPct=err(fp),wallDarcy=fw,appliedDarcy=fa,
                             pressureSlopeDarcy=fp,moodyDarcy=ref,wallArea=a,wallCoverage=coverage,
                             pressureCells=s['p'].get(f'cells{j}'),bulkActual=u,reHydraulic=u*dh/self.nu))
        with self.output.open('a',newline='') as f:
            csv.DictWriter(f,fieldnames=FIELDS).writerows(rows)
        out = [f'\n===== PIPE QUARTER MOODY ERRORS: iteration {s["it"]} =====',
               f'{"Segment":>14} {"Wall %":>12} {"Applied %":>12} {"P-slope %":>12}']
        for r in rows:
            out.append(f'{r["segment"]:>14} {fmt(r["wallErrorPct"]):>12} {fmt(r["appliedErrorPct"]):>12} {fmt(r["pressureSlopeErrorPct"]):>12}')
        return '\n'.join(out)+'\n\n'

    def consume(self, line):
        if not line.startswith(('NODALS_PIPE_QUARTER_PRESSURE ', 'NODALS_SST_G2 ', 'NODALS_F2_TRACTION_AUDIT ')): return ''
        v = {k:_safe_float(x) for k,x in KEYVAL.findall(line)}
        if v.get('it') is None: return ''
        i = int(v['it'])
        if line.startswith('NODALS_PIPE_QUARTER_PRESSURE '):
            if i%self.every: return ''
            old = self.flush()
            self.state = dict(it=i,p=v,walls={},bulk=None)
            return old
        s = self.state
        if s is None: return ''
        if i != s['it']:
            return self.flush() if i>s['it'] else ''
        if line.startswith('NODALS_SST_G2 '):
            q = v.get('inletFlux'); s['bulk'] = None if q is None or q<=0 else q/self.g['inletArea']
            if not self.traction: return self.flush()
        else:
            m = re.search(r'\bzone=(\S+)',line)
            if m and m.group(1) in self.zones:
                s['walls'][m.group(1)] = v
                if len(s['walls'])==4 and s['bulk'] is not None: return self.flush()
        return ''
