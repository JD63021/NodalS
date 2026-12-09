import pathlib,sys,json,numpy as np
root=pathlib.Path(__file__).resolve().parent
out=pathlib.Path(sys.argv[1]) if len(sys.argv)>1 else max((root/'results').glob('shellsphere_dd5*/history.json'),key=lambda p:p.stat().st_mtime).parent
# Reuse original physical postprocessor and add distributed phase timings.
import subprocess
subprocess.run([sys.executable,str(root/'POST_SHELLSPHERE.py'),str(out)],check=True)
if (out/'result.json').exists():
 d=json.loads((out/'result.json').read_text());rows=d['cycle_timings'][-10:];print('DD5 tracked phase peak per GPU MB:',np.asarray(d['rank_phase_peak_bytes'])/1e6);print('Last 10 cycles phase mean seconds:')
 for k in rows[-1]['phase']:print(' ',k,np.mean([r['phase'][k] for r in rows]))
 print('Global host CSR setup and stage field transfers remain; phase peaks are tracked allocations, not total driver memory.')
