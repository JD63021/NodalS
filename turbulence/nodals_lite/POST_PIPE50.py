"""Latest pipe50 checkpoint: Moody history, segment-wise errors, physical divergence."""
import pathlib,json,argparse,numpy as np
from mesh_input import boundary
ROOT=pathlib.Path(__file__).resolve().parent

def divergence(m,c,bf):
    X=c['X']; E=c['E']; u=c['u']; J=(X[E[:,1:]]-X[E[:,:1]]).transpose(0,2,1);V=abs(np.linalg.det(J))/6;g=np.einsum('ia,eab->eib',np.vstack([-np.ones(3),np.eye(3)]),np.linalg.inv(J));div=np.einsum('eia,eia->e',g,u[E]);base=div.copy();wall=m['wall_faces'];face,owner,opp=boundary(E)
    if bf:
        key=lambda f:np.ascontiguousarray(np.sort(f,axis=1),dtype=np.int64).view(np.dtype([('a','i8'),('b','i8'),('c','i8')])).ravel()
        fk=key(face);order=np.argsort(fk);idx=order[np.searchsorted(fk[order],key(wall))];we=owner[idx];wo=opp[idx];a,b,d=X[wall].transpose(1,0,2);n=np.cross(b-a,d-a);n/=np.linalg.norm(n,axis=1)[:,None];alpha=-20/27*np.einsum('fja,fa->f',u[wall],n);ids=np.array([[1,2,3],[0,2,3],[0,1,3],[0,1,2]])[wo];coef=27*alpha[:,None]*np.einsum('fja,fa->fj',g[we[:,None],ids],n);uniq,loc=np.unique(we,return_inverse=True);rest=np.ones(len(E),bool);rest[uniq]=False
        sq=np.sum(V[rest]*div[rest]**2);ab=np.sum(V[rest]*abs(div[rest]));peak=float(np.max(abs(div[rest]))) if rest.any() else 0.
        # Duffy 4x3x3 rule, degree-4 exact for squared BF3 divergence.
        a,aw=np.polynomial.legendre.leggauss(4);b,bw=np.polynomial.legendre.leggauss(3);a=(a+1)/2;aw/=2;b=(b+1)/2;bw/=2
        for i,x in enumerate(a):
            for j,y in enumerate(b):
                for l,z in enumerate(b):
                    N=np.array([(1-x)*(1-y)*(1-z),x,(1-x)*y,(1-x)*(1-y)*z]);ww=6*aw[i]*bw[j]*bw[l]*(1-x)**2*(1-y);Nf=N[ids];corr=np.sum(coef*Nf[:,[1,2,0]]*Nf[:,[2,0,1]],axis=1);v=div[uniq]+np.bincount(loc,weights=corr,minlength=len(uniq));sq+=ww*np.sum(V[uniq]*v*v);ab+=ww*np.sum(V[uniq]*abs(v));peak=max(peak,float(np.max(abs(v))))
    else:sq=np.sum(V*div**2);ab=np.sum(V*abs(div));peak=float(np.max(abs(div)))
    print(f'Physical divergence BF3 included={bf}: RMS={np.sqrt(sq/V.sum()):.8e} mean_abs(quadrature)={ab/V.sum():.8e} max_abs(sampled)={peak:.8e}; P1-only RMS={np.sqrt(np.sum(V*base**2)/V.sum()):.8e}')

def main():
    p=argparse.ArgumentParser();p.add_argument('run',nargs='?');a=p.parse_args();paths=[q.parent for q in (ROOT/'results').glob('*/history.json') if (q.parent/'case.json').exists() and json.loads((q.parent/'case.json').read_text()).get('pipe50_diagnostics')];out=pathlib.Path(a.run) if a.run else max(paths,key=lambda q:(q/'history.json').stat().st_mtime);h=json.loads((out/'history.json').read_text());cfg=json.loads((out/'case.json').read_text());rows=[r for r in h if 'moody' in r];r=rows[-1];print('Run:',out,'last saved iteration',h[-1]['it'],'last physical diagnostics',r['it']);print('Settings:',{k:cfg[k] for k in ('graddiv','supg','pspg','momentum_sweeps','pressure_rtol','scalar_rtol','flow_relaxation','relaxation','amg_rebuild_every')});print('it  wall%  whole_dp%  developed_slope%   y+   flux%     nonlinear_mom   nonlinear_cont   PCG k/tau  pressure_rtol k_rtol tau_rtol')
    for q in rows:
        print(f'{q["it"]:4d} {q["wall_friction_error_pct"]:+8.3f} {q["whole_moody_pct"]:+9.3f} {q["developed_moody_pct"]:+9.3f} {q["yp"]:7.2f} {q["outlet_flux_error_pct"]:+10.3e} {q["nonlinear_mom"]:12.4e} {q["nonlinear_cont"]:12.4e} {q["pcg"]:3d} {q["k_iterations"]:3d}/{q["tau_iterations"]:<3d} {q["pressure_true_rtol"]:.3e} {q["k_true_rtol"]:.3e} {q["tau_true_rtol"]:.3e}')
    print('\nQuarter errors vs smooth Moody: [0-12.5D, 12.5-25D, 25-37.5D, 37.5-50D]')
    for q in rows:
        if q['it']==1 or q['it']%100==0 or q is r:print(q['it'],'wall',np.round(q['quarter_wall_moody_pct'],3),'pressure',np.round(q['quarter_moody_pct'],3))
    print(f'\nRe={r["Re"]:.6g} Darcy Moody={r["moody"]:.9g} computed wall f={r["f_wall"]:.9g} developed f={r["f_pressure"]:.9g} dP={r["dp"]:.9g}; y+ mean/min/max={r["yp"]:.3f}/{r["yplus_min"]:.3f}/{r["yplus_max"]:.3f}; max section flux error={r["section_flux_error_pct"]:.6g}% wall max face mean={r["max_face_mean"]:.3e} wall sampled peak normal={r["wall_peak_3point"]:.3e}')
    print('Totals: PCG',sum(q['pcg'] for q in h),'pressure misses',sum(q['pressure_misses'] for q in h),'scalar misses',sum(q['scalar_misses'] for q in h),'last change u/p,k,tau',*[h[-1][k] for k in ('flow_change','k_change','tau_change')]);print('Last limiter counts:',{k:h[-1][k] for k in ('negative_k','negative_tau','tau_limited')})
    if (out/'result.json').exists():
        d=json.loads((out/'result.json').read_text());print('Converged:',d['converged'],'steps:',d['steps'],'total seconds:',d['seconds'],'loop seconds:',d['loop_seconds'],'tracked native MB:',d['peak_native_buffer_bytes']/1e6);cycles=d['cycle_timings'];print('Last production cycle s:',cycles[-1]['seconds'],'mean last 50 production cycles s:',np.mean([q['seconds'] for q in cycles[-50:]]))
    else:print('Incomplete run: no final result.json; checkpoint diagnostics only.')
    mesh=pathlib.Path(cfg['mesh']);mesh=mesh if mesh.is_absolute() else ROOT/mesh
    with np.load(mesh) as m,np.load(out/'checkpoint.npz') as c:divergence(m,c,cfg['bf3'])
if __name__=='__main__':main()
