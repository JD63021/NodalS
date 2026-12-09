#!/usr/bin/env python3
"""Replot saved NodalS full-path cuts against Sudo (1998) Fig. 9.
No VTK dependency or new integration. Source CSVs are preserved.
"""
import argparse
import csv
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

BEND=np.pi  # Rc/D=2, 90-degree arc length / D
# Approximate manual digitization of triangle centres in Sudo et al. (1998),
# Fig. 9, printed p.48. Vertical axis is 100*Is. The upstream zero is approximate.
# Horizontal stations in the bend are angles, converted to centreline distance.
EX=np.array([[-BEND-1,0.0],[-BEND,.0062],[-2*BEND/3,.0145],[-BEND/3,.0356],[-BEND/6,.0441],[0,.0496],[.5,.0368],[1,.0342],[2,.0288],[5,.0150],[10,.0062]])
# Existing digitization of Kim et al. (2014), Fig.17, normalized by its own exit.
OF=np.array([[0,1],[.5,.82],[1,.64894],[2,.49291],[3,.39362],[4,.31915],[5,.24823],[6,.20567],[7,.16667],[8,.14362],[9,.12057],[10,.09752],[11,.08688],[12,.07624],[13,.06738],[14,.05674]])
MATCH=np.array([1.,2.,5.,10.])
NODAL=np.arange(1,12.01,.5)

def fit(x,y):
    if np.any(y<=0): raise ValueError('Nonpositive downstream intensity in log fit')
    b,a=np.polyfit(x,np.log(y),1)
    log=np.log(y); r2=1-np.sum((log-(a+b*x))**2)/np.sum((log-log.mean())**2)
    return float(-b),float(np.exp(a)),float(r2)

def read(path,name):
    with path.open(newline='') as h:
        rows=[(float(r['s_over_D_from_bend_exit']),float(r['Is'])) for r in csv.DictReader(h) if r['mesh']==name]
    if not rows: raise ValueError(f'No {name!r} in {path}')
    a=np.array(sorted(rows)); s,v=a.T
    if not np.isfinite(a).all() or np.any(v<0) or np.any(np.diff(s)<=0) or np.count_nonzero(s==0)!=1 or s[0]>-BEND-1 or s[-1]<12:
        raise ValueError(f'Incomplete or invalid full-path data for {name} in {path}')
    return a

def write(path,head,rows):
    with path.open('w',newline='') as h:
        w=csv.writer(h);w.writerow(head);w.writerows(rows)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--from',dest='src',type=Path,required=True)
    p.add_argument('--out',type=Path,default=None)
    p.add_argument('--of-exit',type=float,default=None,help='Verified OpenFOAM absolute exit intensity if available. Default: illustrative scaling to Sudo exit.')
    p.add_argument('--baselines',action='store_true',help='Also show original global and Alfeld no-grad-div curves as dashed lines.')
    p.add_argument('--barycentric-csv',type=Path,default=None,help='Optional later full-path barycentric grad-div CSV with same column format.')
    a=p.parse_args();src=a.src;out=a.out or src;out.mkdir(parents=True,exist_ok=True)
    original=src/'full_path_swirl.csv'
    cases=[('Global axial symmetry + grad-div',src/'full_path_graddiv_swirl.csv','Global axial symmetry + grad-div','C0','-'),
           ('Local symmetry-preserving split',original,'Local symmetry-preserving split','C1','-'),
           ('Alfeld split + grad-div',src/'full_path_alfeld_graddiv_swirl.csv','Alfeld split + grad-div','C2','-'),
           ('Barycentric split',original,'Barycentric split','C3','-')]
    if a.barycentric_csv:
        cases[-1]=('Barycentric split + grad-div',a.barycentric_csv,'Barycentric split + grad-div','C3','-')
    if a.baselines:
        cases += [('Global axial symmetry',original,'Global axial symmetry','C0',':'),('Alfeld split',original,'Alfeld split','C2',':')]
    ex0=float(EX[EX[:,0]==0,1].item()); ex=EX.copy();ex[:,1]/=ex0
    of0=ex0 if a.of_exit is None else a.of_exit
    if not np.isfinite(of0) or of0<=0: raise ValueError('--of-exit must be positive')
    eb,ec,er=fit(MATCH,np.interp(MATCH,*ex.T));ob,oc,orr=fit(MATCH,np.interp(MATCH,*OF.T))
    data=[];stats=[];matched=[];plotrows=[]
    expmatch=np.interp(MATCH,*ex.T)
    for name,filename,key,color,style in cases:
        z,v=read(filename,key).T;v0=float(v[z==0].item())
        if v0<=0:raise ValueError(f'Invalid exit intensity for {name}')
        norm=v/v0
        b,c,r=fit(NODAL,np.interp(NODAL,z,norm)); bm,cm,rm=fit(MATCH,np.interp(MATCH,z,norm))
        region=(z>=-BEND-1e-8)&(z<=0);zz=z[region];vv=v[region];ip=int(np.argmax(vv));peak=float(vv[ip]);angle=float(np.degrees((zz[ip]+BEND)/2))
        stats.append((name,v0,peak,angle,v0/peak,b,c,r,float(np.interp(10,z,norm)),str(filename)))
        matched.append((name,bm,cm,rm,float(np.sqrt(np.mean((np.interp(MATCH,z,norm)-expmatch)**2)))))
        plotrows.extend((name,x,iv,nv,'NodalS P1 vertex cut') for x,iv,nv in zip(z,v,norm))
        data.append((name,z,v,norm,b,color,style))
        print(f'{name}: Is_exit={v0:.7f}, Is_peak={peak:.7f}, peak angle={angle:.1f} deg, exit/peak={v0/peak:.4f}, beta={b:.5f}, matched beta={bm:.5f}')
    stats.append(('Sudo experiment',ex0,ex0,90.,1.,eb,ec,er,float(ex[-1,1]),'Sudo et al. (1998), Fig. 9, digitized'))
    matched += [('Sudo experiment',eb,ec,er,0.),('OpenFOAM RNG k-epsilon',ob,oc,orr,float(np.sqrt(np.mean((np.interp(MATCH,*OF.T)-expmatch)**2))))]
    plotrows.extend(('Sudo experiment',x,iv,nv,'Sudo 1998 Fig. 9 approximate digitization') for (x,iv),nv in zip(EX,ex[:,1]))
    plotrows.extend(('OpenFOAM RNG k-epsilon',x,of0*nv,nv,'Kim 2014 Fig. 17; absolute scaling illustrative' if a.of_exit is None else 'Kim 2014 Fig. 17; user-specified absolute exit') for x,nv in OF)
    write(out/'sudo1998_figure9_digitized.csv',['s_over_D_from_bend_exit','Is','Is_over_Is0'],[(x,iv,nv) for (x,iv),nv in zip(EX,ex[:,1])])
    write(out/'full_path_sudo1998_comparison_data.csv',['mesh','s_over_D_from_bend_exit','Is','Is_over_Is0','provenance'],plotrows)
    write(out/'full_path_sudo1998_peak_and_decay.csv',['mesh','Is_exit','Is_peak_in_bend','peak_angle_deg','exit_over_peak','beta_free','C_free','R2_log','I10_over_Is0','source'],stats)
    write(out/'full_path_sudo1998_matched_fits.csv',['mesh','beta_free','C_free','R2_log','RMSE_vs_Sudo_normalized'],matched)
    plt.rcParams.update({'font.size':11,'axes.spines.top':False,'axes.spines.right':False,'svg.fonttype':'none'})
    for normalized in (False,True):
        fig,ax=plt.subplots(figsize=(12.6,8.0));fig.subplots_adjust(left=.095,right=.975,top=.91,bottom=.255)
        ax.axvspan(-BEND,0,alpha=.09,color='gray',zorder=0)
        for name,z,v,norm,b,color,style in data:
            ax.plot(z,norm if normalized else v,color=color,ls=style,lw=2.3,label=fr'{name} ($\beta={b:.4f}$)')
        label=fr'OpenFOAM RNG $k$–$\varepsilon$ ($\beta={ob:.4f}$)'
        if not normalized and a.of_exit is None:label+=' [scaled]'
        ax.plot(OF[:,0],OF[:,1] if normalized else of0*OF[:,1],'k--',lw=2,label=label)
        ax.plot(EX[:,0],ex[:,1] if normalized else EX[:,1],color='black',ls='-',lw=1.25,marker='^',ms=6.7,mfc='white',mew=1.4,label=fr'Sudo experiment ($\beta={eb:.4f}$)',zorder=10)
        for z in (-BEND,0):ax.axvline(z,color='.45',lw=1,ls=':')
        ax.set(xlim=(-5-BEND,15),ylim=(0,None),xlabel='Centreline distance from bend exit, $s/D$',ylabel=r'Normalized swirl intensity, $I_s(s)/I_s(0)$' if normalized else r'Absolute dimensionless swirl intensity, $I_s(s)$',title='Secondary-flow generation and decay | Sudo 90° bend | Re = 60,000')
        ax.set_xticks([-5-BEND,-BEND,0,3,6,9,12,15],['−8.14','−3.14','0','3','6','9','12','15']);ax.grid(alpha=.22)
        for z,t in [(-BEND-2.5,'Upstream'),(-BEND/2,'90° bend'),(7.5,'Downstream')]:ax.text(z,.98,t,transform=ax.get_xaxis_transform(),ha='center',va='top',fontsize=10)
        ax.legend(loc='upper right',bbox_to_anchor=(1,.91),fontsize=9,frameon=True)
        fig.text(.095,.172,'References: Sudo, Sumida & Hibara (1998), Fig. 9 (triangles); Kim, Yadav & Kim (2014), Fig. 17 (OpenFOAM). Digitized data.',fontsize=9.3)
        fig.text(.095,.139,r'Kim et al., Eq. 3: $I_s(L)/I_s(0)=\exp(-\beta_s L/D)$, $\beta_s=0.21$ for $R_c/D=3$, $50{,}800\leq Re\leq203{,}200$.',fontsize=9.3)
        fig.text(.095,.106,r'Legend: free-amplitude fit $I_s(L)/I_s(0)=C\exp(-\beta L/D)$; NodalS 1–12D; references 1, 2, 5, 10D. Present $R_c/D=2$.',fontsize=9.3)
        note='OpenFOAM absolute curve scaled to the experimental exit intensity; not an independently verified absolute CFD result.' if not normalized and a.of_exit is None else ('OpenFOAM absolute curve uses the user-specified exit intensity.' if not normalized else 'Normalization uses each dataset’s own bend-exit intensity; reference data are not extrapolated.')
        fig.text(.095,.073,note,fontsize=9.3)
        fig.text(.095,.04,'Sudo DOI: 10.1007/s003480050206  |  Kim DOI: 10.1080/19942060.2014.11015509  |  NodalS: P1 vertex velocity only.',fontsize=9.1)
        stem='full_path_normalized_sudo1998' if normalized else 'full_path_absolute_sudo1998'
        for ext in ('png','svg'):
            fig.savefig(out/f'{stem}.{ext}',dpi=300);print(out/f'{stem}.{ext}')
        plt.close(fig)
    print(f'Sudo Fig.9: exit={ex0:.5f}, beta={eb:.5f}; OpenFOAM beta={ob:.5f}')
    print('OUTPUT:',out)

if __name__=='__main__':main()
