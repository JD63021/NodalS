#!/usr/bin/env python3
"""Generate OF Foundation 12 steady CHT dictionaries on existing dual meshes."""
from pathlib import Path
import argparse, math, re, json
p=argparse.ArgumentParser(); p.add_argument('--case',default=str(Path.home()/'SPHEREX_OF12_POLY')); p.add_argument('--ranks',type=int,default=16); p.add_argument('--iterations',type=int,default=600); p.add_argument('--hot',type=float,default=400); p.add_argument('--cold',type=float,default=300); a=p.parse_args(); root=Path(a.case).resolve()
regions=('hot','cold','solid'); U=5.1504392913104295; D=.028361367203463224; nu=1.460735e-5; k=1.5*(.05*U)**2; omega=math.sqrt(k)/(.09**.25*.07*D)
expected={r:{r+'_inlet',r+'_outlet',r+'_to_solid'} for r in regions[:2]}; expected['solid']={'solid_to_hot','solid_to_cold','solid_exterior'}
# Inspect actual copied mesh, not merely the dual utility exit code.
for r in regions:
    mesh=root/'constant'/r/'polyMesh'
    for n in ('points','faces','owner','neighbour','boundary'):
        if not (mesh/n).is_file(): raise SystemExit(f'Missing {mesh/n}')
    s=(mesh/'boundary').read_text(); patches={n:(b,int(re.search(r'\bnFaces\s+(\d+);',b)[1])) for n,b in re.findall(r'(?m)^\s*(\w+)\s*\{([^{}]*)\}',s) if re.search(r'\bnFaces\s+\d+;',b)}
    live={n for n,(_,nf) in patches.items() if nf>0}
    if live!=expected[r]: raise SystemExit(f'{r}: unexpected active patches {live}, expected {expected[r]}')
    for n,(b,nf) in patches.items():
        if '_to_' in n and nf:
            if not re.search(r'\btype\s+mappedWall;',b) or not re.search(r'\bmethod\s+intersection;',b): raise SystemExit(f'{r}/{n}: expected mappedWall with intersection')
    log=root/f'log.checkMesh.{r}'
    if log.exists():
        t=log.read_text(); print(r, ' '.join(x.strip() for x in t.splitlines() if re.match(r'\s*(cells:|tetrahedra:|polyhedra:|Mesh non-orthogonality|Failed|Mesh OK)',x)))
        poly=re.search(r'\bpolyhedra:\s*(\d+)',t); tet=re.search(r'\btetrahedra:\s*(\d+)',t)
        if poly and tet and int(poly[1])==0 and int(tet[1])>0: raise SystemExit(f'{r}: log shows original tetrahedra, not dual mesh')
    else: print('WARNING: no dual checkMesh log',r)
    expected[r]=list(patches)  # Include any zero-sized patches in field dictionaries

def put(rel,body,cls='dictionary',obj=None):
    path=root/rel; path.parent.mkdir(parents=True,exist_ok=True)
    if path.exists() and not path.with_name(path.name+'.beforeCHT').exists(): path.with_name(path.name+'.beforeCHT').write_bytes(path.read_bytes())
    path.write_text(f'FoamFile\n{{\n    version 2.0;\n    format ascii;\n    class {cls};\n    location "{path.parent.relative_to(root)}";\n    object {obj or path.name};\n}}\n\n'+body.strip()+'\n')

def field(r,n,dim,internal,bc,vector=False):
    b='\n'.join(f'    {patch}\n    {{ {bc.get(patch,"type zeroGradient;")} }}' for patch in expected[r]); put(f'0/{r}/{n}',f'dimensions {dim};\ninternalField uniform {internal};\nboundaryField\n{{\n{b}\n}}','volVectorField' if vector else 'volScalarField')

def fixed(v): return f'type fixedValue; value uniform {v};'
def io(v): return f'type inletOutlet; inletValue uniform {v}; value uniform {v};'
def coupled(v): return f'type coupledTemperature; value uniform {v};'
put('constant/regionProperties','regions (fluid (hot cold) solid (solid));')
put('system/controlDict',f'''application foamMultiRun;
regionSolvers {{ hot fluid; cold fluid; solid solid; }}
startFrom startTime;
startTime 0;
stopAt endTime;
endTime {a.iterations};
deltaT 1;
writeControl timeStep;
writeInterval 100;
purgeWrite 0;
writeFormat binary;
writePrecision 10;
writeCompression off;
timeFormat general;
timePrecision 8;
runTimeModifiable true;
functions
{{
    #include "spherexFunctions"
}}''')
put('system/fvSolution','PIMPLE { nOuterCorrectors 1; }')
put('system/decomposeParDict',f'numberOfSubdomains {a.ranks};\nmethod scotch;')
base_schemes='''ddtSchemes { default steadyState; }
gradSchemes { default Gauss linear; }
laplacianSchemes { default Gauss linear limited 0.33; }
interpolationSchemes { default linear; }
snGradSchemes { default limited 0.33; }
fluxRequired { default no; p; }
wallDist { method meshWave; }'''
fluid_schemes=base_schemes+'''\ndivSchemes
{
    default Gauss linear;
    div(phi,U) bounded Gauss upwind;
    div(phi,k) bounded Gauss upwind;
    div(phi,omega) bounded Gauss upwind;
    div(phi,h) bounded Gauss upwind;
    div(phi,e) bounded Gauss upwind;
    div(phi,K) Gauss upwind;
    div(phi,Ekp) Gauss upwind;
}'''
fluid_solution='''solvers
{
    p { solver GAMG; smoother symGaussSeidel; tolerance 1e-7; relTol 0.1; maxIter 100; }
    pFinal { $p; }
    "(U|k|omega|h|e|T)" { solver smoothSolver; smoother symGaussSeidel; tolerance 1e-8; relTol 0.1; maxIter 100; }
    "(U|k|omega|h|e|T)Final" { solver smoothSolver; smoother symGaussSeidel; tolerance 1e-8; relTol 0.1; maxIter 100; }
}
PIMPLE
{
    momentumPredictor yes;
    nCorrectors 1;
    nNonOrthogonalCorrectors 1;
    consistent no;
}
relaxationFactors
{
    fields { p 0.3; }
    equations { U 0.7; k 0.7; omega 0.7; h 0.9; e 0.9; }
}'''
for r,temp,vec in [('hot',a.hot,f'(0 {-U} 0)'),('cold',a.cold,f'({U} 0 0)')]:
    i,o,w=r+'_inlet',r+'_outlet',r+'_to_solid'
    put(f'constant/{r}/physicalProperties',f'''thermoType
{{ type heRhoThermo; mixture pureMixture; transport const; thermo hConst; equationOfState rhoConst; specie specie; energy sensibleEnthalpy; }}
mixture
{{
    specie {{ molWeight 28.9; }}
    equationOfState {{ rho 1; }}
    thermodynamics {{ Cp 1000; Hf 0; }}
    transport {{ mu {nu}; Pr 1; }}
}}''')
    put(f'constant/{r}/momentumTransport','simulationType RAS;\nRAS { model kOmegaSST; turbulence on; printCoeffs on; }')
    put(f'constant/{r}/thermophysicalTransport','RAS { model eddyDiffusivity; Prt 0.85; }')
    put(f'system/{r}/fvSchemes',fluid_schemes); put(f'system/{r}/fvSolution',fluid_solution)
    field(r,'U','[0 1 -1 0 0 0 0]','(0 0 0)',{i:fixed(vec),o:'type pressureInletOutletVelocity; value uniform (0 0 0);',w:'type noSlip;'},True)
    field(r,'p','[1 -1 -2 0 0 0 0]',100000,{i:'type zeroGradient;',o:fixed(100000),w:'type zeroGradient;'})
    field(r,'T','[0 0 0 1 0 0 0]',temp,{i:fixed(temp),o:io(temp),w:coupled(temp)})
    field(r,'k','[0 2 -2 0 0 0 0]',k,{i:fixed(k),o:io(k),w:f'type kqRWallFunction; value uniform {k};'})
    field(r,'omega','[0 0 -1 0 0 0 0]',omega,{i:fixed(omega),o:io(omega),w:f'type omegaWallFunction; value uniform {omega};'})
    field(r,'nut','[0 2 -1 0 0 0 0]',k/omega,{i:'type calculated; value uniform 0;',o:'type calculated; value uniform 0;',w:'type nutUSpaldingWallFunction; value uniform 0;'})
    field(r,'alphat','[1 -1 -1 0 0 0 0]',k/omega/.85,{i:'type calculated; value uniform 0;',o:'type calculated; value uniform 0;',w:'type compressible::alphatJayatillekeWallFunction; Prt 0.85; value uniform 0;'})
put('constant/solid/physicalProperties','''thermoType
{ type heSolidThermo; mixture pureMixture; transport constIsoSolid; thermo eConst; equationOfState rhoConst; specie specie; energy sensibleInternalEnergy; }
mixture
{
    specie { molWeight 55.85; }
    equationOfState { rho 7800; }
    thermodynamics { Cv 500; Hf 0; }
    transport { kappa 15; }
}''')
put('system/solid/fvSchemes',base_schemes+'\ndivSchemes { default none; }')
put('system/solid/fvSolution','''solvers
{
    e { solver GAMG; smoother symGaussSeidel; tolerance 1e-8; relTol 0.1; maxIter 100; }
    eFinal { $e; }
}
PIMPLE { nNonOrthogonalCorrectors 1; }
relaxationFactors { equations { e 0.9; } }''')
mid=(a.hot+a.cold)/2
field('solid','T','[0 0 0 1 0 0 0]',mid,{'solid_to_hot':coupled(mid),'solid_to_cold':coupled(mid),'solid_exterior':'type zeroGradient;'})
field('solid','p','[1 -1 -2 0 0 0 0]',100000,{n:'type calculated; value uniform 100000;' for n in expected['solid']})
# Function objects use v12's select and weightField syntax. Flux weighting is by mass flow, not area.
func=[]
for r in regions[:2]:
    for side in ('inlet','outlet'):
        for label,op,fields,weight in [('pressure','areaAverage','p',''),('bulkT','average','T','weightField phi;'),('mass','sum','phi','')]:
            func.append(f'''{r}_{side}_{label}
{{
 type surfaceFieldValue;
 libs ("libfieldFunctionObjects.so");
 region {r};
 select patch;
 name {r}_{side};
 operation {op};
 fields ({fields});
 {weight}
 writeFields false;
 writeControl timeStep;
 writeInterval 10;
 log true;
}}''')
for r in regions:
    patches=' '.join([r+'_to_solid'] if r!='solid' else ['solid_to_hot','solid_to_cold','solid_exterior'])
    func.append(f'''{r}_heatFlux
{{
 type wallHeatFlux;
 libs ("libfieldFunctionObjects.so");
 region {r};
 patches ({patches});
 writeControl timeStep;
 writeInterval 10;
 log true;
}}''')
(root/'system/spherexFunctions').write_text('\n\n'.join(func)+'\n')
(root/'spherex_settings.json').write_text(json.dumps(dict(ranks=a.ranks,iterations=a.iterations,T_hot=a.hot,T_cold=a.cold,U=U,D=D,nu=nu,k=k,omega=omega,cp=1000),indent=2)+'\n')
(root/'spherex.foam').touch(); print('Prepared',root,'k=',k,'omega=',omega,'Re=',U*D/nu)
