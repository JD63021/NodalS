# T4 — Turbulent constant wall temperature (centroid wall resistance)

Requires installed T1 `run_temperature.py` and T3 `run_temperature_t3.py`. Does not modify any existing flow, thermal or native files. Run from nodals_lite root. Default case explicitly selects the stable 600-iteration k-tau run, not the earlier k-omega run. This flow did not formally meet the stopping criterion; inspect saved diagnostics. No flow rerun needed.

```
xdg-open cases/thermal_T4_pipe50_cwt.case
OPENBLAS_NUM_THREADS=1 python run_temperature_t4.py cases/thermal_T4_pipe50_cwt.case
python POST_TEMPERATURE_T4.py cases/thermal_T4_pipe50_cwt.case
python POST_TEMPERATURE_T4.py cases/thermal_T4_pipe50_cwt.case --plot
```

T4 reuses T3 conservative sensible-temperature transport (relative to inlet temperature), variable eddy diffusivity, BF3 volume reconstruction, integrated zero wall advective flux assumption and SUPG. It does not change the velocity or solve SST. At each wall face q = h*(Tw-Tc), h=rho*cp*u_tau/Tplus; Tc is the mean of the four adjacent tetrahedron nodal temperatures. Tw is physical wall temperature, not a strong Dirichlet condition on the numerical P1 wall nodes. For a face area a, the fluid matrix gets a*h/(rho*cp)/12 in each of its three face test rows and four owner-tet columns. The RHS gets a*h*(Tw-Tin)/(rho*cp)/3 in each face row. This operator is generally nonsymmetric, intentionally consistent with the T3 face load. Inlet sensible-temperature DOFs are fixed to zero. The wall flux is implicit and not prescribed; one linear solve suffices. No adaptive sampling yet. LU is the tested default; optional GPU BiCGStab depends on the existing T1 GPU library and is untested here.

The CWT DNS reference is Nu=114.8 at Re_b=44001, Pr=1, Re_tau=1131.97, from https://newton.dma.uniroma1.it/pipe_prandtl/ (CWT/RETAU1140_Pr1). CHF reference 116.6 is not used to score T4. Reference is automatically suppressed when Re or Pr does not match the configured range. The 30–40D window is retained; verify axial development. Bulk-decay Nu is an approximate independent check using developed section flow and polygon perimeter; axial diffusion and flow variation are neglected. Discrete energy check includes inlet reaction; direct end-flux energy check uses wall-model heat and independently recovered end fluxes (not independent wall-flux measurement). The P1 wall trace need not match physical Tw. The matrix is not a classical symmetric trace-to-trace Robin operator and is not yet a validated CHT interface; future solid coupling must use equal and opposite interface heat loads.

Built-in checks: wall matrix constant-field identity, face-flux replay against T3 residual, linear residual, heat-flow reversal area, energy balance, y+ and flux range, local Nu, section flow, temperature extrema, VTK field output and wall-face quantities in NPZ. No positivity guarantee for SUPG or the nonlocal wall operator.

Local CPU test on 69,120 tets using prescribed synthetic velocity, eddy viscosity and wall friction (not production SST): Nu 122.88746, bulk decay 121.80273, linear residual 1.36e-14, flux replay 1.81e-16, discrete energy imbalance -1.54e-13%, direct end-flux imbalance -1.02%. No reverse wall heat flux. Production checkpoint not accessible locally; run on workstation to establish accuracy. No source commits or GPU builds performed.
