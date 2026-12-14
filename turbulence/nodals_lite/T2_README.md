# T2: fully developed laminar pipe, constant wall temperature

Additive kit. Install in `turbulence/nodals_lite` alongside T1; does not overwrite the T1 runner, flow solver or native libraries. Run from that directory:

```
xdg-open cases/thermal_T2_pipe50_cwt.case
OPENBLAS_NUM_THREADS=1 python run_temperature_cwt.py cases/thermal_T2_pipe50_cwt.case
python POST_TEMPERATURE_CWT.py cases/thermal_T2_pipe50_cwt.case
python POST_TEMPERATURE_CWT.py cases/thermal_T2_pipe50_cwt.case --plot
```

Uses latest completed L03 flow checkpoint by default. Set `flow_run` explicitly to pin a run. T1's `run_temperature.py` must be present. Same P1/SUPG constant-property assembly as T1 with zero imposed wall flux, both inlet and wall temperature Dirichlet, natural zero outlet conductive flux. Inlet advective boundary term included in conservative assembly. All wall nodes (including the inlet rim) take wall temperature; remaining inlet nodes take inlet temperature. The ideal abrupt thermal inlet has an incompatible corner value, so interpolated inlet temperature is not perfectly uniform near the rim. Report actual flux-weighted inlet temperature. Reaction split assigns shared corner nodes to wall; local corner heat flux and integrated split are mesh-dependent.

For the classical Graetz limit (negligible axial conduction, fully developed parabolic flow), Nu_D = 3.6567934578. Compare 30–40D, not outlet or inlet. Three separate estimates: nodal wall reactions / lumped wall area, direct adjacent-element P1 gradient averaged over axial slabs, and exponential decay of bulk temperature deficit using actual developed flow and polygon perimeter. Reaction estimate is the primary consistent FE diagnostic; direct gradient is not expected to match to the same accuracy on a coarse mesh. Global discrete balance is based on the sum of wall and inlet-only Dirichlet reactions; independent direct-gradient balance includes all boundary conductive fluxes. In advective form the divergence defect is included in the discrete balance. Conservative transport is applied to T minus inlet reference temperature as in T1. Local mass defects may influence thermal results. No claim of exact physical energy conservation from a discrete reaction balance alone.

Preliminary test (prescribed P1 parabolic velocity, 69120 tets, Re=200, Pr=1): reaction Nu 3.6706754 (+0.3796%), direct Nu 4.1077455 (+12.3319%), bulk-decay Nu 3.6346679 (-0.6051%), normalized radial deficit RMS 0.3798%, direct energy imbalance -18.15%, discrete energy imbalance near roundoff, linear residual 3.4e-15. Direct flux is affected by first-order gradients and abrupt inlet heating. Actual L03 checkpoint was not available in preparation environment; production validation is pending. The optional GPU BiCGStab interface is inherited from T1, not tested here.
