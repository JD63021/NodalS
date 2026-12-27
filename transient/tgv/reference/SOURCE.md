# Taylor–Green vortex reference at Re = 1600

The accompanying CSV contains time and four spatially averaged diagnostics from the [Incompact3d TGV_Re1600.dat table](https://github.com/xcompact3d/Incompact3d/blob/master/examples/TGV-Taylor-Green-vortex/TGV_Re1600.dat). The source file is dated 14 December 2018. Its Git blob identifier is 77056ca0408178140757c90c91d8999f0becc1e2. This extract retains the first five numerical columns, renames their headers, uses comma separation and removes redundant decimal zeros. All 1,001 times are retained. No plotted curve was digitized.

Please cite the source paper when using these data.

Thibault Dairay, Eric Lamballais, Sylvain Laizet and John Christos Vassilicos (2017). [Numerical dissipation vs. subgrid-scale modelling for large eddy simulation](https://doi.org/10.1016/j.jcp.2017.02.035). Journal of Computational Physics 337, 252–274.

The reference is an incompressible DNS on the equivalent of a uniform 512³ grid over the full periodic cube. The authors used symmetry to compute an octant. The NodalS runs solve the full cube. Both use unit velocity and length scales and kinematic viscosity 1/1600.

| CSV field | Definition |
|---|---|
| time | Dimensionless time, 0 to 20 every 0.02 |
| energy | Volume mean of half the squared speed |
| decay | Authors' total loss rate of kinetic energy |
| viscous | Viscosity times the volume mean squared velocity gradient |
| enstrophy | Volume mean of half the squared vorticity magnitude |

The numerical enstrophy column starts at 0.375. The DNS molecular loss is approximately twice the viscosity times enstrophy. This is a useful normalization check against the tabulated values. The code uses the tabulated numbers directly.

The NodalS molecular loss is evaluated for its deviatoric stress. With viscosity ν, enstrophy Z and the volume mean squared velocity divergence d², that loss rate in a periodic box is 2νZ + (4/3)νd². The second term vanishes for incompressible flow. The comparison keeps this small contribution to the NodalS energy balance.
