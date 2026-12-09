// Geometry only is extruded/revolved. The mesh is independently generated
// on the fused volume: no Layers, Transfinite or Recombine directives.
SetFactory("OpenCASCADE");
DefineConstant[ h = {0.006, Min 0.002, Max 0.025, Name "Parameters/Target edge size (m)"} ];
D = 0.104; R = D/2; Rc = 2*D;
Lup = 5*D; Ldown = 15*D;
Disk(1) = {-Lup, 0, 0, R, R};
// Map the disk normal from +z to +x and keep its seam in z=0.
Rotate {{1,1,1}, {-Lup,0,0}, 2*Pi/3} { Surface{1}; }
a() = Extrude {Lup,0,0} { Surface{1}; };
b() = Extrude {{0,0,1}, {0,Rc,0}, Pi/2} { Surface{a(0)}; };
c() = Extrude {0,Ldown,0} { Surface{b(0)}; };
vol() = BooleanUnion{ Volume{a(1),b(1)}; Delete; }{ Volume{c(1)}; Delete; };
If (#vol() != 1)
  Error("Expected exactly one fused fluid volume");
EndIf
// Retain only z >= 0, mesh that half, then reflect its connectivity.
box = newv;
Box(box) = {-Lup-0.1,-R-0.1,0, Lup+Rc+R+0.2, Rc+Ldown+R+0.2,R+0.1};
half() = BooleanIntersection{ Volume{vol()}; Delete; }{ Volume{box}; Delete; };
If (#half() != 1)
  Error("Expected one half-volume");
EndIf
Geometry.OCCBoundsUseStl = 1;
eps = 1e-5;
inlet() = Surface In BoundingBox{-Lup-eps,-R-eps,-R-eps,-Lup+eps,R+eps,R+eps};
outlet() = Surface In BoundingBox{Rc-R-eps,Rc+Ldown-eps,-R-eps,Rc+R+eps,Rc+Ldown+eps,R+eps};
If (#inlet() != 1 || #outlet() != 1)
  Error("Could not identify unique inlet/outlet disks");
EndIf
sym() = Surface In BoundingBox{-Lup-0.1,-R-0.1,-eps,Rc+R+0.1,Rc+Ldown+R+0.1,eps};
If (#sym() < 1)
  Error("Missing reflection interface");
EndIf
wall() = Unique(Abs(CombinedBoundary{ Volume{half()}; }));
wall() -= sym();
wall() -= inlet();
wall() -= outlet();
Physical Surface("inlet",1) = {inlet()};
Physical Surface("outlet",2) = {outlet()};
Physical Surface("wall",3) = {wall()};
Physical Volume("fluid",4) = {half()};
Physical Surface("symmetry",5) = {sym()};
Mesh.Algorithm = 5; // 2D Delaunay
Mesh.Algorithm3D = 1; // 3D Delaunay
Mesh.ElementOrder = 1;
Mesh.RecombineAll = 0;
Mesh.MeshSizeMin = h;
Mesh.MeshSizeMax = h;
Mesh.MeshSizeFromPoints = 0;
Mesh.MeshSizeFromCurvature = 0;
Mesh.MeshSizeExtendFromBoundary = 0;
Mesh.Optimize = 1;
Mesh.OptimizeNetgen = 0;
Mesh.MshFileVersion = 2.2;
Mesh.Binary = 0;
Mesh.SaveAll = 0;
