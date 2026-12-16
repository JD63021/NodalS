import json
import numpy as np
from pathlib import Path

root = Path("results")

rc = root/"spherex_T10B_thermal_20261215_142948_287122"
ra = max(root.glob("spherex_T10B_advective_*"),
         key=lambda p:p.name)

probes = {
    "hot":[6309,6310],
    "cold":[3447],
    "solid":[28751]
}

for label,R in [("CONSERVATIVE",rc),("ADVECTIVE",ra)]:

    print("\n"+"="*65)
    print(label)
    print(R.resolve())

    d = json.loads((R/"thermal_result.json").read_text())

    print("Mean heat duty W:",
          0.5*(d["hot_to_solid_W"]+d["solid_to_cold_W"]))

    print("Hot outlet K:",d["flow"]["hot"]["Tout_K"])
    print("Cold outlet K:",d["flow"]["cold"]["Tout_K"])
    print("Thermal residual:",d["thermal_global_rel"])
    print("Raw energy mismatch %:",
          d["raw_hot_cold_advective_mismatch_pct"])
    print("Energy imbalance with reactions %:",
          d["global_energy_error_with_inlet_reactions_pct"])

    print("Constant-field defect:",
          d.get("constant_field_row_error","not recorded"))

    print("Column balance defect W:",
          d.get("column_balance_defect_W","not recorded"))

    with np.load(R/"thermal_checkpoint.npz") as z:
        T = z["T"].ravel()

    offset = 0

    for name in ("hot","cold","solid"):

        with np.load(R/(name+"_frozen.npz")) as z:
            X,E = z["X"],z["E"]

        t = T[offset:offset+len(X)]
        offset += len(X)

        print("\nREGION:",name.upper())
        print("Minimum K:",t.min())
        print("Maximum K:",t.max())
        print("Maximum node:",np.argmax(t))
        print("Percentiles 95/99/99.9:",
              np.percentile(t,[95,99,99.9]))

        for limit in (400,410,420,450,500,600):
            n = np.count_nonzero(t>limit)
            print(f"T>{limit} K: {n:8d} "
                  f"({100*n/len(t):.6f}%)")

        for node in probes[name]:
            ids = np.flatnonzero(np.any(E==node,axis=1))
            tc = t[E[ids]].mean(axis=1)

            print("Probe node:",node)
            print("  Nodal temperature:",t[node])
            print("  Incident centroid T min/median/max:",
                  np.percentile(tc,[0,50,100]))

    assert offset==len(T)

    print("\nVTU:",(R/"CHT_complete.vtu").resolve())
