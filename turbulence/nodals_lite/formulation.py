"""Case-level formulation selection; resolved values are saved in case.json."""
OPTIONS={
    "stabilization_metric": ("invariant", "legacy_jacobian"),
    "stabilization_model": ("bazilevs", "algebraic"),
    "wall_quadrature": ("symmetric_degree6", "legacy_duffy"),
}
def formulation_mode(cfg):
    mode=0
    for i,(key,options) in enumerate(OPTIONS.items()):
        val=cfg.setdefault(key,options[0])
        if val not in options:raise ValueError(f"{key}={val!r}; expected one of {options}")
        mode|=options.index(val)<<i
    return mode
def formulation_settings(cfg):
    return {k:cfg[k] for k in OPTIONS}
def note_restart_formulation(cp,cfg):
    import json
    if "formulation_settings" not in cp:
        print("WARNING: checkpoint has no formulation metadata; older online runs used legacy Jacobian and Duffy. Explicitly choose legacy options for exact continuation.",flush=True)
    else:
        saved=json.loads(str(cp["formulation_settings"]))
        if saved!=formulation_settings(cfg):print("WARNING: changing formulation on restart",saved,"->",formulation_settings(cfg),flush=True)
