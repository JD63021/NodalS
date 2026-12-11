"""Exact nearest wall triangle distances, optionally packed and OpenMP parallel."""
import ctypes as ct
import os
from pathlib import Path
import time
import numpy as np
ROOT=Path(__file__).resolve().parent
P=ct.c_void_p

def evaluate(X,E,wf,mask,light=True,threads=16,packed=True,reference=False,formulation=0):
    start=time.perf_counter()
    X=np.ascontiguousarray(X,dtype=np.float64);E=np.ascontiguousarray(E,dtype=np.int32);wf=np.ascontiguousarray(wf,dtype=np.int32);mask=np.ascontiguousarray(mask,dtype=np.int32)
    ne=len(E)
    if ne==0 or len(wf)==0 or threads<1:raise ValueError('empty mesh/walls or invalid thread count')
    if reference and (threads!=1 or packed):raise ValueError('legacy reference requires one thread and dense layout')
    if 27*ne>np.iinfo(np.int32).max:raise ValueError('wall distance indexing exceeds int32 limit')
    off=None
    if packed and light:
        off=np.empty(ne+1,dtype=np.int32);off[0]=0;np.cumsum(np.where(mask!=0,27,4),dtype=np.int32,out=off[1:]);d=np.empty(int(off[-1]),dtype=np.float64)
    else:d=np.zeros((ne,27),dtype=np.float64)
    dl=ct.CDLL(str(Path(os.environ.get('NODALS_CPU_OMP_LIBDIR',str(ROOT/'build')))/'libdistance.so'));ptr=lambda x:None if x is None else x.ctypes.data_as(P)
    timing=np.zeros(2);actual=ct.c_int(1);t=time.perf_counter()
    if reference:
        fn=dl.wall_distances_light_mode;fn.argtypes=[P,ct.c_int,P,ct.c_int,P,P,P,ct.c_int,ct.c_int];fn.restype=ct.c_int
        status=fn(ptr(X),ne,ptr(E),len(wf),ptr(wf),ptr(d),ptr(mask),int(light),int(formulation));timing[1]=time.perf_counter()-t
    else:
        fn=dl.wall_distances_parallel_mode;fn.argtypes=[P,ct.c_int,P,ct.c_int,P,P,P,ct.c_int,P,ct.c_int,P,ct.POINTER(ct.c_int),ct.c_int];fn.restype=ct.c_int
        status=fn(ptr(X),ne,ptr(E),len(wf),ptr(wf),ptr(d),ptr(mask),int(light),ptr(off),threads,ptr(timing),ct.byref(actual),int(formulation))
    if status:raise RuntimeError(f'wall distance failure code {status}')
    info=dict(wall_threads_requested=threads,wall_threads_actual=actual.value,wall_distance_layout='packed' if off is not None else 'dense',wall_distance_reference=reference,wall_distance_value_bytes=d.nbytes,wall_distance_offset_bytes=0 if off is None else off.nbytes,wall_distance_queries=int(4*ne+23*np.count_nonzero(mask)) if light else 27*ne,wall_tree_seconds=float(timing[0]),wall_query_seconds=float(timing[1]),wall_distance_total_seconds=time.perf_counter()-start)
    return d,off,info
