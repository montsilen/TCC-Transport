"""Roll out and score variable-size groups on the same observed spatial paths."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import ctypes
import io
from itertools import combinations
from pathlib import Path
import pickle
import subprocess
from zipfile import ZipFile, ZIP_DEFLATED

import numpy as np
import pandas as pd
import shapely

from diagnose_zs_near_misses import simulated_motion
from extract_multicar_network import OUT
from summarize_zs_three_car import NEAR_MISS_THRESHOLD_M

ARMS = ("human", "free", "fixed_discount", "ttc", "joint_fast", "idm")


def geometry(scene):
    obs = scene["states"]
    arc = np.c_[np.zeros(len(obs)),np.linalg.norm(np.diff(obs[:,:,:2],axis=1),axis=2).cumsum(axis=1)]
    paths = []
    for s,track in zip(arc,obs):
        path=np.column_stack((s,track[:,:2],np.unwrap(track[:,2])))
        paths.append(np.ascontiguousarray(path[np.r_[True,np.diff(s)>1e-9]]))
    return paths,arc,obs[:,0,3].copy(),np.ascontiguousarray(np.median(obs[:,:,5:7],axis=1))


def score(paths,sizes,t,stations,hits):
    poses,visible=[],[]
    for i,path in enumerate(paths):
        s=stations[:,i]
        x,y,theta=[np.interp(s,path[:,0],path[:,j]) for j in (1,2,3)]
        xy=np.stack((x,y),axis=1)
        axis=np.column_stack((np.cos(theta),np.sin(theta)))
        a=axis*sizes[i,0]/2
        b=axis[:,::-1]*[-1,1]*sizes[i,1]/2
        poly=shapely.polygons(xy[:,None,:]+np.stack([a+b,a-b,-a-b,-a+b],axis=1))
        poses.append((xy,poly))
        visible.append((s<=path[-1,0]+1e-8)&(t<=hits[i]+1e-8))
    minimum=np.inf
    pair=(-1,-1)
    for i,j in combinations(range(len(paths)),2):
        ok=visible[i]&visible[j]
        assert ok[0]
        centers=np.linalg.norm(poses[i][0]-poses[j][0],axis=1)
        radius=(np.linalg.norm(sizes[i])+np.linalg.norm(sizes[j]))/2
        # Centre distance minus both circumradii is a rigorous lower bound.
        if not np.isfinite(minimum):
            k=np.argmin(np.where(ok,centers,np.inf))
            minimum=float(shapely.distance(poses[i][1][k],poses[j][1][k]))
            pair=(i,j)
        check=ok & (centers<=minimum+radius+1e-8)
        if check.any():
            gap=shapely.distance(poses[i][1][check],poses[j][1][check]).min()
            if gap<minimum:
                minimum,pair=float(gap),(i,j)
    return minimum,pair


def human_motion(scene,paths,arc):
    clock=scene["states"][0,:,4]-scene["states"][0,0,4]
    hits=np.array([clock[np.searchsorted(a,p[-1,0])] for a,p in zip(arc,paths)])
    t=np.unique(np.r_[np.arange(0,hits.max(),.02),hits])
    return t,np.column_stack([np.interp(t,clock,a) for a in arc]),hits


def kernel():
    dll=OUT/"network.dll"
    src=Path(__file__).with_name("multicar_network_kernel.cpp")
    subprocess.run(["g++","-std=c++17","-O3","-shared","-static-libgcc","-static-libstdc++",
                    str(src),"-o",str(dll)],check=True)
    run=ctypes.CDLL(str(dll)).simulate_network
    real=np.ctypeslib.ndpointer(dtype=np.float64,flags="C_CONTIGUOUS")
    ints=np.ctypeslib.ndpointer(dtype=np.int32,flags="C_CONTIGUOUS")
    run.argtypes=[ctypes.c_int,real,ints,real,real,ctypes.c_int,real,real]
    run.restype=ctypes.c_int
    return run


def evaluate(scene,run):
    paths,arc,initial,sizes=geometry(scene)
    n=len(paths)
    geom=np.concatenate(paths)
    counts=np.array([len(p) for p in paths],dtype=np.int32)
    ends=np.array([p[-1,0] for p in paths])
    rows,traces=[],{}
    for arm in ARMS:
        status,urgent,recovery="complete",0,0
        if arm=="human":
            t,s,hits=human_motion(scene,paths,arc)
        else:
            buf=np.empty((601,2*n))
            metrics=np.empty(3)
            length=run(n,geom,counts,initial,sizes,ARMS.index(arm)-1,buf,metrics)
            trace=buf[:length].copy()
            traces[arm]=trace
            assert np.isfinite(trace).all() and np.all(np.diff(trace[:,::2],axis=0)>=-1e-9)
            status=("complete","no_joint_action","timeout")[int(metrics[0])]
            urgent,recovery=map(int,metrics[1:])
            if length==1:
                t,s=np.array([0.]),trace[:,::2]
            else:
                t,s,_=simulated_motion(trace,{"paths":paths})
            hits=np.full(n,np.inf)
            for i,end in enumerate(ends):
                ix=np.flatnonzero(s[:,i]>=end-1e-8)
                if len(ix):
                    hits[i]=t[ix[0]]
            assert (status=="complete")==np.isfinite(hits).all()
        gap,pair=score(paths,sizes,t,s,hits)
        contact=gap<=1e-8
        close=(not contact and gap<=NEAR_MISS_THRESHOLD_M)
        rows.append(dict(event=scene["event"],dataset=scene["dataset"],site=scene["site"],kind=scene["kind"],
                         recording=scene["recording"],vehicles=n,pattern=scene["pattern"],arm=arm,status=status,
                         segment_vehicle_m=ends.sum(),reached=int(np.isfinite(hits).sum()),
                         observed_min_gap_m=gap,closest_ids=" ".join(str(scene["ids"][i]) for i in pair),
                         observed_contact=int(contact),observed_close_without_contact=int(close),
                         near_miss=int(close) if status=="complete" else np.nan,
                         collision=int(contact) if contact or status=="complete" else np.nan,
                         finish_s=hits.max() if status=="complete" else np.nan,
                         elapsed_s=t[-1],urgent_edges=urgent,recovery_steps=recovery))
    return scene["event"],rows,traces


def aggregate(data):
    out=[]
    for cohort,arms in [("all_started",ARMS),("all_completed",ARMS),("human_ttc_completed",("human","ttc"))]:
        d=data[data.arm.isin(arms)]
        if cohort!="all_started":
            completed=d.status.eq("complete").groupby(d.event).all()
            d=d[d.event.isin(completed[completed].index)]
        for key in ("overall","kind","vehicles","dataset","site","pattern"):
            group=d.assign(overall="all") if key=="overall" else d
            for (value,arm),g in group.groupby([key,"arm"]):
                ok=g.status.eq("complete")
                out.append(dict(cohort=cohort,stratum=key,value=value,arm=arm,
                                events=len(g),completed=ok.sum(),completion_rate=ok.mean(),
                                contact_observed=g.observed_contact.sum(),safe_complete=(ok & g.observed_contact.eq(0)).sum(),
                                near_miss_complete=g.loc[ok,"near_miss"].sum(),
                                near_miss_rate_complete=g.loc[ok,"near_miss"].mean(),
                                collision_rate_complete=g.loc[ok,"observed_contact"].mean(),
                                mean_finish_s_complete=g.loc[ok,"finish_s"].mean()))
    return pd.DataFrame(out)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers",type=int,default=8)
    args=parser.parse_args()
    scenes=pickle.loads((OUT/"samples.pkl").read_bytes())
    run=kernel()
    rows=[]
    tmp=OUT/"traces.partial.npz"
    with ZipFile(tmp,"w",compression=ZIP_DEFLATED,compresslevel=2) as archive, ThreadPoolExecutor(max_workers=args.workers) as pool:
        tasks=[pool.submit(evaluate,s,run) for s in scenes]
        for number,task in enumerate(as_completed(tasks),1):
            event,batch,traces=task.result()
            rows.extend(batch)
            for arm,array in traces.items():
                contents=io.BytesIO()
                np.save(contents,array,allow_pickle=False)
                archive.writestr(event+"__"+arm+".npy",contents.getvalue())
            if number%50==0: print(number,"/",len(scenes),flush=True)
    tmp.replace(OUT/"traces.npz")
    data=pd.DataFrame(rows).sort_values(["event","arm"])
    assert not data.duplicated(["event","arm"]).any() and len(data)==len(scenes)*len(ARMS)
    data.to_csv(OUT/"episodes.csv",index=False)
    summary=aggregate(data)
    summary.to_csv(OUT/"summary.csv",index=False)
    print(summary.query("stratum=='overall'").to_string(index=False))


if __name__=="__main__":
    main()
