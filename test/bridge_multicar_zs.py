"""Apply the generalized controller to the original matched ZS gate task."""
from concurrent.futures import ThreadPoolExecutor
import pickle
import numpy as np
import pandas as pd

from diagnose_zs_near_misses import simulated_motion
from extract_multicar_network import OUT
from run_multicar_network import kernel, score
from summarize_zs_three_car import NEAR_MISS_THRESHOLD_M


def main():
    zs=OUT.parent/"zs_three_car_longitudinal"
    old=pd.read_csv(zs/"spatial_safety_episodes.csv")
    old=old[old.downstream_m.eq(0)&old.arm.isin(["human","ttc"])]
    assert old.vehicles_reaching_endpoint.eq(3).all()
    scenes=[s for file in sorted(zs.glob("vehicle_tracks_*.pkl")) for s in pickle.loads(file.read_bytes()) if s["fifo_ok"]]
    run=kernel()
    def compare(sc):
        paths=[]
        for path,end in zip(sc["paths"],sc["gate"]):
            last=[end,*[np.interp(end,path[:,0],path[:,i]) for i in (1,2,3)]]
            paths.append(np.vstack((path[path[:,0]<end],last)))
        trace=np.empty((601,6));metrics=np.empty(3)
        count=run(3,np.concatenate(paths),np.array([len(p) for p in paths],dtype=np.int32),
                  np.ascontiguousarray(sc["ref_v"][0]),np.ascontiguousarray(sc["sizes"]),2,trace,metrics)
        if count==1:
            t,s=np.array([0.]),trace[:1,::2]
        else:
            t,s,_=simulated_motion(trace[:count],{"paths":paths})
        hits=np.array([np.min(t[s[:,i]>=p[-1,0]-1e-8],initial=np.inf) for i,p in enumerate(paths)])
        gap,_=score(paths,sc["sizes"],t,s,hits)
        complete=int(metrics[0])==0
        assert complete==np.isfinite(hits).all()
        return dict(event_id=sc["event"],general_complete=int(complete),general_observed_gap_m=gap,
                    general_near=int(1e-8<gap<=NEAR_MISS_THRESHOLD_M) if complete else np.nan,
                    general_observed_collision=int(gap<=1e-8))
    with ThreadPoolExecutor(max_workers=10) as workers:
        new=pd.DataFrame(workers.map(compare,scenes)).set_index("event_id")
    for arm in ("human","ttc"):
        group=old[old.arm.eq(arm)].set_index("event_id")
        new[arm+"_previous_near"]=group.near_miss
        new[arm+"_previous_collision"]=group.collision
    assert len(new)==880 and new.filter(like="_previous_").notna().all().all()
    new.to_csv(OUT/"zs_bridge.csv")
    print(new[new.general_complete.eq(1)].sum(numeric_only=True).to_string())


if __name__=="__main__":
    main()
