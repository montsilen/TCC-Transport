"""Independent geometry and cohort checks for the variable-size experiment."""
import json
from itertools import combinations
import pickle

import numpy as np
import pandas as pd

from extract_multicar_network import OUT
from diagnose_zs_near_misses import simulated_motion
from run_multicar_network import ARMS, geometry, human_motion
from summarize_zs_three_car import NEAR_MISS_THRESHOLD_M


def independent_min(paths,sizes,t,s,hits):
    # Separating axes for overlap; distances from corners to the opposite
    # box for disjoint rectangles. No polygon-distance library is used here.
    centres,axes,visible=[],[],[]
    for i,path in enumerate(paths):
        centres.append(np.stack([np.interp(s[:,i],path[:,0],path[:,j]) for j in (1,2)],axis=1))
        yaw=np.interp(s[:,i],path[:,0],path[:,3])
        forward=np.column_stack([np.cos(yaw),np.sin(yaw)])
        axes.append(np.stack((forward,forward[:,::-1]*[-1,1]),axis=1))
        visible.append((s[:,i]<=path[-1,0]+1e-8)&(t<=hits[i]+1e-8))
    best=np.inf
    for i,j in combinations(range(len(paths)),2):
        delta=centres[j]-centres[i]
        valid=visible[i]&visible[j]
        if np.isfinite(best):
            valid &= np.linalg.norm(delta,axis=1) <= best + (np.linalg.norm(sizes[i])+np.linalg.norm(sizes[j]))/2+1e-8
        if not valid.any():
            continue
        a,b,d=axes[i][valid],axes[j][valid],delta[valid]
        separated=np.zeros(len(d),dtype=bool)
        for ax in (a[:,0],a[:,1],b[:,0],b[:,1]):
            radius=(abs((a*ax[:,None,:]).sum(axis=-1))@(sizes[i]/2)
                    +abs((b*ax[:,None,:]).sum(axis=-1))@(sizes[j]/2))
            separated |= abs((d*ax).sum(axis=-1))>radius+1e-10
        if not separated.all():
            return 0.
        for p,q,shift,dim,other in ((a,b,-d,sizes[i],sizes[j]),(b,a,d,sizes[j],sizes[i])):
            for x,y in ((-1,-1),(-1,1),(1,-1),(1,1)):
                corner=shift+p[:,0]*dim[0]*x/2+p[:,1]*dim[1]*y/2
                outside=np.maximum(0,abs((q*corner[:,None,:]).sum(axis=-1))-other/2)
                best=min(best,float(np.linalg.norm(outside,axis=1).min()))
    return best


def main():
    scenes={s["event"]:s for s in pickle.loads((OUT/"samples.pkl").read_bytes())}
    data=pd.read_csv(OUT/"episodes.csv")
    assert data.groupby("event").arm.nunique().eq(len(ARMS)).all() and len(data)==len(scenes)*len(ARMS)
    assert data.groupby("event").segment_vehicle_m.nunique().eq(1).all()
    assert data.observed_contact.eq(data.observed_min_gap_m<=1e-8).all()
    complete=data.status.eq("complete")
    near=(data.observed_min_gap_m>1e-8)&(data.observed_min_gap_m<=NEAR_MISS_THRESHOLD_M)
    assert data.loc[complete,"near_miss"].eq(near[complete]).all() and data.loc[~complete,"near_miss"].isna().all()
    assert (data.reached.eq(data.vehicles)==complete).all()
    samples=data[data.arm.eq("human")].groupby(["kind","vehicles"]).event.first().tolist()
    samples+=data[data.observed_contact.eq(1)&data.arm.ne("free")].groupby("arm").event.first().tolist()
    samples+=data[~complete].groupby(["arm","status"]).event.first().tolist()
    samples=sorted(set(samples))
    validate=data.set_index(["event","arm"])
    max_error=0.; checked=0
    with np.load(OUT/"traces.npz") as traces:
        assert len(traces.files)==len(scenes)*(len(ARMS)-1)
        for event in samples:
            scene=scenes[event]
            paths,arc,initial,sizes=geometry(scene)
            for arm in ARMS:
                if arm=="human":
                    t,s,hits=human_motion(scene,paths,arc)
                else:
                    trace=traces[event+"__"+arm]
                    assert np.allclose(trace[0,1::2],initial) and np.all(trace[0,::2]==0)
                    assert np.all(np.diff(trace[:,::2],axis=0)>=-1e-9)
                    dv=np.diff(trace[:,1::2],axis=0)
                    assert np.all(dv>=-.4-1e-8) and np.all(dv<=.2+1e-8)
                    if len(trace)>1:
                        t,s,_=simulated_motion(trace,{"paths":paths})
                    else:
                        t,s=np.array([0.]),trace[:,::2]
                    hits=np.array([np.min(t[s[:,i]>=p[-1,0]-1e-8],initial=np.inf) for i,p in enumerate(paths)])
                gap=independent_min(paths,sizes,t,s,hits)
                error=abs(gap-validate.at[(event,arm),"observed_min_gap_m"])
                assert error<5e-7,(event,arm,gap,error)
                max_error=max(error,max_error);checked+=1
    result=dict(events=len(scenes),arms=len(ARMS),all_episode_labels=len(data),audited_events=len(samples),
                independently_checked_geometries=checked,max_gap_error_m=max_error)
    (OUT/"audit.json").write_text(json.dumps(result,indent=2),encoding="utf8")
    print(result)


if __name__=="__main__":
    main()
