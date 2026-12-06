"""Verify exported ZS rollouts independently and produce paired results."""
import hashlib
import json
from pathlib import Path
import pickle

import numpy as np
import pandas as pd

from run_zs_three_car import ARMS, OUT, SAMPLES, SOURCE, fastest


def clearance_from_trace(flat, sc):
    state=flat.reshape(-1,3,2)
    p,v=state[:,:,0],state[:,:,1]
    dv=np.diff(v,axis=0)
    dp=np.diff(p,axis=0)
    changing=abs(dv)>1e-10
    duration=np.full_like(dp,.1)
    duration[changing]=np.clip(2*(v[1:]*.1-dp)[changing]/dv[changing],1e-9,.1)
    accel=dv/duration
    def stations(k,h):
        h=np.asarray(h)[:,None]
        active=np.minimum(h,duration[k])
        return p[k]+v[k]*h+accel[k]*active*(h-.5*active)
    if len(p)>1:
        k=np.repeat(np.arange(len(p)-1),5)
        h=np.tile(np.arange(5)*.02,len(p)-1)
        all_s=[stations(k,h),p[-1:]]
        for i,path in enumerate(sc["paths"]):
            ends=np.flatnonzero((p[:-1,i]<path[-1,0]) & (p[1:,i]>path[-1,0]))
            if len(ends):
                lo,hi=0.,.1
                for _ in range(32):
                    mid=(lo+hi)/2
                    if stations(ends,[mid])[0,i]<path[-1,0]:lo=mid
                    else:hi=mid
                all_s.append(stations(ends,[lo]))
        s=np.concatenate(all_s)
    else:
        s=p
    return clearance_from_stations(s,sc)


def clearance_from_stations(s,sc):
    points=[]; axes=[]; live=[]
    for i,path in enumerate(sc["paths"]):
        points.append(np.column_stack([np.interp(s[:,i],path[:,0],path[:,j]) for j in (1,2)]))
        yaw=np.interp(s[:,i],path[:,0],path[:,3])
        axes.append(np.stack((np.column_stack((np.cos(yaw),np.sin(yaw))),
                              np.column_stack((-np.sin(yaw),np.cos(yaw)))),axis=1))
        live.append(s[:,i]<=path[-1,0]+1e-8)
    minimum=np.inf
    for a,b in ((0,1),(0,2),(1,2)):
        valid=live[a]&live[b]
        if not np.any(valid):continue
        delta=points[b]-points[a]
        gaps=[]
        for axis in (axes[a][:,0],axes[a][:,1],axes[b][:,0],axes[b][:,1]):
            radius=sum(np.abs((axis*axes[i][:,j]).sum(axis=1))*sc["sizes"][i,j]/2
                       for i in (a,b) for j in (0,1))
            gaps.append(abs((delta*axis).sum(axis=1))-radius)
        if np.any((np.max(gaps,axis=0)<=1e-9)&valid): return 0.
        for i,j in ((a,b),(b,a)):
            for sx,sy in ((1,1),(1,-1),(-1,1),(-1,-1)):
                corner=(points[i]-points[j]+sx*sc["sizes"][i,0]/2*axes[i][:,0]
                        +sy*sc["sizes"][i,1]/2*axes[i][:,1])
                local=abs(np.einsum("nij,nj->ni",axes[j],corner))
                nearest=np.maximum(0,local-sc["sizes"][j]/2)
                minimum=min(minimum,np.sqrt(np.min(np.sum(nearest[valid]**2,axis=1))))
    return minimum


def human_replays():
    """Replay source time on the same paths, including surviving tracks after the common window."""
    rows = []
    for cache in sorted(OUT.glob("vehicle_tracks_*.pkl")):
        scenes = pickle.loads(cache.read_bytes())
        fields = ["timestamp_ms", "x", "y", "vx", "vy"]
        raw = pd.read_csv(SOURCE / scenes[0]["recording"], usecols=["track_id", *fields])
        tracks = {i: g.sort_values("timestamp_ms")[fields].to_numpy()
                  for i, g in raw.groupby("track_id")}
        for sc in scenes:
            last = max(sc["observed"])
            # End at the first dynamics tick at or after the scoring horizon.
            end_tick = max(50, int(np.ceil(10 * (last + 2) - 1e-10)))
            grid_ms = 20 * np.arange(5 * end_tick + 1)
            stations, hits = [], []
            for i, track_id in enumerate(sc["ids"]):
                track = tracks[track_id]
                after = track[np.searchsorted(track[:, 0], sc["start"]):]
                gaps = np.flatnonzero(np.diff(after[:, 0]) != 100)
                if gaps.size:
                    after = after[:gaps[0] + 1]
                times = after[:, 0] - sc["start"]
                assert times[0] == 0 and times[-1] >= 5000
                xy = after[:, 1:3]
                arc = np.r_[0., np.cumsum(np.linalg.norm(np.diff(xy, axis=0), axis=1))]
                assert abs(arc[-1] - sc["paths"][i][-1, 0]) < 1e-7
                assert np.allclose(xy[:51], sc["ref_xy"][:51, i], rtol=0, atol=1e-9)
                assert np.allclose(np.linalg.norm(after[:51, 3:5], axis=1), sc["ref_v"][:51, i])
                # A track that has left the recorded path no longer participates.
                stations.append(np.interp(grid_ms, times, arc, right=np.inf))
                hits.append(np.interp(sc["gate"][i], arc, times) / 1000)
            assert np.allclose(hits, sc["observed"], rtol=0, atol=1e-7)
            station_grid = np.column_stack(stations)
            minimum = clearance_from_stations(station_grid, sc)
            contact = minimum <= 1e-8
            first_contact = np.nan
            if contact:
                lo, hi = 0, len(grid_ms) - 1
                while lo < hi:
                    mid = (lo + hi) // 2
                    if clearance_from_stations(station_grid[:mid + 1], sc) <= 1e-8:
                        hi = mid
                    else:
                        lo = mid + 1
                first_contact = grid_ms[lo] / 1000
            free = [fastest(distance, v) for distance, v in zip(sc["gate"], sc["ref_v"][0])]
            row = dict(event_id=sc["event"], recording=sc["recording"], direction=sc["direction"],
                       arm="human", fifo_eligible=int(sc["fifo_ok"]), ids=" ".join(map(str, sc["ids"])),
                       status="complete", complete=1, safe_complete=int(not contact), contact=int(contact),
                       min_clearance_m=minimum, first_contact_s=first_contact, elapsed_s=end_tick / 10,
                       last_gate_s=last, observed_last_s=last, total_delay_s=sum(sc["observed"] - free),
                       observed_order=1, front_gap_error_s=0., rear_gap_error_s=0., coverage_5s=1,
                       position_rmse_5s_m=0., speed_rmse_5s_mps=0.)
            row.update({f"cross_{i}_s": t for i, t in enumerate(hits)})
            rows.append(row)
    return pd.DataFrame(rows)


def verify(data):
    folds=json.loads((OUT/"idm_folds.json").read_text())
    assert len(folds)==11 and all(set(val["train"])==set(folds)-{k} for k,val in folds.items())
    assert len(data)==len(ARMS)*903 and not data.duplicated(["event_id","arm"]).any()
    lookup=data.set_index(["event_id","arm"])
    checked=changed=0;changed_events=[];max_error=0
    for path in sorted(OUT.glob("vehicle_tracks_*.pkl")):
        scenes=pickle.loads(path.read_bytes())
        with np.load(OUT/(path.stem+"_traces.npz")) as z:
            for sc in scenes:
                event=sc["event"]
                for name in ARMS:
                    r=lookup.loc[(event,name)]
                    key=event+"__"+name
                    if r.status=="unknown_fifo_entry_order":
                        assert name=="fifo" and not sc["fifo_ok"] and key not in z.files
                        continue
                    flat=z[key]
                    gap=clearance_from_trace(flat,sc)
                    err=abs(gap-r.min_clearance_m)
                    assert err<2e-5,(event,name,gap,r.min_clearance_m)
                    assert int(gap<=1e-8)==r.contact
                    max_error=max(max_error,err)
                    hits=[]
                    for i in range(3):
                        s=flat[:,2*i]
                        j=np.searchsorted(s,sc["gate"][i])
                        hit=np.nan if j==len(s) else .1*(j-1+(sc["gate"][i]-s[j-1])/(s[j]-s[j-1]))
                        hits.append(hit)
                        assert np.isclose(hit,r[f"cross_{i}_s"],equal_nan=True,atol=1e-7)
                    if name=="fifo" and r.complete:
                        assert r.fifo_order==1,(event,hits)
                    checked+=1
                x=z[event+"__ttc"];y=z[event+"__fixed_discount"]
                if x.shape!=y.shape or np.max(abs(x-y))>1e-8:
                    changed+=1
                    changed_events.append(event)
    return {"audited_rollouts":checked,"max_clearance_difference_m":max_error,
            "ttc_vs_fixed_changed":changed,"changed_events":changed_events}


METRICS=["last_gate_s","total_delay_s","observed_order","front_gap_error_s","rear_gap_error_s",
         "min_clearance_m"]
SAFETY_METRICS={"near_miss_rate":"near_miss","collision_rate":"contact"}
NEAR_MISS_THRESHOLD_M = 0.5


def classify_near_misses(data):
    scored=data.contact.notna()
    observed=data.loc[scored]
    assert observed.min_clearance_m.notna().all()
    assert (observed.contact.eq(1)==observed.min_clearance_m.le(1e-8)).all()
    return (data.contact.eq(0) & data.min_clearance_m.le(NEAR_MISS_THRESHOLD_M)).astype(float).where(scored)


def summarize(data):
    eligible=data[data.fifo_eligible==1]
    controllers=eligible[eligible.arm.isin(ARMS)]
    good=controllers.groupby("event_id").safe_complete.sum()
    common=eligible[eligible.event_id.isin(good[good==5].index)]
    full5=common[common.arm.isin(ARMS)].groupby("event_id").coverage_5s.sum()
    common5=common[common.event_id.isin(full5[full5==5].index)]
    summaries=[]
    for label,frame in [("all_available",data),("fifo_eligible",eligible),("five_safe",common),
                        ("east_five_safe",common[common.direction=="eastbound"]),
                        ("west_five_safe",common[common.direction=="westbound"])]:
        for arm,g in frame.groupby("arm"):
            valid=g[g.complete.notna()]
            safe=valid[valid.safe_complete==1]
            summary=dict(cohort=label,arm=arm,evaluated=len(valid),complete=int(valid.complete.sum()),
                         safe_complete=len(safe),near_miss_threshold_m=NEAR_MISS_THRESHOLD_M,
                         near_miss=int(valid.near_miss.sum()),
                         near_miss_rate=valid.near_miss.mean(),contacts=int(valid.contact.sum()),
                         collision_rate=valid.contact.mean(),fallback_ticks=int(valid.fallback.sum()))
            for metric in METRICS:
                sub=valid if arm=="human" else safe
                summary[metric]=sub[metric].mean()
                summary[metric+"_n"]=sub[metric].count()
            summaries.append(summary)
    summary=pd.DataFrame(summaries)
    summary.to_csv(OUT/"summary.csv",index=False)
    rng=np.random.default_rng(20261202)
    reps=[]
    for arm in ("fifo","order_search","fixed_discount","idm"):
        for metric in [*METRICS,*SAFETY_METRICS]:
            frame=eligible if metric in SAFETY_METRICS else common
            pv=frame.pivot(index=["recording","event_id"],columns="arm",values=SAFETY_METRICS.get(metric,metric))
            delta=(pv.ttc-pv[arm]).dropna()
            clusters=delta.groupby(level=0).agg(["sum","count"]).to_numpy()
            draws=rng.integers(len(clusters),size=(10000,len(clusters)))
            bootstrap=clusters[:,0][draws].sum(axis=1)/clusters[:,1][draws].sum(axis=1)
            reps.append(dict(comparison="ttc_minus_"+arm,metric=metric,n=len(delta),
                             mean=delta.mean(),lower=np.quantile(bootstrap,.025),upper=np.quantile(bootstrap,.975)))
    pd.DataFrame(reps).to_csv(OUT/"paired.csv",index=False)
    return summary,common,common5


def example():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    stem="vehicle_tracks_000"
    es=pickle.loads((OUT/(stem+".pkl")).read_bytes())
    sc=next(e for e in es if e["event"]=="ZS_000_westbound_19")
    fig,axes=plt.subplots(3,1,figsize=(8.4,7.3),sharex=True,layout="constrained")
    with np.load(OUT/(stem+"_traces.npz")) as z:
        for i,ax in enumerate(axes):
            ax.plot(np.arange(len(sc["ref_v"]))*0.1,sc["ref_v"][:,i],color="#171717",label="Observed",lw=2)
            for arm,color in (("order_search","#7a63a7"),("ttc","#ce631f"),("idm","#277a86")):
                trace=z[sc["event"]+"__"+arm]
                active=trace[:,2*i]<=sc["paths"][i][-1,0]
                ax.plot(np.arange(len(trace))[active]*.1,trace[active,2*i+1],color=color,label=arm.replace("_"," "),lw=1.7)
            ax.axvline(sc["observed"][i],color="#777777",lw=.9,ls=":")
            ax.set_title(f'Vehicle {sc["ids"][i]}',loc="left",fontsize=11)
            ax.set_ylabel("Speed (m/s)");ax.grid(axis="y",alpha=.25)
        axes[0].legend(loc="upper right",ncol=4,fontsize=8);axes[-1].set_xlabel("Time from common start (s)")
        fig.suptitle("ZS westbound merge  |  vehicles 6, 19 and 28")
        fig.savefig(OUT/"example_speeds.png",dpi=170);plt.close(fig)


def main():
    data=pd.concat([pd.read_csv(p) for p in sorted(OUT.glob("vehicle_tracks_*_episodes.csv"))],ignore_index=True)
    audit=verify(data)
    human=human_replays()
    assert len(human)==903 and set(human.event_id)==set(data.event_id)
    audit["human_replays"]=len(human)
    audit["human_contacts"]=int(human.contact.sum())
    audit["near_miss_threshold_m"] = NEAR_MISS_THRESHOLD_M
    data=pd.concat([data,human],ignore_index=True)
    data["near_miss"]=classify_near_misses(data)
    summ,common,common5=summarize(data)
    audit["common_safe_events"]=common.event_id.nunique()
    audit["common_full_5s_events"]=common5.event_id.nunique()
    audit["sha256"]={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in
                     [Path(__file__),Path(__file__).with_name("run_zs_three_car.py"),
                      Path(__file__).with_name("zs_three_car_kernel.cpp"),
                      Path(__file__).with_name("common_window_ttc_kernel.cpp"),SAMPLES/"events.csv",OUT/"idm_folds.json"]}
    data.to_csv(OUT/"episodes.csv",index=False)
    (OUT/"audit.json").write_text(json.dumps(audit,indent=2),encoding="utf8")
    example()
    print({k:v for k,v in audit.items() if k not in ("changed_events","sha256")},flush=True)
    print(summ[summ.cohort=="fifo_eligible"][["arm","evaluated",*SAFETY_METRICS]].round(4).to_string(index=False))


if __name__=="__main__":
    main()
