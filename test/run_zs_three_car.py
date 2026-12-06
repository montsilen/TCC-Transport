"""Prepare ZS fixed-path merges, cross-fit IDM by recording, and run five controllers."""
import argparse
import csv
import ctypes
from concurrent.futures import ThreadPoolExecutor
import itertools
import json
from pathlib import Path
import pickle
import subprocess
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from traffic_data.fixed_path.extract_zs_merge_events import DEST as SAMPLES, SOURCE
from traffic_data.fixed_path.zs_merge_map import mapped_merges

OUT = ROOT / "Result/zs_three_car_longitudinal"
ARMS = ("fifo", "order_search", "fixed_discount", "ttc", "idm")
FIELDS = ["timestamp_ms", "x", "y", "vx", "vy", "psi_rad", "length", "width"]
PARAMS = list(itertools.product((6., 10., 15.), (.7, 1.3, 2.), (1., 2.5), (1., 2.), (1.5, 3.)))


def leader_features(station, xy, yaw, speed, size, gate, branches):
    """Select by current position; virtual leaders apply within 25 m of the gate."""
    delta = xy[:, None, :, :] - xy[:, :, None, :]
    ahead = delta[..., 0] * np.cos(yaw)[:, :, None] + delta[..., 1] * np.sin(yaw)[:, :, None]
    lateral = abs(-delta[..., 0] * np.sin(yaw)[:, :, None] + delta[..., 1] * np.cos(yaw)[:, :, None])
    rest = gate - station
    virtual = (branches[:, None] != branches[None, :]) & (np.abs(rest[:, :, None]) < 25) & (np.abs(rest[:, None, :]) < 25)
    aligned = lateral <= (size[:, 1, None] + size[None, :, 1]) / 2 + .25
    projected = np.where(aligned, ahead, np.where(virtual, rest[:, :, None] - rest[:, None, :], -1))
    gaps = np.where(projected > .01, np.maximum(.1, projected - (size[:, 0, None] + size[None, :, 0]) / 2), np.inf)
    idx = np.argmin(gaps, axis=2)
    return gaps.min(axis=2), np.take_along_axis(speed, idx, axis=1)


def calibration_loss(scene):
    # Nonoverlapping 0.5 s forward differences within each event; equal event weight.
    s, v, xy, yaw = (scene[k] for k in ("ref_s", "ref_v", "ref_xy", "ref_yaw"))
    ix = np.arange(0, len(v) - 5, 5)
    v0 = v[ix]
    gap, front = leader_features(s[ix], xy[ix], yaw[ix], v0, scene["sizes"], scene["gate"], scene["ramp"])
    actual = (v[ix + 5] - v0) / .5
    fits = []
    for desired, headway, space, accel, brake in PARAMS:
        required = space + np.maximum(0, headway * v0 + v0 * (v0 - front) / (2 * np.sqrt(accel * brake)))
        a = np.clip(accel * (1 - (v0 / desired) ** 4 - (required / gap) ** 2), -4, 2)
        fits.append(np.mean((a - actual) ** 2))
    return fits


def prepare():
    events = pd.read_csv(SAMPLES / "events.csv")
    maps = {m.name: m for m in mapped_merges()}
    fits, manifests = {}, []
    for recording, group in events.groupby("recording"):
        data = pd.read_csv(SOURCE / recording)
        tracks = {k: r.sort_values("timestamp_ms")[FIELDS].to_numpy(float) for k, r in data.groupby("track_id")}
        scenes, losses = [], []
        for e in group.itertuples():
            ids = sorted((e.leader_id, e.ramp_id, e.follower_id))
            scene = dict(event=e.event_id, recording=recording, direction=e.direction, ids=ids,
                         ramp=np.array([i == e.ramp_id for i in ids]), start=e.start_ms)
            paths, gates, entry, sizes, refs, bounds = [], [], [], [], [], []
            human_cross = dict(zip((e.leader_id,e.ramp_id,e.follower_id),
                                   (e.leader_cross_ms,e.ramp_cross_ms,e.follower_cross_ms)))
            for i in ids:
                r = tracks[i]
                ix = np.searchsorted(r[:, 0], e.start_ms)
                breaks = np.flatnonzero(np.diff(r[:, 0]) != 100) + 1
                left = max([0] + list(breaks[breaks <= ix]))
                right = min([len(r)] + list(breaks[breaks > ix]))
                r = r[left:right]
                ix -= left
                s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(r[:, 1:3], axis=0), axis=1))]
                s -= s[ix]
                hits = list(maps[e.direction].crossings(r[ix:, 1:3]))
                assert len(hits) == 1
                j, f = hits[0]
                j += ix
                g = s[j-1] + f * (s[j] - s[j-1])
                assert abs(r[j-1, 0] + 100*f - human_cross[i]) < .01
                gates.append(g)
                # FIFO entry at a common road distance of 45 m before the gate.
                if g > 45:
                    bounds.append((np.inf,np.inf))
                    entry.append(np.inf)
                elif s[0] <= g-45:
                    t = np.interp(g-45,s[:ix+1],r[:ix+1,0])
                    entry.append((t-e.start_ms)/1000)
                    bounds.append((t,t))
                else:
                    entry.append((r[0,0]-e.start_ms)/1000)
                    bounds.append((-np.inf,r[0,0]))
                geom = np.column_stack((s[ix:],r[ix:,1:3],np.unwrap(r[ix:,5])))
                paths.append(np.ascontiguousarray(geom[np.r_[True,np.diff(geom[:,0])>1e-9]]))
                sizes.append(r[ix,6:8])
                last = np.searchsorted(r[:,0], e.end_ms, side="right")
                refs.append(np.column_stack((s[ix:last], np.linalg.norm(r[ix:last,3:5],axis=1),r[ix:last,1:3],r[ix:last,5])))
            ambiguous = any(max(a[0],b[0]) <= min(a[1],b[1]) and a != (np.inf,np.inf)
                            and b != (np.inf,np.inf) and (a[0] == -np.inf or b[0] == -np.inf)
                            for a,b in itertools.combinations(bounds,2))
            ref = np.stack(refs,axis=1)
            scene.update(paths=paths, gate=np.array(gates), entry=np.array(entry), sizes=np.array(sizes),
                         fifo_ok=not ambiguous, ref_s=ref[:,:,0],ref_v=ref[:,:,1],ref_xy=ref[:,:,2:4],
                         ref_yaw=ref[:,:,4], observed=np.array([(human_cross[i]-e.start_ms)/1000 for i in ids]))
            scenes.append(scene)
            losses.append(calibration_loss(scene))
            manifests.append(dict(event_id=e.event_id,recording=recording,direction=e.direction,
                                  fifo_eligible=int(not ambiguous),entry_left_censored=sum(b[0]==-np.inf for b in bounds)))
        with (OUT / (Path(recording).stem + ".pkl")).open("wb") as stream:
            pickle.dump(scenes,stream,protocol=5)
        fits[recording] = np.mean(losses,axis=0)
        print("Prepared",recording,len(scenes),flush=True)
    pd.DataFrame(manifests).to_csv(OUT/"cohort.csv",index=False)
    params = {}
    for holdout in fits:
        train = [k for k in fits if k != holdout]
        index = np.argmin(np.mean([fits[k] for k in train],axis=0))
        params[holdout] = dict(train=train, params=PARAMS[index],heldout_accel_mse=fits[holdout][index])
    (OUT/"idm_folds.json").write_text(json.dumps(params,indent=2),encoding="utf8")


def fastest(distance, speed):
    if speed>15:
        t=(speed-15)/4
        d=t*(speed+15)/2
        return (2*distance/(speed+np.sqrt(speed**2-8*distance)) if distance<=d
                else t+(distance-d)/15)
    t=(15-speed)/2
    d=t*(speed+15)/2
    return (2*distance/(speed+np.sqrt(speed**2+4*distance)) if distance<=d
            else t+(distance-d)/15)


def process_recording(path, kernel, folds):
    with path.open("rb") as f:
        scenes=pickle.load(f)
    rows, traces=[],{}
    for sc in scenes:
        ids=sc["ids"]
        order=np.argsort(sc["observed"])
        initial=np.ascontiguousarray(sc["ref_v"][0])
        params=np.array(folds[sc["recording"]]["params"])
        free=np.array([fastest(s,v) for s,v in zip(sc["gate"],initial)])
        geom=np.concatenate(sc["paths"])
        counts=np.array([len(p) for p in sc["paths"]],dtype=np.int32)
        for arm,name in enumerate(ARMS):
            row=dict(event_id=sc["event"],recording=sc["recording"],direction=sc["direction"],arm=name,
                     fifo_eligible=int(sc["fifo_ok"]), ids=" ".join(map(str,ids)),
                     observed_last_s=max(sc["observed"]))
            if arm==0 and not sc["fifo_ok"]:
                rows.append(dict(row,status="unknown_fifo_entry_order"))
                continue
            buf=np.empty((1201,6)); stats=np.empty(13)
            n=kernel(geom,counts,sc["gate"],initial,sc["sizes"],sc["ramp"].astype(np.int32),
                     sc["entry"],params,arm,buf,stats)
            assert 1<=n<=len(buf)
            trace=buf[:n].reshape(n,3,2)
            traces[sc["event"]+"__"+name]=buf[:n].copy()
            s,v=trace[:,:,0],trace[:,:,1]
            assert np.isfinite(trace).all() and np.all(np.diff(s,axis=0)>=-1e-8)
            assert np.all(np.diff(v,axis=0)<=.2+1e-7) and np.all(np.diff(v,axis=0)>=-.4-1e-7)
            hits=stats[:3]
            for i in range(3):
                if np.isfinite(hits[i]):
                    assert abs(np.interp(sc["gate"][i],s[:,i],np.arange(n)*.1)-hits[i]) < .00001
            succeeded=bool(np.isfinite(hits).all())
            safe=stats[6]>1e-8
            status=("no_safe_next_step" if stats[12] else "complete" if succeeded
                    else "time_limit" if n==1201 else "stalled")
            xy=np.stack([np.column_stack([np.interp(s[:51,i],p[:,0],p[:,j]) for j in (1,2)])
                         for i,p in enumerate(sc["paths"])],axis=1)
            covered=n>=51 and all(s[50,i]<=p[-1,0]+1e-7 for i,p in enumerate(sc["paths"]))
            row.update(status=status,complete=int(succeeded),safe_complete=int(succeeded and safe and not stats[12]),
                       contact=int(not safe),min_clearance_m=stats[6],elapsed_s=(n-1)*.1,
                       decisions=int(stats[8]),fallback=int(stats[9]),urgent_edges=int(stats[10]),
                       contracts=int(stats[11]),coverage_5s=int(covered),first_contact_s=stats[7] if not safe else None)
            if covered:
                row.update(position_rmse_5s_m=np.sqrt(np.mean(np.sum((xy-sc["ref_xy"][:51])**2,axis=2))),
                           speed_rmse_5s_mps=np.sqrt(np.mean((v[:51]-sc["ref_v"][:51])**2)))
            for i,(cross,entry) in enumerate(zip(hits,stats[3:6])):
                row[f"cross_{i}_s"]=cross if np.isfinite(cross) else None
                row[f"entry_{i}_s"]=entry if np.isfinite(entry) else None
            if succeeded:
                gaps=np.diff(hits[order]); human_gaps=np.diff(sc["observed"][order])
                row.update(last_gate_s=max(hits),total_delay_s=sum(hits-free),
                           observed_order=int(np.array_equal(np.argsort(hits,kind="stable"),order)),
                           front_gap_error_s=abs(gaps[0]-human_gaps[0]),rear_gap_error_s=abs(gaps[1]-human_gaps[1]),
                           fifo_order=int(np.array_equal(np.argsort(hits,kind="stable"),np.argsort(stats[3:6],kind="stable"))))
            rows.append(row)
    np.savez_compressed(OUT/(path.stem+"_traces.npz"),**traces)
    pd.DataFrame(rows).to_csv(OUT/(path.stem+"_episodes.csv"),index=False)
    print("Evaluated",path.stem,len(rows),flush=True)


def run(recording):
    dll=OUT/"zs_kernel.dll"
    source=Path(__file__).with_name("zs_three_car_kernel.cpp")
    subprocess.run(["g++","-std=c++17","-O3","-shared","-static-libgcc","-static-libstdc++",
                    str(source),"-o",str(dll)],check=True)
    lib=ctypes.CDLL(str(dll))
    kernel=lib.simulate_zs
    fl=np.ctypeslib.ndpointer(dtype=np.float64,flags="C_CONTIGUOUS")
    it=np.ctypeslib.ndpointer(dtype=np.int32,flags="C_CONTIGUOUS")
    kernel.argtypes=[fl,it,fl,fl,fl,it,fl,fl,ctypes.c_int,fl,fl]
    kernel.restype=ctypes.c_int
    folds=json.loads((OUT/"idm_folds.json").read_text(encoding="utf8"))
    files=sorted(OUT.glob((recording or "vehicle_tracks_*")+".pkl"))
    if not files:
        raise ValueError("Run prepare first")
    with ThreadPoolExecutor(max_workers=min(6,len(files))) as pool:
        list(pool.map(lambda p: process_recording(p,kernel,folds),files))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("prepare","run"))
    parser.add_argument("--recording",type=str)
    args=parser.parse_args()
    OUT.mkdir(parents=True,exist_ok=True)
    if args.stage=="prepare":
        prepare()
    else:
        run(args.recording)
