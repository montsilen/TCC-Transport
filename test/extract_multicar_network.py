"""Build reproducible, disjoint-in-time multi-car clips from native road trajectories."""
from collections import Counter, defaultdict
import hashlib
from pathlib import Path
import pickle

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT.parent / "TCC-Driving/Result/real_traffic_sources"
OUT = ROOT / "Result/multicar_network"
SIZES = range(3, 17)
FIELDS = ["x", "y", "yaw", "speed", "time", "length", "width"]


def sources():
    for path in sorted((RAW / "DR/recorded_trackfiles").glob("*/vehicle_tracks_*.csv")):
        site = path.parent.name
        kind = "roundabout" if "Roundabout" in site else "merge" if "Merging" in site else "intersection"
        yield "INTERACTION", site, kind, path
    for path in sorted((RAW / "SinD").glob("*/vehicle_tracks_*.csv")):
        yield "SinD", path.parent.name, "signalized_intersection", path
    yield "SinD", "SinD_Xian", "signalized_intersection", OUT / "sources/SinD_Xian_412_m1.csv"
    yield "NGSIM", "US101", "freeway", OUT / "sources/NGSIM_US101_120s.csv"


def highway(path):
    d = pd.read_csv(path)
    d = d[d.v_class.eq(2)].sort_values(["vehicle_id", "global_time"]).copy()
    d["track_id"] = d.vehicle_id
    d["frame_id"] = (d.global_time - d.global_time.min()) // 100
    d["time"] = (d.global_time - d.global_time.min()) / 1000.
    d["length"], d["width"] = d.v_length * .3048, d.v_width * .3048
    # NGSIM reports the front centre in road-aligned feet and speed magnitude.
    # Use a centred displacement to estimate the body axis; carry it across stops.
    for _, g in d.groupby("track_id"):
        xy = g[["local_x", "local_y"]].to_numpy() * .3048
        ix = np.arange(len(xy))
        dx = xy[np.minimum(ix+3, len(ix)-1)] - xy[np.maximum(ix-3, 0)]
        moving = np.flatnonzero(np.linalg.norm(dx, axis=1) > .12)
        angle = np.interp(ix, moving, np.unwrap(np.arctan2(dx[moving,1], dx[moving,0]))) if len(moving) else np.full(len(ix), np.pi/2)
        centre = xy - g.length.to_numpy()[:, None] / 2 * np.column_stack((np.cos(angle), np.sin(angle)))
        d.loc[g.index, ["x", "y", "yaw"]] = np.column_stack((centre, angle))
    d["speed"] = d.v_vel * .3048
    return d


def observations(dataset, path):
    if dataset == "NGSIM":
        return highway(path)
    angle = "psi_rad" if dataset == "INTERACTION" else "yaw_rad"
    d = pd.read_csv(path, usecols=["agent_type","track_id","frame_id","timestamp_ms","x","y","vx","vy",angle,"length","width"])
    d = d[d.agent_type.str.lower().eq("car")].copy()
    d["time"] = d.timestamp_ms / 1000.
    d["yaw"] = d[angle]
    d["speed"] = np.hypot(d.vx, d.vy)
    return d


def hash_id(value):
    return hashlib.sha256(value.encode()).hexdigest()


def groups(distance, salt):
    """Grow connected groups without reusing vehicles in the same clip."""
    remaining = np.arange(len(distance))
    serial = 0
    while len(remaining) >= 3:
        part = remaining[:1]
        while True:
            reachable = remaining[(distance[np.ix_(part,remaining)] <= 15).any(axis=0)]
            if len(reachable) == len(part):
                break
            part = reachable
        if len(part)<3:
            remaining = np.setdiff1d(remaining,part)
            continue
        target = min(len(part), 3 + (salt+serial) % len(SIZES))
        members = [part[(salt+serial) % len(part)]]
        while len(members) < target:
            outside = np.setdiff1d(part, members)
            links = distance[np.ix_(members, outside)].min(axis=0)
            j = links.argmin()
            assert links[j] <= 15
            members.append(outside[j])
        yield sorted(members)
        serial += 1
        remaining = np.setdiff1d(remaining, members)


def pattern(states):
    """Heading relationships among close pairs, without using a safety outcome."""
    labels=set()
    for i in range(len(states)):
        for j in range(i):
            distance=np.linalg.norm(states[i,:,:2]-states[j,:,:2],axis=1)
            k=distance.argmin()
            if distance[k]<=15.:
                diff=abs(np.arctan2(np.sin(states[i,k,2]-states[j,k,2]),np.cos(states[i,k,2]-states[j,k,2])))
                labels.add("aligned" if diff<np.pi/6 else "opposing" if diff>5*np.pi/6 else "cross_angle")
    assert labels
    return next(iter(labels)) if len(labels)==1 else "mixed"


def extract(dataset, site, kind, path, scenes):
    d = observations(dataset, path)
    if d.duplicated(["track_id","frame_id"]).any():
        raise ValueError(f"Duplicate observations: {path}")
    chunks = defaultdict(list)
    for track, g in d.sort_values(["track_id","frame_id"]).groupby("track_id"):
        frames = g.frame_id.to_numpy(dtype=int)
        vals = g[FIELDS].to_numpy(dtype=float)
        for start in range(int(np.ceil(frames[0]/100))*100, frames[-1]-59, 100):
            i = np.searchsorted(frames,start)
            v = vals[i:i+61]
            if len(v)!=61 or frames[i]!=start or frames[i+60]!=start+60:
                continue
            step = np.linalg.norm(np.diff(v[:,:2],axis=0),axis=1)
            if (not np.isfinite(v).all() or step.sum()<3 or step.max()>4 or
                v[:,5:].min()<=0 or v[:,3].min()<0 or v[:,3].max()>45 or
                not np.all((np.diff(v[:,4])>.085)&(np.diff(v[:,4])<.115))):
                continue
            chunks[start].append((int(track),v))
    count = 0
    for start, tracks in chunks.items():
        if len(tracks)<3:
            continue
        states = np.stack([s for _,s in tracks])
        if np.ptp(states[:,:,4], axis=0).max()>1e-5:
            raise ValueError(f"Asynchronous observations: {path}, {start}")
        distance = np.minimum.reduce([np.linalg.norm(x[:,None,:]-x[None,:,:],axis=2)
                                      for x in states[:,::10,:2].transpose(1,0,2)])
        prefix = f"{site}_{path.stem}_{start}"
        for members in groups(distance,int(hash_id(prefix)[:8],16)):
            ids = [tracks[i][0] for i in members]
            name = prefix + "_" + "-".join(map(str,ids))
            count += 1
            group_states=states[members].copy()
            record = dict(event=name,dataset=dataset,site=site,kind=kind,
                          recording=path.name,start_frame=start,ids=ids,
                          candidates_in_window=len(tracks),pattern=pattern(group_states),states=group_states)
            scenes.append(record)
    return len(d),count


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    scenes = []
    manifest = []
    for dataset,site,kind,path in sources():
        n,found = extract(dataset,site,kind,path,scenes)
        manifest.append(dict(dataset=dataset,site=site,kind=kind,file=path.name,
                             path=path.relative_to(ROOT.parent).as_posix(),car_rows=n,
                             candidate_groups=found,sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
    scenes.sort(key=lambda scene: scene["event"])
    assert len({s["event"] for s in scenes})==len(scenes)
    with (OUT/"samples.pkl").open("wb") as f:
        pickle.dump(scenes,f)
    pd.DataFrame(manifest).to_csv(OUT/"sources.csv",index=False)
    pd.DataFrame([{**{k:v for k,v in scene.items() if k not in ("states","ids")},
                   "vehicles":len(scene["ids"]),"track_ids":" ".join(map(str,scene["ids"]))}
                  for scene in scenes]).to_csv(OUT/"samples.csv", index=False)
    print("Candidate groups",sum(r["candidate_groups"] for r in manifest),"sampled",len(scenes),
          dict(Counter(s["dataset"] for s in scenes)),dict(Counter(len(s["ids"]) for s in scenes)))


if __name__=="__main__":
    main()
