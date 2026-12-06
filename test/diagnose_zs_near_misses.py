"""Audit the ZS near-miss threshold using the original scoring geometry."""
from itertools import combinations
import pickle

import numpy as np
import pandas as pd
import shapely

from run_zs_three_car import OUT, SAMPLES, SOURCE
from summarize_zs_three_car import NEAR_MISS_THRESHOLD_M


def observed_motion(scene, tracks, end=None, boundaries=()):
    series, extra = [], []
    for i, track_id in enumerate(scene["ids"]):
        rows = tracks[track_id]
        rows = rows[np.searchsorted(rows[:, 0], scene["start"]):]
        cuts = np.flatnonzero(np.diff(rows[:, 0]) != 100)
        if cuts.size:
            rows = rows[:cuts[0] + 1]
        sec = (rows[:, 0] - scene["start"]) / 1000
        arc = np.r_[0, np.linalg.norm(np.diff(rows[:, 1:3], axis=0), axis=1).cumsum()]
        series.append((sec, arc, np.linalg.norm(rows[:, 3:5], axis=1)))
        for limit in boundaries:
            target = limit[i]
            j = np.searchsorted(arc, target)
            if 0 < j < len(arc):
                hit = np.interp(target, arc[j-1:j+1], sec[j-1:j+1])
                if end is None or hit <= end:
                    extra.append(hit)
    if end is None:
        end = max(sec[-1] for sec, _, _ in series)
    t = np.arange(round(end * 50) + 1) / 50
    if extra:
        t = np.unique(np.r_[t, extra])
    stations = [np.interp(t, sec, arc, right=np.inf) for sec, arc, speed in series]
    speeds = [np.interp(t, sec, speed) for sec, arc, speed in series]
    return t, np.column_stack(stations), np.column_stack(speeds)


def simulated_motion(flat, scene, boundaries=()):
    pos, speed = flat[:, ::2], flat[:, 1::2]
    dv = np.diff(speed, axis=0)
    dp = np.diff(pos, axis=0)
    changing = abs(dv) > 1e-10
    dur = np.full(dv.shape, .1)
    dur[changing] = np.clip(2 * (.1 * speed[1:] - dp)[changing] / dv[changing], 1e-9, .1)
    accel = dv / dur

    def sample(k, h):
        active = np.minimum(dur[k], h)
        return (pos[k] + speed[k] * h + accel[k] * active * (h - .5 * active),
                speed[k] + accel[k] * active)

    extra = []
    path_ends = [path[-1, 0] for path in scene["paths"]]
    for limit in (path_ends, *boundaries):
        for i, target in enumerate(limit):
            for k in np.flatnonzero((pos[:-1, i] < target) & (pos[1:, i] > target)):
                lo, hi = 0., .1
                for _ in range(32):
                    mid = (lo + hi) / 2
                    if sample(k, mid)[0][i] < target:
                        lo = mid
                    else:
                        hi = mid
                extra.append(k * .1 + lo)
    t = np.unique(np.r_[np.arange(5 * (len(pos) - 1) + 1) / 50, extra])
    k = np.minimum((t * 10 + 1e-12).astype(int), len(pos) - 2)
    stations, speeds = sample(k, (t - .1 * k)[:, None])
    return t, stations, speeds


def pair_geometry(scene, stations):
    polygons, headings, centers, visible = [], [], [], []
    for i, path in enumerate(scene["paths"]):
        s = stations[:, i]
        xy = np.column_stack([np.interp(s, path[:, 0], path[:, j]) for j in (1, 2)])
        yaw = np.interp(s, path[:, 0], path[:, 3])
        forward = np.column_stack((np.cos(yaw), np.sin(yaw)))
        side = forward[:, ::-1] * [-1, 1]
        lf = forward * scene["sizes"][i, 0] / 2
        hw = side * scene["sizes"][i, 1] / 2
        polygons.append(shapely.polygons(xy[:, None, :] + np.stack(
            [lf + hw, lf - hw, -lf - hw, -lf + hw], axis=1)))
        headings.append(forward)
        centers.append(xy)
        visible.append(s <= path[-1, 0] + 1e-8)
    pairs = list(combinations(range(3), 2))
    gaps = np.full((len(stations), 3), np.inf)
    for col, (i, j) in enumerate(pairs):
        ok = visible[i] & visible[j]
        gaps[ok, col] = shapely.distance(polygons[i][ok], polygons[j][ok])
    return pairs, gaps, centers, headings


def audit(scene, e, partner, roles, motion):
    t, stations, speeds = motion
    pairs, gaps, centers, headings = pair_geometry(scene, stations)
    k, col = np.unravel_index(np.argmin(gaps), gaps.shape)
    i, j = pairs[col]
    assert abs(gaps[k, col] - e.min_clearance_m) < 2e-5
    ui, uj = headings[i][k], headings[j][k]
    angle = np.degrees(np.arccos(np.clip(ui @ uj, -1., 1.)))
    axis = (ui + uj) / max(1e-9, np.linalg.norm(ui + uj))
    along = abs((centers[i][k] - centers[j][k]) @ axis)
    reach = sum(abs(axis @ f) * scene["sizes"][v, 0] / 2 +
                abs(axis @ (f[::-1] * [-1, 1])) * scene["sizes"][v, 1] / 2
                for f, v in ((ui, i), (uj, j)))
    ramp_index = roles.index("M")
    ramp_time = e[f"cross_{ramp_index}_s"]
    at_merge = abs(t - ramp_time) <= 2
    row = dict(event_id=scene["event"], arm=e.name[1], direction=scene["direction"],
               elapsed_s=e.elapsed_s, near_miss_threshold_m=NEAR_MISS_THRESHOLD_M,
               first_5s_gap_m=gaps[t <= 5].min(),
               matched_gap_m=gaps[t <= min(e.elapsed_s, partner.elapsed_s) + 1e-9].min(),
               merge_4s_gap_m=gaps[at_merge].min() if 2 <= ramp_time <= t[-1] - 2 else np.nan,
               full_gap_m=gaps[k, col], closest_pair="".join(sorted((roles[i], roles[j]))),
               closest_t_s=t[k], closest_before_ramp_s=ramp_time-t[k],
               closest_speed_max_mps=max(speeds[k,i],speeds[k,j]),
               closest_pair_avg_speed_mps=(speeds[k,i]+speeds[k,j])/2,
               closest_heading_difference_deg=angle, closest_longitudinal_overlap_m=reach-along)
    idx = np.flatnonzero(gaps.min(axis=1) <= NEAR_MISS_THRESHOLD_M)
    if idx.size:
        onset = idx[0]
        first_pair = np.argmin(gaps[onset])
        row["first_within_threshold_s"] = t[onset]
        if t[onset] >= .5:
            before = np.interp(t[onset] - .5, t[:onset+1], gaps[:onset+1,first_pair])
            row["entry_closure_mps"] = (before - gaps[onset,first_pair]) / .5
    return row


def main():
    df = pd.read_csv(OUT / "episodes.csv")
    scores = df[df.fifo_eligible == 1].set_index(["event_id","arm"])
    events = pd.read_csv(SAMPLES / "events.csv").set_index("event_id")
    rows = []
    for cache in sorted(OUT.glob("vehicle_tracks_*.pkl")):
        scenes = pickle.loads(cache.read_bytes())
        fields = ["timestamp_ms","x","y","vx","vy"]
        raw = pd.read_csv(SOURCE / scenes[0]["recording"], usecols=["track_id",*fields])
        tracks = {i:g.sort_values("timestamp_ms")[fields].to_numpy() for i,g in raw.groupby("track_id")}
        with np.load(OUT / (cache.stem + "_traces.npz")) as z:
            for sc in scenes:
                if not sc["fifo_ok"]:
                    continue
                event = sc["event"]
                m = events.loc[event]
                ids = [m.leader_id,m.ramp_id,m.follower_id]
                roles = ["LMF"[ids.index(i)] for i in sc["ids"]]
                h, s = scores.loc[(event,"human")], scores.loc[(event,"ttc")]
                rows.append(audit(sc,h,s,roles,observed_motion(sc,tracks,h.elapsed_s)))
                rows.append(audit(sc,s,h,roles,simulated_motion(z[event+"__ttc"],sc)))
    table = pd.DataFrame(rows)
    assert len(table)==1760
    table.to_csv(OUT / "near_miss_diagnostics.csv", index=False)
    print(table.groupby("arm").full_gap_m.describe().to_string())


if __name__=="__main__":
    main()
