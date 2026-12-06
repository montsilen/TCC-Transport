"""Compare fixed-path safety over the same vehicle-specific road segments."""
import pickle

import numpy as np
import pandas as pd

from diagnose_zs_near_misses import observed_motion, pair_geometry, simulated_motion
from run_zs_three_car import ARMS, OUT, SOURCE
from summarize_zs_three_car import NEAR_MISS_THRESHOLD_M


# The mapped merge gate is the primary endpoint. The controller also uses a
# downstream objective 8 m beyond the gate, which we check for sensitivity.
DOWNSTREAM_OFFSETS_M = (0., 8.)
TOL_M = 1e-8


def score_segments(scene, arm, stations, limits):
    pairs, gaps, _, _ = pair_geometry(scene, stations)
    path_ends = np.array([path[-1, 0] for path in scene["paths"]])
    # The observed replay marks an exited track with infinity. Only count
    # real distance covered before its exit or the end of the recorded run.
    farthest = np.max(np.where(np.isfinite(stations), stations, -np.inf), axis=0)
    farthest = np.minimum(farthest, path_ends)
    rows = []
    for offset, limit in zip(DOWNSTREAM_OFFSETS_M, limits):
        inside = stations <= limit + TOL_M
        pair_inside = np.column_stack([inside[:, i] & inside[:, j] for i, j in pairs])
        gap = float(np.min(np.where(pair_inside, gaps, np.inf)))
        assert np.isfinite(gap) and np.all(stations[0] <= limit)
        reached = int(np.count_nonzero(farthest >= limit - TOL_M))
        collision = gap <= TOL_M
        rows.append(dict(event_id=scene["event"], direction=scene["direction"], arm=arm,
                         downstream_m=offset, target_vehicle_metres=limit.sum(),
                         vehicles_reaching_endpoint=reached, min_observed_gap_m=gap,
                         near_miss_threshold_m=NEAR_MISS_THRESHOLD_M,
                         near_miss=int(not collision and gap <= NEAR_MISS_THRESHOLD_M) if reached == 3 else None,
                         collision=int(collision) if reached == 3 else None))
    return rows


def summarize(scores):
    rows = []
    for offset, window in scores.groupby("downstream_m"):
        coverage = window.pivot(index="event_id", columns="arm", values="vehicles_reaching_endpoint")
        for label, arms in (("all_methods", ("human", *ARMS)), ("human_ttc", ("human", "ttc"))):
            shared = coverage.index[coverage[list(arms)].eq(3).all(axis=1)]
            selected = window[window.event_id.isin(shared) & window.arm.isin(arms)]
            for arm, group in selected.groupby("arm"):
                assert len(group) == len(shared) and group[["near_miss", "collision"]].notna().all().all()
                rows.append(dict(cohort=label, downstream_m=offset, arm=arm,
                                 eligible=len(coverage), evaluated=len(group),
                                 target_vehicle_km=group.target_vehicle_metres.sum() / 1000,
                                 near_miss=int(group.near_miss.sum()), near_miss_rate=group.near_miss.mean(),
                                 collisions=int(group.collision.sum()), collision_rate=group.collision.mean(),
                                 near_miss_threshold_m=NEAR_MISS_THRESHOLD_M))
    return pd.DataFrame(rows)


def main():
    episodes = pd.read_csv(OUT / "episodes.csv")
    eligible = episodes[episodes.fifo_eligible.eq(1)]
    rows = []
    for cache in sorted(OUT.glob("vehicle_tracks_*.pkl")):
        scenes = pickle.loads(cache.read_bytes())
        fields = ["timestamp_ms", "x", "y", "vx", "vy"]
        raw = pd.read_csv(SOURCE / scenes[0]["recording"], usecols=["track_id", *fields])
        tracks = {i: g.sort_values("timestamp_ms")[fields].to_numpy() for i, g in raw.groupby("track_id")}
        with np.load(OUT / (cache.stem + "_traces.npz")) as traces:
            for scene in scenes:
                if not scene["fifo_ok"]:
                    continue
                event = scene["event"]
                limits = [scene["gate"] + offset for offset in DOWNSTREAM_OFFSETS_M]
                _, stations, _ = observed_motion(scene, tracks, boundaries=limits)
                rows.extend(score_segments(scene, "human", stations, limits))
                for arm in ARMS:
                    _, stations, _ = simulated_motion(traces[event + "__" + arm], scene, limits)
                    rows.extend(score_segments(scene, arm, stations, limits))

    scores = pd.DataFrame(rows)
    assert len(scores) == len(eligible) * len(DOWNSTREAM_OFFSETS_M)
    assert not scores.duplicated(["event_id", "arm", "downstream_m"]).any()
    assert scores.groupby(["event_id", "downstream_m"]).target_vehicle_metres.nunique().eq(1).all()
    # All methods report crossing times from the common start. These are an
    # independent check of which vehicles reached the primary endpoint.
    at_gate = scores[scores.downstream_m.eq(0)].set_index(["event_id", "arm"])
    hits = eligible.set_index(["event_id", "arm"])[[f"cross_{i}_s" for i in range(3)]].notna().sum(axis=1)
    assert at_gate.vehicles_reaching_endpoint.eq(hits.reindex(at_gate.index)).all()
    summary = summarize(scores)
    scores.to_csv(OUT / "spatial_safety_episodes.csv", index=False)
    summary.to_csv(OUT / "spatial_safety_summary.csv", index=False)
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
