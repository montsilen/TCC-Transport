"""Replay a reproducible paired sample against the archived endpoint screen."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import csv
import json
from itertools import zip_longest
import math
import random

import run_full_path_ttc as replay


METRICS = ("any_contact", "initial_contact", "new_contact", "safe_complete", "stalled",
           "near_miss", "joint_finish_s")


def compare_shard(shard, per_shard, failures_per_shard, seed):
    with (replay.SOURCE / f"index_{shard:02}.csv").open(encoding="utf-8") as stream:
        sources = {r["scene_id"]: r for r in csv.DictReader(stream)}
    rng = random.Random(seed + shard)
    group = dict.fromkeys(rng.sample(sorted(sources), per_shard), "random")
    archive = defaultdict(dict)
    for block in sorted(replay.ARCHIVED_SCREEN.glob(f"episodes_{shard:02}_*.csv")):
        with block.open(encoding="utf-8-sig", newline="") as stream:
            for row in csv.DictReader(stream):
                archive[row["scene_id"]][row["arm"]] = row
    if sources.keys() != archive.keys():
        raise ValueError(f"Incomplete archive for shard {shard}")
    failures = sorted(scene for scene, arms in archive.items() if scene not in group and any(
        arms[arm]["new_contact"] == "1" and arms[arm]["initial_contact"] == "0"
        for arm in replay.ARMS[:2]))
    group.update(dict.fromkeys(rng.sample(failures, min(failures_per_shard, len(failures))), "prior_contact"))
    eligible = {scene for scene in group if replay.ARMS[-1] in archive[scene]}
    arrays = replay.read_arrays(replay.SOURCE, f"windows_{shard:02}.npz")
    results = []
    for scene, cohort in group.items():
        for new in replay.evaluate(sources[scene], arrays, eligible):
            arm = new["arm"]
            old = archive[scene][arm]
            record = {"cohort": cohort, "shard": shard, "scene_id": scene, "arm": arm}
            for key in METRICS:
                before = float(old[key]) if old[key] else None
                after = new[key]
                record[f"old_{key}"], record[f"new_{key}"] = before, after
                if arm in replay.ARMS[4:] or key == "initial_contact":
                    if before != after and not (before is not None and after is not None
                                                and math.isclose(before, after, abs_tol=1e-8)):
                        raise ValueError(f"Reference mismatch for {scene} {arm} {key}")
            results.append(record)
    return results


def compare_full_run():
    """Stream both complete archives in the order checked by the endpoint runner."""
    totals = defaultdict(Counter)
    with (replay.ARCHIVED_SCREEN / "episodes.csv").open(encoding="utf-8-sig", newline="") as old_file, (
        replay.DEST / "episodes.csv"
    ).open(encoding="utf-8-sig", newline="") as new_file:
        for old, new in zip_longest(csv.DictReader(old_file), csv.DictReader(new_file)):
            if old is None or new is None or (old["scene_id"], old["arm"]) != (new["scene_id"], new["arm"]):
                raise ValueError("Full-run scene or method order differs from the archived comparison")
            arm = old["arm"]
            if old["initial_contact"] != new["initial_contact"] or (arm in replay.ARMS[4:] and old != new):
                raise ValueError(f"Reference mismatch for {old['scene_id']} {arm}")
            group = totals[arm]
            group["pairs"] += 1
            for version, row in (("old", old), ("new", new)):
                for key in METRICS[:-1]:
                    group[f"{version}_{key}"] += int(row[key])
            group["contacts_prevented"] += old["any_contact"] == "1" and new["any_contact"] == "0"
            group["contacts_introduced"] += old["any_contact"] == "0" and new["any_contact"] == "1"
            if old["safe_complete"] == new["safe_complete"] == "1":
                group["common_safe_completions"] += 1
                group["joint_time_difference_s"] += float(new["joint_finish_s"]) - float(old["joint_finish_s"])
    for arm in replay.ARMS[:6]:
        if totals[arm]["pairs"] != replay.SCENES:
            raise ValueError(f"Incomplete comparison for {arm}")
    for group in totals.values():
        joined = group["common_safe_completions"]
        group["mean_joint_time_change_s"] = group.pop("joint_time_difference_s", 0.) / joined if joined else None
    (replay.DEST / "paired_full.json").write_text(json.dumps(totals, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({arm: totals[arm] for arm in replay.ARMS[:2]}, indent=2))


def main(args):
    if args.full:
        compare_full_run()
        return
    with ProcessPoolExecutor(max_workers=args.workers) as workers:
        jobs = [workers.submit(compare_shard, shard, args.per_shard, args.failures_per_shard,
                               args.seed) for shard in range(8)]
        rows = [row for job in jobs for row in job.result()]
    output = replay.DEST / "paired_check"
    output.mkdir(parents=True, exist_ok=True)
    with (output / "episodes.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    summary = {}
    for cohort in sorted({row["cohort"] for row in rows}):
        summary[cohort] = {}
        for arm in replay.ARMS[:4]:
            pairs = [row for row in rows if row["cohort"] == cohort and row["arm"] == arm]
            both = [r for r in pairs if r["old_safe_complete"] and r["new_safe_complete"]]
            summary[cohort][arm] = {
                "pairs": len(pairs),
                **{f"{version}_{key}": int(sum(r[f"{version}_{key}"] for r in pairs))
                   for version in ("old", "new") for key in METRICS[:-1]},
                "common_safe_completions": len(both),
                "mean_joint_time_change_s": (sum(r["new_joint_finish_s"] - r["old_joint_finish_s"]
                                                for r in both) / len(both) if both else None),
            }
    result = {"seed": args.seed, "per_shard": args.per_shard,
              "prior_contact_per_shard": args.failures_per_shard, "cohorts": summary}
    (output / "summary.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--full", action="store_true", help="Verify and compare the two full combined runs.")
    parser.add_argument("--seed", type=int, default=20261202)
    parser.add_argument("--per-shard", type=int, default=128)
    parser.add_argument("--failures-per-shard", type=int, default=16)
    parser.add_argument("--workers", type=int, default=2)
    main(parser.parse_args())
