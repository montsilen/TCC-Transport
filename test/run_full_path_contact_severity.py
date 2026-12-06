"""Replay first contacts and measure the pre-contact closing speed."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import csv
import ctypes
import json
import math

import numpy as np

from run_full_path_ttc import ARMS, ARCHIVED_SCREEN, DEST, RESULTS, SOURCE, inputs, read_arrays


OUTPUT = RESULTS / "contact_severity"
THRESHOLD = 5.0


def score_shard(shard, contacts, swept=False):
    folder = DEST / "contact_severity" if swept else OUTPUT
    library = ctypes.CDLL(str(folder / "contact_severity.dll"))
    evaluate = library.evaluate_swept_endpoint_contact if swept else library.evaluate_endpoint_contact
    array = np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS")
    integer = ctypes.c_int
    evaluate.argtypes = [array, integer, array, integer, array, array, array, array,
                         array, array, integer, array, integer, array]
    evaluate.restype = integer

    arrays = read_arrays(SOURCE, f"windows_{shard:02}.npz")
    output = np.empty(2, dtype=np.float64)
    result = []
    with (SOURCE / f"index_{shard:02}.csv").open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            scene = row["scene_id"]
            records = contacts.get(scene)
            if records is None:
                continue
            (a, b), entry, leave, sizes, initial, times, progress, release = inputs(
                row, arrays, any(arm == ARMS[-1] for arm, _ in records)
            )
            for arm, initial_contact in records:
                code = evaluate(a, len(a), b, len(b), entry, leave, sizes, initial, times, progress,
                                len(times), release, ARMS.index(arm), output)
                time, speed = map(float, output)
                if code or not math.isfinite(time) or (time == 0) != initial_contact:
                    raise ValueError(f"Contact does not match archive: {scene}, {arm}")
                if initial_contact:
                    category, speed = "initial_contact", None
                else:
                    if not math.isfinite(speed) or speed < 0:
                        raise ValueError(f"Invalid closing speed: {scene}, {arm}")
                    category = "higher_severity_contact" if speed >= THRESHOLD else "lower_severity_contact"
                result.append((scene, arm, row["dataset"], category, time, speed))
    return shard, result


def main(workers, swept=False):
    source = DEST if swept else ARCHIVED_SCREEN
    output = source / "contact_severity" if swept else OUTPUT
    contacts = defaultdict(list)
    totals = Counter()
    with_contact = Counter()
    with (source / "episodes.csv").open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            scene, arm, dataset = row["scene_id"], row["arm"], row["dataset"]
            totals[arm, dataset] += 1
            if row["any_contact"] == "1":
                with_contact[arm, dataset] += 1
                contacts[scene].append((arm, row["initial_contact"] == "1"))
    jobs = []
    for shard in range(8):
        with (SOURCE / f"index_{shard:02}.csv").open(encoding="utf-8", newline="") as stream:
            selected = {}
            for row in csv.DictReader(stream):
                scene = row["scene_id"]
                if scene in contacts:
                    selected[scene] = contacts.pop(scene)
            jobs.append(selected)
    if contacts:
        raise ValueError("Archived contact scenes missing from the replay index")
    print(f"Replaying {sum(with_contact.values()):,} contact evaluations", flush=True)
    categories = ("lower_severity_contact", "higher_severity_contact", "initial_contact")
    counts = defaultdict(Counter)
    rows = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(score_shard, shard, selected, swept) for shard, selected in enumerate(jobs)]
        for future in futures:
            shard, scored = future.result()
            rows.extend(scored)
            for _, arm, dataset, category, _, _ in scored:
                counts[arm, dataset][category] += 1
            print(f"Shard {shard}: {len(scored):,} contacts verified", flush=True)
    if any(sum(counts[key].values()) != with_contact[key] for key in totals):
        raise ValueError("Severity counts do not sum to archived contact counts")

    def summary(keys):
        scenes = sum(totals[key] for key in keys)
        values = {category: sum(counts[key][category] for key in keys) for category in categories}
        values["any_contact"] = sum(values.values())
        return {"scenes": scenes, **values,
                **{f"{key}_rate": value / scenes for key, value in values.items()}}

    result = {
        "threshold_mps": THRESHOLD,
        "by_method": {arm: summary([key for key in totals if key[0] == arm])
                      for arm in ARMS if any(key[0] == arm for key in totals)},
        "by_dataset": {
            dataset: {arm: summary([(arm, dataset)]) for arm in ARMS if (arm, dataset) in totals}
            for dataset in sorted({key[1] for key in totals})
        },
    }
    with (output / "episodes.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("scene_id", "arm", "dataset", "category", "first_contact_s",
                         "normal_closing_speed_mps"))
        writer.writerows(rows)
    (output / "summary.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, choices=range(1, 9), default=4)
    parser.add_argument("--swept", action="store_true", help="Replay contacts from the swept-controller run.")
    args = parser.parse_args()
    main(args.workers, args.swept)
