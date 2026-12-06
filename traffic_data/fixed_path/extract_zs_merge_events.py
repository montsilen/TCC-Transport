"""Extract observed ramp merges bracketed by two mainline vehicles at the ZS gates."""

import argparse
from collections import Counter, defaultdict
import csv
from dataclasses import dataclass
from io import TextIOWrapper
import json
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
from typing import NamedTuple
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
import shapely

from .audit_swept_footprints import DATA, ROOT
from .zs_merge_map import APPROACH_M, SITE, mapped_merges, projection


STEP_MS = 100
SOURCE = DATA.parent / "real_traffic_sources" / "DR" / "recorded_trackfiles" / SITE
MAP = DATA / "maps" / "maps" / f"{SITE}.osm_xy"
DEST = ROOT / "Result" / "zs_multicar_samples"


class Observation(NamedTuple):
    track_id: int
    frame_id: int
    timestamp_ms: int
    agent_type: str
    x: float
    y: float
    vx: float
    vy: float
    psi_rad: float
    length: float
    width: float


def read_recording(path):
    tracks = defaultdict(list)
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.reader(stream)
        header = next(reader)
        if header != list(Observation._fields):
            raise ValueError(f"Unexpected columns in {path}: {header}")
        for track, frame, time, kind, *state in reader:
            row = Observation(int(track), int(frame), int(time), kind, *map(float, state))
            tracks[row.track_id].append(row)
    return tracks


@dataclass(frozen=True)
class Crossing:
    track: int
    time: float
    origin: str
    evidence_ms: int | None
    first_ms: int
    last_ms: int


def approach_origin(merge, xy, times):
    """Use the first three consecutive approach frames in one mapped branch."""
    station = projection(xy - merge.tip, merge.direction)
    approach = (station >= -APPROACH_M) & (station < 0)
    sides = []
    for label, area in (("ramp", merge.ramp), ("main", merge.main)):
        inside = approach & shapely.contains_xy(area, xy[:, 0], xy[:, 1])
        runs = np.flatnonzero(inside[:-2] & inside[1:-1] & inside[2:])
        if len(runs):
            sides.append((int(times[runs[0]]), label))
    if not sides or (len(sides) == 2 and sides[0][0] == sides[1][0]):
        return "unknown", None
    time, side = min(sides)
    return side, time


def find_crossings(tracks, merges):
    by_direction = defaultdict(list)
    for track, rows in tracks.items():
        rows.sort(key=lambda row: row.timestamp_ms)
        times = np.array([row.timestamp_ms for row in rows])
        if np.any(np.diff(times) == 0) or np.any(times % STEP_MS):
            raise ValueError(f"Duplicate or off-grid observation in track {track}")
        coords = np.array([(row.x, row.y) for row in rows])
        for run in np.split(np.arange(len(rows)), np.flatnonzero(np.diff(times) != STEP_MS) + 1):
            xy, ts = coords[run], times[run]
            for merge in merges:
                for i, fraction in merge.crossings(xy):
                    origin, evidence = approach_origin(merge, xy[:i], ts[:i])
                    by_direction[merge.name].append(Crossing(
                        track, float(ts[i - 1] + STEP_MS * fraction), origin, evidence,
                        int(ts[0]), int(ts[-1])))
    return by_direction


SCHEMA = """
CREATE TABLE events(
  event_id TEXT PRIMARY KEY, recording TEXT, direction TEXT, leader_id INTEGER, ramp_id INTEGER,
  follower_id INTEGER, start_ms INTEGER, end_ms INTEGER, leader_cross_ms REAL, ramp_cross_ms REAL,
  follower_cross_ms REAL, front_gap_s REAL, rear_gap_s REAL, duration_s REAL, visible_vehicle_count INTEGER,
  UNIQUE(recording, direction, ramp_id)
);
CREATE TABLE observations(
  recording TEXT, track_id INTEGER, frame_id INTEGER, timestamp_ms INTEGER, agent_type TEXT,
  x REAL, y REAL, vx REAL, vy REAL, psi_rad REAL, length REAL, width REAL,
  PRIMARY KEY(recording, timestamp_ms, track_id)
) WITHOUT ROWID;
CREATE TABLE crossings(
  recording TEXT, direction TEXT, track_id INTEGER, cross_ms REAL, approach TEXT,
  approach_evidence_ms INTEGER, run_start_ms INTEGER, run_end_ms INTEGER, disposition TEXT
);
CREATE TABLE metadata(key TEXT PRIMARY KEY, value TEXT);
CREATE VIEW sample_tracks AS
SELECT e.event_id, (o.timestamp_ms-e.start_ms)*0.001 AS t_s,
  CASE o.track_id WHEN e.leader_id THEN 'main_leader' WHEN e.ramp_id THEN 'ramp'
    WHEN e.follower_id THEN 'main_follower' ELSE 'context' END AS role, o.*
FROM events e JOIN observations o ON e.recording=o.recording
  AND o.timestamp_ms BETWEEN e.start_ms AND e.end_ms;
"""


def screen(ordered, index, multiplicity):
    ramp = ordered[index]
    if ramp.origin != "ramp":
        return f"{ramp.origin}_approach", None
    if index == 0 or index == len(ordered) - 1:
        return "missing_neighbor", None
    front, back = ordered[index - 1], ordered[index + 1]
    trio = (front, ramp, back)
    if any(multiplicity[v.track] > 1 for v in trio):
        return "repeated_crossing", None
    if front.origin != "main" or back.origin != "main":
        return "neighbors_not_both_main", None
    # A tie involving either neighbor also leaves its identity ambiguous.
    around = ordered[max(0, index - 2):index + 3]
    if any(b.time - a.time <= 1e-6 for a, b in zip(around, around[1:])):
        return "crossing_time_tie", None
    start = max(v.first_ms for v in trio)
    end = min(v.last_ms for v in trio)
    if start > front.time or end < back.time:
        return "incomplete_joint_observation", None
    return "included", (front, back, start, end)


def extract_recording(db, path, merges):
    tracks = read_recording(path)
    groups = find_crossings(tracks, merges)
    events, coverage = [], set()
    for direction, crossings in groups.items():
        ordered = sorted(crossings, key=lambda v: v.time)
        multiplicity = Counter(c.track for c in ordered)
        for i, ramp in enumerate(ordered):
            status, selection = screen(ordered, i, multiplicity)
            db.execute("INSERT INTO crossings VALUES (?,?,?,?,?,?,?,?,?)",
                       (path.name, direction, ramp.track, ramp.time, ramp.origin, ramp.evidence_ms,
                        ramp.first_ms, ramp.last_ms, status))
            if selection is None:
                continue
            front, back, start, end = selection
            event = f"ZS_{path.stem.removeprefix('vehicle_tracks_')}_{direction}_{ramp.track}"
            events.append((event, path.name, direction, front.track, ramp.track, back.track,
                           start, end, front.time, ramp.time, back.time,
                           (ramp.time - front.time) / 1000, (back.time - ramp.time) / 1000,
                           (end - start) / 1000))
            coverage.update(range(start, end + 1, STEP_MS))
    db.executemany("INSERT INTO observations VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
                   ((path.name, *row) for rows in tracks.values() for row in rows
                    if row.timestamp_ms in coverage))
    for event in events:
        count, = db.execute("""SELECT COUNT(DISTINCT track_id) FROM observations
            WHERE recording=? AND timestamp_ms BETWEEN ? AND ?""",
                            (path.name, event[6], event[7])).fetchone()
        db.execute("INSERT INTO events VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)", (*event, count))
    return len(events)


def write_rows(cursor, stream):
    writer = csv.writer(stream)
    writer.writerow([column[0] for column in cursor.description])
    writer.writerows(cursor)


def write_csv(cursor, path):
    with path.open("w", newline="", encoding="utf-8-sig") as stream:
        write_rows(cursor, stream)


def write_core_archive(db, path):
    with ZipFile(path, "x", compression=ZIP_DEFLATED) as archive:
        for (event,) in db.execute("SELECT event_id FROM events ORDER BY event_id"):
            rows = db.execute("""SELECT * FROM sample_tracks WHERE event_id=? AND role!='context'
                                 ORDER BY timestamp_ms,track_id""", (event,))
            with archive.open(event + ".csv", "w") as entry:
                with TextIOWrapper(entry, encoding="utf-8-sig", newline="") as stream:
                    write_rows(rows, stream)


def build(folder, files, map_path):
    merges = mapped_merges(map_path)
    db = sqlite3.connect(folder / "samples.sqlite")
    try:
        db.executescript(SCHEMA)
        with db:
            for path in files:
                count = extract_recording(db, path, merges)
                print(f"{path.name}: {count} events", flush=True)
            info = {
                "dataset": "INTERACTION", "site": SITE, "recordings": [p.name for p in files],
                "approach_rule": "First 3 continuous 100 ms frames in a mapped branch within 45 m upstream of the taper tip.",
                "selection": "Adjacent observed forward gate crossings, main-ramp-main, with all three continuously observed from first to last crossing.",
                "window": "Maximal continuous shared observed interval of the three core vehicles, inclusive; all rows of the vehicle file in this interval are context.",
                "units": "Positions and dimensions in m, velocity in m/s, psi_rad in radians; cross_ms interpolated from vehicle centers.",
                "gates_xy_m": {m.name: m.gate.tolist() for m in merges},
            }
            db.executemany("INSERT INTO metadata VALUES (?,?)",
                           ((key, json.dumps(value)) for key, value in info.items()))
        write_csv(db.execute("SELECT * FROM events ORDER BY recording,direction,ramp_cross_ms"),
                  folder / "events.csv")
        write_core_archive(db, folder / "core_tracks.zip")
        example = db.execute("""SELECT event_id FROM events
            ORDER BY (event_id='ZS_000_westbound_19') DESC, recording,ramp_cross_ms LIMIT 1""").fetchone()
        if example:
            write_csv(db.execute("""SELECT * FROM sample_tracks WHERE event_id=?
                ORDER BY timestamp_ms,track_id""", example), folder / f"{example[0]}.csv")
        print("Counts by direction:",
              db.execute("SELECT direction,count(*) FROM events GROUP BY direction").fetchall())
    finally:
        db.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=SOURCE)
    parser.add_argument("--map", type=Path, default=MAP)
    parser.add_argument("--output", type=Path, default=DEST)
    args = parser.parse_args()
    files = sorted(args.source.glob("vehicle_tracks_*.csv"))
    if not files:
        parser.error(f"No vehicle recordings in {args.source}")
    if args.output.exists():
        parser.error(f"Output directory already exists: {args.output}")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.output.parent) as temp:
        folder = Path(temp) / "samples"
        folder.mkdir()
        build(folder, files, args.map)
        folder.rename(args.output)


if __name__ == "__main__":
    main()
