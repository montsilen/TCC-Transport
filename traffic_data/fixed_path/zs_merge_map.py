"""Mapped approaches and receiving-lane gates for the two ZS lane drops."""

from dataclasses import dataclass
import xml.etree.ElementTree as ET

import numpy as np
import shapely
from shapely.geometry import LineString, Point, Polygon

from .audit_swept_footprints import DATA

SITE = "DR_CHN_Merging_ZS"
GATE_AFTER_M = 5.0
APPROACH_M = 45.0


def projection(points, axis):
    return np.sum(points * axis, axis=-1)


@dataclass
class Merge:
    name: str
    taper_lanelet: str
    receiving_lanelet: str
    tip: np.ndarray
    direction: np.ndarray
    center: np.ndarray
    gate: np.ndarray
    ramp: object
    main: object

    def crossings(self, xy):
        """Yield the right-hand frame index and sub-frame fraction for each forward crossing."""
        signed = projection(xy - self.center, self.direction)
        candidates = np.flatnonzero((signed[:-1] < 0) & (signed[1:] >= 0))
        for i in candidates:
            fraction = -signed[i] / (signed[i + 1] - signed[i])
            point = xy[i] + fraction * (xy[i + 1] - xy[i])
            along = self.gate[1] - self.gate[0]
            relative = projection(point - self.gate[0], along) / projection(along, along)
            if 0 <= relative <= 1:
                yield i + 1, fraction

    def gate_crossing(self, track):
        return next((i for i, _ in self.crossings(track.xy)), None)


def mapped_merges(map_path=DATA / "maps" / "maps" / f"{SITE}.osm_xy"):
    root = ET.parse(map_path).getroot()
    nodes = {n.get("id"): (float(n.get("x")), float(n.get("y"))) for n in root.findall("node")}
    ways = {w.get("id"): np.array([nodes[n.get("ref")] for n in w.findall("nd")]) for w in root.findall("way")}
    bounds = {
        r.get("id"): {m.get("role"): ways[m.get("ref")] for m in r.findall("member")
                      if m.get("role") in ("left", "right")}
        for r in root.findall("relation")
    }

    def lane(lanelet, direction):
        left, right = (bounds[lanelet][side] for side in ("left", "right"))
        return tuple(x if projection(x[-1] - x[0], direction) > 0 else x[::-1] for x in (left, right))

    def polygon(lanelet, direction):
        left, right = lane(lanelet, direction)
        return Polygon(np.concatenate((left, right[::-1])))

    specifications = (
        ("eastbound", 1, "30028", "30037",
         ("30001", "30017", "30021", "30028"), ("30004", "30040", "30016", "30022", "30023")),
        ("westbound", -1, "30036", "30035",
         ("30041", "30044", "30025", "30036"), ("30043", "30032", "30024", "30031", "30035")),
    )
    merges = []
    for name, sign, taper, receiver, ramps, mains in specifications:
        heading = np.array([sign, 0])
        taper_left, taper_right = lane(taper, heading)
        tip = taper_left[-1]
        assert np.allclose(tip, taper_right[-1])
        left, right = lane(receiver, heading)
        fractions = np.linspace(0, 1, 101)
        centers = (shapely.get_coordinates(shapely.line_interpolate_point(LineString(left), fractions, normalized=True))
                   + shapely.get_coordinates(shapely.line_interpolate_point(LineString(right), fractions, normalized=True))) / 2
        centerline = LineString(centers)
        station = centerline.project(Point(tip)) + GATE_AFTER_M
        assert station < centerline.length
        center = shapely.get_coordinates(centerline.interpolate(station))[0]
        tangent = shapely.get_coordinates(centerline.interpolate(station + 0.05))[0] - center
        direction = tangent / np.linalg.norm(tangent)
        perpendicular = np.array([-direction[1], direction[0]])
        gate = shapely.get_coordinates(polygon(receiver, heading).intersection(
            LineString([center - 15 * perpendicular, center + 15 * perpendicular])))
        assert gate.shape == (2, 2)
        merges.append(Merge(name, taper, receiver, tip, direction, center, gate,
                            shapely.union_all([polygon(k, heading) for k in ramps]),
                            shapely.union_all([polygon(k, heading) for k in mains])))
    return merges
