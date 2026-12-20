"""Export independent, tightly cropped maze plots and a separate legend.

Usage: python3 figure_trajectory.py --maze-15 /path/to/poses.csv
       python3 figure_trajectory.py /path/to/run --method psdf_gpu --seed 0
       python3 figure_trajectory.py --example

Only recorded poses are used. No simulator, planner or solver is imported.
Coordinates are metres and yaw is radians.
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import sys
from zipfile import BadZipFile

import matplotlib as mpl
from matplotlib import patheffects
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Polygon
from matplotlib.path import Path as MarkerPath
from matplotlib.legend_handler import HandlerTuple
import numpy as np
import yaml


PANELS = {"maze_50": "Maze-50", "maze_15": "Maze-15", "oblique_maze_15": "Oblique-Maze-15"}
ROOT = Path(__file__).resolve().parent
DEFAULT_OUTPUT = ROOT / "output/pdf/figure_trajectory"
EXAMPLE = ROOT / "benchmarks/trajectory_example"
WALL, EDGE, INK = "#DEE7EF", "#93A6B8", "#122539"
REFERENCE, EXECUTED = "#000000", "#007CCA"
BODY, OUTLINE = "#FFB744", "#C96D09"


# Static geometry in metres for pose CSVs without scene metadata. Rectangles
# use (xmin, ymin, xmax, ymax). Trace geometry always takes precedence.
_RECTANGLES = {
    "maze_50": (
        (-0.15, -0.15, 0.0, 1.05), (0.0, -0.15, 1.95, 0.0),
        (1.95, -0.15, 2.1, 1.05), (-0.15, 1.05, 0.0, 2.025),
        (1.95, 1.05, 2.1, 2.025), (0.0, 2.85, 1.95, 3.0),
        (-0.15, 2.025, 0.0, 3.0), (1.95, 2.025, 2.1, 3.0),
        (0.0, 0.0, 1.65, 0.375), (1.8, 0.15, 1.95, 0.3),
        (0.15, 0.9, 1.95, 1.2), (0.0, 1.725, 1.5375, 2.325),
        (1.6875, 1.875, 1.8, 2.175), (1.8, 1.8, 1.95, 2.25),
        (0.15, 0.525, 0.3, 0.9), (0.3, 0.6, 0.45, 0.9),
        (0.45, 0.75, 0.9, 0.9), (0.9, 0.525, 1.05, 0.9),
        (1.05, 0.675, 1.2, 0.9), (1.2, 0.75, 1.5, 0.9),
        (0.45, 0.375, 0.75, 0.45), (0.6, 0.45, 0.75, 0.6),
        (1.2, 0.375, 1.65, 0.45), (1.2, 0.45, 1.35, 0.525),
        (1.35, 0.45, 1.8, 0.6), (1.65, 0.6, 1.8, 0.75),
        (0.15, 1.2, 0.3, 1.575), (0.3, 1.2, 0.45, 1.5),
        (0.45, 1.2, 0.9, 1.35), (0.9, 1.2, 1.05, 1.575),
        (1.05, 1.2, 1.2, 1.425), (1.2, 1.2, 1.5, 1.35),
        (0.45, 1.65, 0.75, 1.725), (0.6, 1.5, 0.75, 1.65),
        (1.2, 1.65, 1.65, 1.725), (1.2, 1.575, 1.35, 1.65),
        (1.35, 1.5, 1.8, 1.65), (1.65, 1.35, 1.8, 1.5),
        (0.15, 2.475, 0.3, 2.85), (0.3, 2.55, 0.45, 2.85),
        (0.45, 2.7, 0.9, 2.85), (0.9, 2.475, 1.05, 2.85),
        (1.05, 2.625, 1.2, 2.85), (1.2, 2.7, 1.5, 2.85),
        (0.45, 2.325, 0.75, 2.4), (0.6, 2.4, 0.75, 2.55),
        (1.2, 2.325, 1.65, 2.4), (1.2, 2.4, 1.35, 2.475),
        (1.35, 2.4, 1.8, 2.55), (1.65, 2.55, 1.8, 2.7),
    ),
    "maze_15": (
        (0.0, 0.0, 0.6, 0.45), (0.15, 0.6, 0.45, 0.9),
        (0.45, 0.75, 0.9, 0.9), (0.9, 0.6, 1.05, 0.9),
        (0.6, 0.0, 0.75, 0.6), (0.75, 0.0, 1.35, 0.45),
        (1.2, 0.45, 1.8, 0.6), (1.65, 0.6, 1.8, 0.75),
        (1.05, 0.75, 1.5, 0.9), (1.35, 0.0, 1.65, 0.45),
        (1.8, 0.15, 1.95, 0.3), (0.0, 0.9, 1.95, 1.05),
        (-0.15, -0.15, 0.0, 1.05), (0.0, -0.15, 1.95, 0.0),
        (1.95, -0.15, 2.1, 1.05),
    ),
    "oblique_maze_15": (
        (-0.15, 0.0, 0.0, 1.2), (0.0, 0.0, 0.75, 0.15),
        (0.75, 0.0, 1.5, 0.15), (0.0, 1.0875, 0.75, 1.2),
        (0.75, 1.0875, 1.5, 1.2), (1.5, 0.0, 1.65, 1.2),
    ),
}
_OBLIQUE_ISLANDS = (
    ((0.1875, 0.58125), (0.0, 0.3), (0.375, 0.3375), (0.43125, 0.46875)),
    ((0.13125, 1.0875), (0.0, 0.75), (0.15, 0.7125), (0.28125, 0.95625)),
    ((0.99375, 0.375), (0.76875, 0.5625), (0.63, 0.4875), (0.4125, 0.15), (0.975, 0.15)),
    ((0.975, 1.0875), (0.9, 1.0875), (0.9, 0.9)),
    ((0.43125, 0.88125), (0.35625, 0.73125), (0.50625, 0.6), (0.7125, 0.6), (0.675, 0.88125)),
    ((1.0875, 0.35625), (1.0125, 0.15), (1.275, 0.15), (1.275, 0.3)),
    ((1.5, 0.375), (1.29375, 0.15), (1.5, 0.15)),
    ((1.425, 0.8625), (1.5, 0.43125), (1.5, 0.88125)),
    ((1.03125, 0.95625), (0.88125, 0.88125), (0.9375, 0.65625), (1.06875, 0.525), (1.33125, 0.46875), (1.2, 0.825)),
)


def map_polygons(name):
    walls = [[(x0, y0), (x1, y0), (x1, y1), (x0, y1)]
             for x0, y0, x1, y1 in _RECTANGLES[name]]
    if name == "oblique_maze_15":
        walls.extend(_OBLIQUE_ISLANDS)
    return walls


@dataclass
class Panel:
    name: str
    reference: np.ndarray
    poses: np.ndarray | None
    walls: list[np.ndarray]
    footprint: list[np.ndarray]
    times: np.ndarray | None = None

    @property
    def bounds(self):
        vertices = np.vstack(self.walls)
        return vertices.min(axis=0), vertices.max(axis=0)


def points(values, columns, source, minimum=2):
    array = np.asarray(values, dtype=float)
    if (array.ndim != 2 or array.shape[1] != columns or len(array) < minimum
            or not np.isfinite(array).all()):
        raise ValueError(f"{source}: expected at least {minimum} finite rows of {columns} coordinates")
    return array


def check_order(times, count, source):
    times = np.asarray(times, dtype=float)
    if times.shape != (count,) or not np.isfinite(times).all() or np.any(np.diff(times) <= 0):
        raise ValueError(f"{source}: timestamps must increase within one trial")


def read_csv(path, *, poses=False, method="psdf_gpu", seed=0):
    """Read the repository's *_poses, trial_history, pose_sdf or reference CSV."""
    with path.open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        fields = set(reader.fieldnames or [])
        xy = ("x_m", "y_m") if {"x_m", "y_m"} <= fields else ("x", "y")
        yaw = next((k for k in ("yaw_rad", "theta_rad", "theta", "yaw") if k in fields), None)
        if not set(xy) <= fields or (poses and not yaw):
            required = "x_m,y_m,yaw_rad or x,y,theta" if poses else "x_m,y_m or x,y"
            raise ValueError(f"{path}: need {required}. Timing and summary logs cannot supply poses.")
        keys = (*xy, yaw) if poses else xy
        clock = next((k for k in ("t_s", "time", "simulation_time_s", "timestep", "step")
                      if k in fields), None)
        rows, times = [], []
        for row in reader:
            if "method" in fields and row["method"] != method:
                continue
            if "seed" in fields and row["seed"] != str(seed):
                continue
            try:
                rows.append([float(row[k]) for k in keys])
                if clock:
                    times.append(float(row[clock]))
            except (TypeError, ValueError) as exc:
                raise ValueError(f"{path}:{reader.line_num}: invalid coordinate or time") from exc
    if not rows:
        raise ValueError(f"{path}: no samples for {method}, seed {seed}")
    if clock:
        check_order(times, len(rows), path)
    data = points(rows, len(keys), path)
    if poses:
        seconds = np.asarray(times) if clock in ("t_s", "time", "simulation_time_s") else None
        return data, seconds
    return data


def find_log(directory, method, seed):
    """Do not fall back to a different trial if the requested indexed file is absent."""
    indexed = [directory / f"poses/{method}_seed{seed}.{ext}" for ext in ("npz", "csv")]
    indexed.extend([directory / f"{method}_seed{seed}_poses.csv", directory / "trajectories.npz"])
    candidates = [path for path in indexed if path.is_file()]
    if not candidates:
        if (any((directory / "poses").glob("*_seed*.npz"))
                or any((directory / "poses").glob("*_seed*.csv"))
                or any(directory.glob("*_seed*_poses.csv"))):
            return None
        for name in (f"{method}_poses.csv", "poses.csv", "raw_trace.npz", "data/raw_trace.npz"):
            path = directory / name
            if path.is_file():
                candidates.append(path)
        if not candidates:
            for folder in (directory, directory / "data"):
                for pattern in ("trial_history_*.csv", "pose_sdf_*.csv"):
                    candidates.extend(folder.glob(pattern))
    if len(candidates) > 1:
        raise ValueError(f"{directory}: multiple pose logs found. Pass the desired file explicitly.")
    return candidates[0] if candidates else None


def read_log(log, method, seed):
    sidecar = log.with_name(log.stem + "_metadata.json")
    metadata = json.loads(sidecar.read_text(encoding="utf-8")) if sidecar.exists() else {}
    if log.suffix == ".csv":
        poses, times = read_csv(log, poses=True, method=method, seed=seed)
        return poses, None, metadata, times
    if log.suffix != ".npz":
        raise ValueError(f"{log}: supply a .csv or .npz pose log")
    digest = metadata.get("raw_trace_sha256")
    if digest and hashlib.sha256(log.read_bytes()).hexdigest() != digest:
        raise ValueError(f"{log}: raw trace does not match its metadata")
    with np.load(log, allow_pickle=False) as trace:
        key = "poses" if "poses" in trace.files else f"{method}_{seed}"
        if key not in trace.files:
            raise ValueError(f"{log}: missing pose array for {method}, seed {seed}")
        poses = points(trace[key], 3, log)
        times = trace["pose_times_s"] if "pose_times_s" in trace.files else None
        if times is not None:
            check_order(times, len(poses), log)
        route = points(trace["reference_path"], 2, log) if "reference_path" in trace else None
        # Multi-trial trajectories.npz stores the geometry once for all seeds.
        for field, kind in (("walls", "obstacle_polygons"), ("footprint", "footprint_polygons")):
            if field in trace.files:
                vertices = trace[field]
                if vertices.ndim == 2:
                    vertices = vertices[None, ...]
                metadata.setdefault("geometry", {})[kind] = vertices.tolist()
    return poses, route, metadata, times


def robot_polygons(metadata, scenario, shape):
    geometry = metadata.get("geometry", {})
    if "footprint_polygons" in geometry:
        polygons = geometry["footprint_polygons"]
        if not polygons:
            raise ValueError("Empty robot geometry in trace metadata")
        return [points(p, 2, "footprint polygon", 3) for p in polygons]
    robot = metadata.get("robot", {})
    shape = robot.get("shape") or scenario.get("footprint") or shape
    if shape == "pentagon":
        angles = 2 * np.pi * np.arange(5) / 5 - np.pi / 2
        return [0.05 * np.column_stack((np.cos(angles), np.sin(angles)))]
    if shape != "rectangle":
        raise ValueError(f"Provide geometry.footprint_polygons for shape {shape!r}")
    dimensions = scenario.get("rectangle_geometry", {})
    size = np.array([robot.get(k, dimensions.get(k, default))
                     for k, default in (("length", 0.15), ("width", 0.08))], dtype=float)
    if not np.isfinite(size).all() or (size <= 0).any():
        raise ValueError("Invalid rectangle dimensions in metadata")
    return [np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]]) * size / 2]


def load_panel(name, source, *, reference=None, method="psdf_gpu", seed=0,
               shape="rectangle", preview=False):
    """Read a single trace. Never synthesize a trajectory from its reference."""
    source = Path(source)
    if source.is_dir():
        directory = source
        log = find_log(directory, method, seed)
    elif source.is_file():
        log = source
        directory = source.parent
        if directory.name in ("poses", "data") and not (directory / "run_manifest.yaml").exists():
            directory = directory.parent
    else:
        raise FileNotFoundError(source)
    if log is None and not preview:
        raise ValueError(
            f"{directory}: no pose log for {method}, seed {seed}. Need a pose CSV or raw_trace.npz. "
            "control_steps.csv and trial_results.csv lack XY/yaw. Use --preview for references only."
        )

    manifest_path = directory / "run_manifest.yaml"
    manifest = yaml.safe_load(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {}
    if not isinstance(manifest, dict):
        raise ValueError(f"{manifest_path}: invalid or incomplete manifest")
    scenario = manifest.get("scenario", {})
    metadata = {}
    poses = embedded = times = None
    if log is not None:
        poses, embedded, metadata, times = read_log(log, method, seed)
        if times is None and log.name == "trajectories.npz" and "dt_s" in scenario:
            times = np.arange(len(poses)) * float(scenario["dt_s"])
            check_order(times, len(poses), log)
        if source.is_dir() and scenario.get("seeds") and seed not in scenario["seeds"]:
            raise ValueError(f"{source}: seed {seed} is absent from the manifest")
        if "pentagon" in log.stem.split("_"):
            shape = "pentagon"
    for recorded in (scenario.get("environment"), metadata.get("scenario", {}).get("maze_type")):
        if recorded and recorded != name:
            raise ValueError(f"{source}: expected {name}, found {recorded}")

    if reference is None and embedded is not None:
        route = embedded
    else:
        ref = directory / "reference_path.csv"
        if reference is not None:
            ref = Path(reference)
        elif log is not None and log.with_name("reference_path.csv").is_file():
            ref = log.with_name("reference_path.csv")
        if not ref.is_file():
            flag = name.replace("_", "-")
            raise ValueError(f"{ref} missing. Supply --{flag}-ref with the recorded reference CSV")
        route = read_csv(ref, method=method, seed=seed)
        if embedded is not None and (route.shape != embedded.shape or not np.allclose(route, embedded)):
            raise ValueError(f"{log}: embedded and supplied reference paths disagree")

    # Frozen map vertices keep CSV rendering independent of CUDA, acados and later map edits.
    obstacles = metadata.get("geometry", {}).get("obstacle_polygons")
    if obstacles is None:
        obstacles = map_polygons(name)
    walls = [points(p, 2, "obstacle polygon", 3) for p in obstacles]
    counts = scenario.get("obstacle_edge_counts")
    if name == "maze_50" and (len(walls) != 50 or (counts and len(counts) != 50)):
        raise ValueError(f"{source}: a different connected maze cannot be labelled Maze-50")
    if name == "maze_15" and (len(walls) != 15 or (poses is not None and counts and len(counts) != 15)):
        raise ValueError(f"{source}: expected 15 obstacles for Maze-15")
    if not walls:
        raise ValueError(f"{source}: no map polygons in trace metadata")
    panel = Panel(name, route, poses, walls, robot_polygons(metadata, scenario, shape), times)
    lo, hi = panel.bounds
    if np.any(hi <= lo):
        raise ValueError(f"{source}: degenerate map bounds")
    for label, xy in (("reference", route), ("trajectory", None if poses is None else poses[:, :2])):
        if xy is not None and ((xy < lo).any() or (xy > hi).any()):
            raise ValueError(f"{source}: {label} outside {PANELS[name]} bounds. Check map version and units.")
    return panel


def snapshot_indices(poses, spacing):
    """Select original samples nearest to equal arc-length intervals, including both ends."""
    if not np.isfinite(spacing) or spacing <= 0:
        raise ValueError("Footprint spacing must be positive and finite")
    arc = np.r_[0, np.cumsum(np.linalg.norm(np.diff(poses[:, :2], axis=0), axis=1))]
    if arc[-1] == 0:
        return np.array([0, len(poses) - 1])
    count = min(len(poses), max(2, round(arc[-1] / spacing) + 1))
    target = np.linspace(0, arc[-1], count)
    right = np.searchsorted(arc, target).clip(1, len(poses) - 1)
    indices = np.where(target - arc[right - 1] <= arc[right] - target, right - 1, right)
    indices[0], indices[-1] = 0, len(poses) - 1
    return np.unique(indices)


def world_polygon(vertices, pose):
    x, y, yaw = pose
    c, s = np.cos(yaw), np.sin(yaw)
    return vertices @ np.array([[c, s], [-s, c]]) + [x, y]


# Outline each dash separately, leaving the blue line visible through gaps
# and on both sides of an exact overlap. All widths are in print points.
REF_LINE = dict(color=REFERENCE, lw=0.63, ls=(0, (3.2, 3.55)), dash_capstyle="round",
                dash_joinstyle="round",
                path_effects=[patheffects.withStroke(linewidth=0.91, foreground="white")])
RUN_LINE = dict(color=EXECUTED, lw=0.95, solid_capstyle="round", solid_joinstyle="round")
FOOTPRINT = dict(facecolor=mpl.colors.to_rgba(BODY, 0.25),
                 edgecolor=mpl.colors.to_rgba(OUTLINE, 0.90), linewidth=0.28)
START = dict(marker="o", markerfacecolor="white", markeredgecolor=INK, mew=0.76, ms=3.26, ls="")
GOAL = dict(marker="s", markerfacecolor=INK, markeredgecolor="white", mew=0.42, ms=3.48, ls="")


def draw_panel(ax, panel, spacing, *, frame=None):
    lo, hi = panel.bounds
    ax.set(xlim=(lo[0], hi[0]), ylim=(lo[1], hi[1]), aspect="equal")
    ax.set_axis_off()
    for wall in panel.walls:
        ax.add_patch(Polygon(wall, facecolor=WALL, edgecolor=EDGE, linewidth=0.26,
                             clip_on=False, zorder=1, gid="map"))
    if panel.poses is not None and frame is None:
        for i in snapshot_indices(panel.poses, spacing):
            for poly in panel.footprint:
                ax.add_patch(Polygon(world_polygon(poly, panel.poses[i]), **FOOTPRINT,
                                     zorder=2, gid="footprints"))
    if panel.poses is not None:
        stop = len(panel.poses) if frame is None else frame + 1
        ax.plot(*panel.poses[:stop, :2].T, **RUN_LINE, zorder=3, gid="executed")
    ax.plot(*panel.reference.T, **REF_LINE, zorder=4, gid="reference")
    if panel.name == "maze_50" and panel.poses is None:
        # Direction cues on the long reference-only preview, clear of the end markers.
        segments = np.diff(panel.reference, axis=0)
        lengths = np.linalg.norm(segments, axis=1)
        arc = np.r_[0, np.cumsum(lengths)]
        for distance in np.arange(0.8, arc[-1] - 0.4, 2.0):
            i = np.searchsorted(arc, distance, side="right") - 1
            tip = panel.reference[i] + (distance - arc[i]) * segments[i] / lengths[i]
            angle = np.degrees(np.arctan2(segments[i, 1], segments[i, 0]))
            ax.plot(*tip, marker=(3, 0, angle - 90), ms=4.1, mew=0, color=REFERENCE,
                    zorder=5, gid="reference")
    # Perturbed starts can differ from the nominal reference. Keep the goal
    # on the reference even when a run stops short of it.
    start = panel.reference[0] if panel.poses is None else panel.poses[0, :2]
    ax.plot(*start, **START, zorder=5, gid="markers")
    ax.plot(*panel.reference[-1], **GOAL, zorder=5, gid="markers")
    if frame is not None:
        pose = panel.poses[frame]
        for poly in panel.footprint:
            ax.add_patch(Polygon(world_polygon(poly, pose), facecolor=BODY, edgecolor="#95510D",
                                 linewidth=0.44, zorder=6))
        # The heading chevron rotates with the body, not the reference tangent.
        dimensions = np.ptp(np.vstack(panel.footprint), axis=0)
        chevron = np.array([[0.31, 0], [-0.19, 0.30], [-0.09, 0], [-0.19, -0.30]])
        ax.add_patch(Polygon(world_polygon(chevron * dimensions, pose), fc=INK, ec="none", zorder=7))


def make_panel_figure(panel, spacing=0.19, *, frame=None):
    """An unlabelled map at its original aspect ratio, padded only for wall strokes."""
    lo, hi = panel.bounds
    dx, dy = hi - lo
    # Nominal printed widths keep stroke weights consistent at half a column.
    width = 115.2 if panel.name == "maze_50" else 120.0
    pad = 0.36
    height = (width - 2 * pad) * dy / dx + 2 * pad
    fig = Figure(figsize=(width / 72, height / 72))
    ax = fig.add_axes([pad / width, pad / height, 1 - 2 * pad / width, 1 - 2 * pad / height])
    draw_panel(ax, panel, spacing, frame=frame)
    return fig


def footprint_handle(polygons, size):
    """A miniature of the recorded body in its local coordinate frame."""
    vertices = np.vstack(polygons)
    center = (vertices.min(axis=0) + vertices.max(axis=0)) / 2
    paths = [MarkerPath(np.vstack((p, p[0])) - center, closed=True) for p in polygons]
    return Line2D([], [], ls="", marker=MarkerPath.make_compound_path(*paths),
                  ms=size, markerfacecolor=FOOTPRINT["facecolor"],
                  markeredgecolor=FOOTPRINT["edgecolor"], mew=FOOTPRINT["linewidth"])


def make_legend(panels):
    """A single-row vector legend, independent of all map canvases."""
    bodies = {tuple(map(len, p.footprint)): p.footprint for p in panels if p.poses is not None}
    handles = [Line2D([], [], **REF_LINE)]
    labels = ["Reference"]
    if bodies:
        size = 8.2 if len(bodies) == 1 else 6.8
        symbols = tuple(footprint_handle(polys, size) for polys in bodies.values())
        handles.extend([Line2D([], [], **RUN_LINE), symbols])
        labels.extend(["Executed", "Footprints"])
    handles.extend([Line2D([], [], **START), Line2D([], [], **GOAL)])
    labels.extend(["Start", "Goal"])
    fig = Figure(figsize=(3.4 if bodies else 2.05, 11.5 / 72))
    fig.legend(handles, labels, loc="center", bbox_to_anchor=(0.009, 0, 0.982, 1),
               ncol=len(handles), mode="expand", frameon=False, borderaxespad=0, borderpad=0,
               handler_map={tuple: HandlerTuple(ndivide=None, pad=0.12)},
               fontsize=7.5, labelcolor=INK, handlelength=2, handletextpad=0.38)
    return fig


def save_pair(fig, stem, dpi, *, transparent=False):
    stem.parent.mkdir(parents=True, exist_ok=True)
    for suffix in (".pdf", ".png"):
        path = stem.with_suffix(suffix)
        fig.savefig(path, dpi=dpi, transparent=transparent,
                    facecolor="none" if transparent else "white")
        print(path)


def save_snapshots(panel, folder, spacing, dpi):
    """One frame for each sampled footprint. Do not draw future executed poses."""
    folder.mkdir(parents=True, exist_ok=True)
    indices = snapshot_indices(panel.poses, spacing)
    columns = min(len(indices), 4)
    rows = (len(indices) + columns - 1) // columns
    dx, dy = panel.bounds[1] - panel.bounds[0]
    w, h = 120, 120 * dy / dx
    width, height = columns * (w + 9), rows * (h + 18)
    preview = Figure(figsize=(width / 72, height / 72))
    with (folder / "index.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["file", "step", "t_s", "x_m", "y_m", "yaw_rad"])
        for slot, index in enumerate(indices):
            stem = f"step_{index:04d}"
            save_pair(make_panel_figure(panel, frame=index), folder / stem, dpi)
            time = "" if panel.times is None else f"{panel.times[index]:.12g}"
            writer.writerow([stem, index, time, *panel.poses[index]])
            # Timestamps belong to the contact sheet only. Individual assets
            # keep the same crop as the unlabelled full trajectory.
            row, col = divmod(slot, columns)
            x, y = 4.5 + col * (w + 9), height - 4.5 - h - row * (h + 18)
            ax = preview.add_axes([x / width, y / height, w / width, h / height])
            draw_panel(ax, panel, spacing, frame=index)
            label = f"{time} s" if time else f"Step {index}"
            preview.text((x + w / 2) / width, (y - 10) / height, label,
                         fontsize=8.5, ha="center", color=INK)
    preview.savefig(folder / "overview.png", dpi=min(dpi, 240), facecolor="white")


def export(panels, output_dir, *, spacing=0.19, dpi=600, layers=False, snapshots=False):
    """Export each map on its own and keep optional transparent layers registered."""
    output_dir = Path(output_dir)
    style = {
        "font.family": "serif", "font.serif": ["Times New Roman", "Liberation Serif", "STIXGeneral"],
        "pdf.fonttype": 42, "path.simplify": False, "text.usetex": False,
        "savefig.bbox": None, "figure.autolayout": False, "figure.constrained_layout.use": False,
    }
    with mpl.rc_context(style):
        for panel in panels:
            name = panel.name + ("_reference_only" if panel.poses is None else "")
            fig = make_panel_figure(panel, spacing)
            save_pair(fig, output_dir / name, dpi)
            if snapshots and panel.poses is not None:
                save_snapshots(panel, output_dir / "snapshots" / name, spacing, dpi)
            if layers:
                ax = fig.axes[0]
                artists = [*ax.patches, *ax.lines]
                for group in dict.fromkeys(artist.get_gid() for artist in artists):
                    for artist in artists:
                        artist.set_visible(artist.get_gid() == group)
                    save_pair(fig, output_dir / "layers" / name / group, dpi, transparent=True)
        save_pair(make_legend(panels), output_dir / "legend", dpi, transparent=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("root", type=Path, nargs="?", help="Run root with one or more environment folders")
    for key, title in PANELS.items():
        flag = "--" + key.replace("_", "-")
        parser.add_argument(flag, dest=key, type=Path, help=f"{title} pose CSV, NPZ or directory")
        parser.add_argument(flag + "-ref", dest=key + "_ref", type=Path,
                            help=f"{title} reference CSV (default: adjacent reference_path.csv)")
    parser.add_argument("--method", default="psdf_gpu", help="Method for indexed or combined logs")
    parser.add_argument("--seed", type=int, default=0, help="Seed for indexed or combined logs")
    parser.add_argument("--oblique-shape", choices=("rectangle", "pentagon"), default="rectangle",
                        help="Body shape for an unlabelled Oblique-Maze-15 log")
    parser.add_argument("--spacing", type=float, default=0.19, help="Footprint spacing in metres")
    parser.add_argument("--dpi", type=int, default=600, help="PNG resolution")
    parser.add_argument("--output-dir", "--output", type=Path, help="Directory for independent PDF/PNG pairs")
    parser.add_argument("--layers", action="store_true", help="Also save aligned transparent layers per map")
    parser.add_argument("--snapshots", action="store_true",
                        help="Save a separate frame and pose index for each displayed footprint")
    parser.add_argument("--preview", action="store_true", help="Allow reference-only output for missing poses")
    parser.add_argument("--example", action="store_true",
                        help="Render the three complete PSDF-GPU seed 0 runs from the bundled logs")
    args = parser.parse_args(argv)
    if args.dpi <= 0 or not np.isfinite(args.spacing) or args.spacing <= 0:
        parser.error("--dpi and --spacing must be positive and finite")
    sources = {name: getattr(args, name) for name in PANELS}
    refs = {name: getattr(args, name + "_ref") for name in PANELS}
    if args.example:
        if args.root or any(sources.values()) or any(refs.values()) or args.seed or args.method != "psdf_gpu":
            parser.error("--example uses only the bundled PSDF-GPU seed 0 runs")
        if args.oblique_shape != "rectangle":
            parser.error("The example logs were recorded with a rectangular robot")
        args.root = EXAMPLE
    if args.root:
        if not args.root.is_dir():
            parser.error(f"No such run directory: {args.root}")
        for name in PANELS:
            if sources[name] is None and (args.root / name).is_dir():
                sources[name] = args.root / name
    panels = []
    for key, source in sources.items():
        if source is None:
            if refs[key] is not None:
                parser.error(f"Supply the corresponding pose log or folder for {PANELS[key]}")
            continue
        try:
            panel = load_panel(key, source, reference=refs[key], method=args.method, seed=args.seed,
                               preview=args.preview, shape=args.oblique_shape if key == "oblique_maze_15" else "rectangle")
        except (OSError, ValueError, BadZipFile, yaml.YAMLError) as exc:
            parser.error(f"{PANELS[key]}: {exc}")
        if panel.poses is None:
            print(f"{PANELS[key]}: no pose log, drawing reference only", file=sys.stderr)
        else:
            print(f"{PANELS[key]}: {len(panel.poses)} poses, {len(panel.reference)} reference points")
        panels.append(panel)
    if not panels:
        parser.error("Provide a run root, --maze-50, --maze-15, --oblique-maze-15 or --example")
    output = DEFAULT_OUTPUT
    if args.example or args.preview:
        output /= "example" if args.example else "preview"
    export(panels, args.output_dir or output, spacing=args.spacing, dpi=args.dpi,
           layers=args.layers, snapshots=args.snapshots)


if __name__ == "__main__":
    main()
