#!/usr/bin/env python3
"""Compare five controllers in planar mazes with 15 or 50 obstacles."""

import argparse
from collections import Counter
import csv
from datetime import datetime, timezone
import hashlib
import os
from pathlib import Path
import platform
import signal
import subprocess
import sys
from time import perf_counter

import numpy as np

from sim.connected_mazes import CONNECTED_MAZES, MAZE_UNIT


ROOT = Path(__file__).resolve().parent
SCENARIOS = {
    "maze_15": "Maze-15",
    "oblique_maze_15": "Oblique-Maze-15",
    "maze_50": "Maze-50",
    "oblique_maze_50": "Oblique-Maze-50",
}
DEFAULT_SCENARIOS = ("maze_15", "oblique_maze_15")
METHODS = {
    "obca": ("obca", None),
    "dcbf": ("dcbf", None),
    "psdf_gpu": ("psdf", "cuda"),
    "psdf_cpu": ("psdf", "cpu"),
    "gjk": ("gjk", "cpu"),
}
PSDF_BACKENDS = {"cuda": "cuda", "cpu": "cpu"}
CONTROLLER_LABELS = {
    "obca": "OBCA",
    "dcbf": "DCBF",
    "gjk": "GJK+EPA-MPC — CPU (Muli FP32)",
    "psdf_cpu": "PSDF-MPC — CPU (C++ FP32)",
    "psdf_gpu": "PSDF-MPC — GPU",
}
DT = 0.1
SIMULATION_TIME = 60.0
ASTAR_MARGINS = {"maze_15": 0.03, "oblique_maze_15": 0.04}
CORRIDOR_WIDTH = MAZE_UNIT
CONFIG = {
    "rectangle_geometry": {"length": 0.150, "width": 0.08},
    "localization_error": {"enabled": False},
    "trial_failure_criteria": {
        "enabled": True,
        "movement_window_sec": 4.0,
        "movement_threshold": 0.03,
        "max_consecutive_solver_failures": 20,
    },
}
SCENARIO_CONFIG = {
    "maze_15": {
        "obca": {"margin_dist": 0.0005},
        "dcbf": {"margin_dist": 0.0005},
    },
    "oblique_maze_15": {
        "local_reference": {"hold_terminal_heading": True},
        "obca": {"margin_dist": 0.001},
    },
}
for connected, base in CONNECTED_MAZES.items():
    ASTAR_MARGINS[connected] = ASTAR_MARGINS[base]
    SCENARIO_CONFIG[connected] = {**SCENARIO_CONFIG.get(base, {})}

START_PERTURBATION = {
    "enabled": True,
    "position_std": 0.05,
    "heading_std_deg": float(np.rad2deg(0.10)),
    "max_sigma": 3.0,
    "min_clearance": 0.010,
    "max_attempts": 1000,
}
MILLISECONDS_FIELDS = ("computation_mean_ms", "computation_p95_ms")
TRIAL_FIELDS = (
    "method", "seed", "status", "failure_reason", "final_time_s", "wall_time_s",
    "start_x_m", "start_y_m", "start_theta_rad", "start_pose_matches",
    "reference_path_matches", "pose_samples", "tracking_rmse_m",
    "minimum_clearance_m", "collision_detected", "first_collision_time_s",
    "first_control_ms", "timed_successful_steps",
    *MILLISECONDS_FIELDS, "query_device", "psdf_backend", "gjk_backend", "cuda_graph_captured", "backend_verified",
    "E_max", "K_max", "active_clusters", "active_edges", "persistent_cuda",
    "animation_file", "animation_error",
)
STEP_FIELDS = (
    "method", "seed", "step", "simulation_time_s", "elapsed_ms", "first_call",
    "input_returned", "raw_status", "status_code", "success", "solver_called",
)
SUMMARY_FIELDS = (
    "method", "expected_trials", "recorded_trials", "completed_trials",
    "missing_seeds", "duplicate_seeds", "success", "failure", "timeout", "error",
    "interrupted", "success_rate", "wall_time_mean_s", "tracking_rmse_mean_m", "rmse_trials",
    "minimum_clearance_m", "clearance_trials", "collision_checked_trials",
    "collision_trials", "collision_free_success", "timed_successful_steps",
    *MILLISECONDS_FIELDS, "trials_with_timing", "pose_path_verified_trials",
    "pose_path_mismatches", "backend_verified_trials", "backend_mismatches",
)
COMPARISON_FIELDS = (
    "Environment", "Controller", "Success [%]", "Tracking RMSE [mm]",
    "Min. clearance [mm]", "Mean time [ms]", "P95 time [ms]",
)


def write_csv(path, fields, rows):
    with path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def prepare_scenario(output_dir, seeds, *, maze_type="maze_15", dummy_obstacles=0):
    from models.dd import (
        DifferentialDriveDynamics,
        DifferentialDriveMultipleGeometry,
        DifferentialDriveRectangleGeometry,
        DifferentialDriveStates,
        DifferentialDriveSystem,
    )
    from planning.path_generator.search_path_generator import AstarLoSPathGenerator
    from sim.simulation_mpc import simulation_mpc
    from sim.start_perturbation import sample_start_pose

    config = {**CONFIG, "environment": {"dummy_obstacles": dummy_obstacles}}
    nominal, goal, grid, obstacles = simulation_mpc().create_env(maze_type, config)
    geometry = DifferentialDriveMultipleGeometry()
    geometry.add_geometry(DifferentialDriveRectangleGeometry(
        **CONFIG["rectangle_geometry"], rear_dist=0.0,
    ))
    system = DifferentialDriveSystem(
        DifferentialDriveStates(nominal.copy()), geometry, DifferentialDriveDynamics(), dt=DT,
    )
    planner = AstarLoSPathGenerator(grid, quad=False, margin=ASTAR_MARGINS[maze_type])
    path = planner.generate_path(system, obstacles, goal)
    if path.ndim != 2 or path.shape[1] != 2 or len(path) < 2 or not np.isfinite(path).all():
        raise ValueError(f"Planner did not produce a finite XY polyline for {maze_type}")

    def pose_fields(prefix, pose):
        return dict(zip(
            (f"{prefix}_x_m", f"{prefix}_y_m", f"{prefix}_theta_rad"), pose,
        ))

    starts = {}
    rows = []
    for seed in seeds:
        pose, info = sample_start_pose(
            nominal, geometry, obstacles, grid[0], {**START_PERTURBATION, "seed": seed},
        )
        starts[seed] = pose
        rows.append({
            "seed": seed,
            **pose_fields("nominal", info["nominal_pose"]),
            **pose_fields("start", pose),
            **pose_fields("delta", info["delta_pose"]),
            "initial_clearance_m": info["initial_clearance"],
            "attempts": info["attempts"],
        })
    write_csv(output_dir / "start_poses.csv", rows[0], rows)
    write_csv(output_dir / "reference_path.csv", ("x_m", "y_m"), (
        {"x_m": x, "y_m": y} for x, y in path
    ))
    polygons = [region.get_ccw_vertices() for region in geometry.equiv_rep()]
    walls = [obstacle.get_ccw_vertices() for obstacle in obstacles]
    return starts, path, (polygons, walls)


def tracking_rmse(poses, path):
    segments = np.diff(path, axis=0)
    squared_lengths = np.sum(segments ** 2, axis=1)
    offsets = poses[:, None, :2] - path[None, :-1, :]
    fraction = np.divide(
        np.sum(offsets * segments, axis=2), squared_lengths,
        out=np.zeros(offsets.shape[:2]), where=squared_lengths > 0,
    )
    residuals = offsets - np.clip(fraction, 0, 1)[..., None] * segments
    return float(np.sqrt(np.min(np.sum(residuals ** 2, axis=2), axis=1).mean()))


def clearance_metrics(poses, geometry):
    from sim.start_perturbation import pose_clearance

    finite_indices = np.flatnonzero(np.isfinite(poses).all(axis=1))
    if not len(finite_indices):
        return {}

    samples = [(index, pose_clearance(poses[index], *geometry)) for index in finite_indices]
    first_collision = next((index for index, distance in samples if distance <= 0.0), None)
    collision_detected = True if first_collision is not None else None
    if collision_detected is None and len(samples) == len(poses):
        collision_detected = False
    return {
        "minimum_clearance_m": min(distance for _, distance in samples),
        "collision_detected": collision_detected,
        "first_collision_time_s": float(first_collision * DT) if first_collision is not None else None,
    }


def time_statistics(samples):
    if not len(samples):
        return dict.fromkeys(MILLISECONDS_FIELDS)
    return {
        "computation_mean_ms": float(np.mean(samples)),
        "computation_p95_ms": float(np.percentile(samples, 95)),
    }


def inspect_backend(controller, optimizer_type, device, has_control_input, obstacle_edges):
    if device is None or controller is None:
        return {}
    optimizer = controller._optimizer
    if optimizer_type == "gjk":
        model = getattr(optimizer, "ped_model", None)
        if model is None:
            return {}
        return {
            "query_device": "cpu", "gjk_backend": model.backend, "cuda_graph_captured": False,
            "E_max": model._max_edges, "K_max": model._max_obstacles,
            "active_clusters": model.active_clusters,
            "backend_verified": (device == "cpu" and model.backend == "muli_fp32"
                                 and model._max_edges == max(obstacle_edges)
                                 and model._max_obstacles == len(obstacle_edges)
                                 and model.has_obstacles and model.active_clusters == len(obstacle_edges)),
        }

    wrapper = optimizer.psdf_wrapper
    if wrapper is None:
        return {}
    persistent = optimizer.persistent_cuda
    captured = persistent or wrapper._graph is not None
    matches_device = wrapper.device.type == device
    backend = wrapper.psdf.backend
    if device == "cuda":
        verified = matches_device and captured
        if matches_device and not captured and not has_control_input:
            verified = None
    else:
        verified = (matches_device and wrapper._graph_batch_size is None
                    and not captured and wrapper.cpu_scene is not None)
    # Inspect the final device buffers outside the timed control loop.
    edge_counts = wrapper.mask.sum(dim=1).tolist()
    if (backend != PSDF_BACKENDS[device]
            or wrapper.E_max != max(obstacle_edges) or wrapper.K_max != len(obstacle_edges)
            or wrapper.active_clusters != len(obstacle_edges) or edge_counts != obstacle_edges):
        verified = False
    return {
        "query_device": str(wrapper.device),
        "psdf_backend": backend,
        "cuda_graph_captured": captured,
        "persistent_cuda": persistent,
        "backend_verified": verified,
        "E_max": wrapper.E_max, "K_max": wrapper.K_max,
        "active_clusters": wrapper.active_clusters, "active_edges": sum(edge_counts),
    }


def navigate(test_sim, optimizer_type, config, start, path, *, maze_type="maze_15"):
    from test_nmpc import failed_trial_result

    interrupt_requested = False

    def handle_sigint(signum, frame):
        nonlocal interrupt_requested
        interrupt_requested = True
        raise KeyboardInterrupt

    previous_sigint = signal.signal(signal.SIGINT, handle_sigint)
    try:
        try:
            test_sim.mpc_test(
                maze_type, "rectangle", optimizer_type=optimizer_type,
                simulation_time=SIMULATION_TIME, config=config,
                initial_pose=start, reference_path=path, record_control_steps=True,
            )
            outcome = test_sim.last_run_outcome
        except KeyboardInterrupt:
            interrupt_requested = True
        except Exception as exc:
            if not interrupt_requested:
                outcome = failed_trial_result(test_sim, exc)
        if interrupt_requested:
            return {"status": "interrupted", "failure_reason": "keyboard_interrupt"}
        return outcome
    finally:
        signal.signal(signal.SIGINT, previous_sigint)


def run_trial(method, seed, start, path, geometry, animation_path=None, *, maze_type="maze_15", dummy_obstacles=0):
    from sim.simulation_mpc import simulation_mpc
    from test_nmpc import cleanup_simulation
    from utils.benchmark_trace import collect_true_poses

    optimizer_type, device = METHODS[method]
    scenario_config = SCENARIO_CONFIG.get(maze_type, {})
    params = {**scenario_config.get(optimizer_type, {}), "use_debug": False}
    obstacle_edges = [len(wall) for wall in geometry[1]]
    if optimizer_type == "psdf":
        # Benchmarks require the requested native backend, including on CPU.
        params["backend"] = PSDF_BACKENDS[device]
    if device is not None:
        params.update(device=device, use_cuda_graph=device == "cuda",
                      E_max=max(obstacle_edges), K_max=len(obstacle_edges))
    config = {**CONFIG, **scenario_config, optimizer_type: params,
              "environment": {"dummy_obstacles": dummy_obstacles}}
    test_sim = simulation_mpc()
    try:
        started = perf_counter()
        outcome = navigate(test_sim, optimizer_type, config, start, path, maze_type=maze_type)
        wall_time_s = perf_counter() - started
        robot = test_sim.robot
        controller = getattr(robot, "_controller", None)
        steps = getattr(robot, "control_steps", None) or []
        step_rows = []
        for index, step in enumerate(steps):
            step_rows.append({
                "method": method, "seed": seed, "step": index,
                "first_call": index == 0,
                **{key: step.get(key) for key in (
                    "simulation_time_s", "input_returned", "raw_status", "status_code",
                    "success", "solver_called",
                )},
                "elapsed_ms": step["elapsed_s"] * 1000,
            })
        times = [step["elapsed_ms"] for step in step_rows[1:] if step["success"] is True]
        poses = collect_true_poses(test_sim)
        observed_path = getattr(robot, "_global_path", None)
        # An unavailable observation is distinct from a measured mismatch.
        has_start = len(poses) > 0
        has_control_input = any(step["input_returned"] for step in step_rows)
        row = {
            "method": method, "seed": seed, "status": outcome["status"],
            "failure_reason": outcome.get("failure_reason"),
            "final_time_s": outcome.get("final_time", robot._system._time if robot else None),
            "wall_time_s": wall_time_s,
            "start_x_m": poses[0, 0] if has_start else None,
            "start_y_m": poses[0, 1] if has_start else None,
            "start_theta_rad": poses[0, 2] if has_start else None,
            "start_pose_matches": bool(np.array_equal(poses[0], start)) if has_start else None,
            "reference_path_matches": (
                bool(np.array_equal(observed_path, path)) if observed_path is not None else None
            ),
            "pose_samples": len(poses),
            "first_control_ms": step_rows[0]["elapsed_ms"] if step_rows else None,
            "timed_successful_steps": len(times),
            **time_statistics(times),
            **inspect_backend(controller, optimizer_type, device, has_control_input, obstacle_edges),
        }
        xy_poses = poses[np.isfinite(poses[:, :2]).all(axis=1)]
        if len(xy_poses):
            row["tracking_rmse_m"] = tracking_rmse(xy_poses, path)
        row.update(clearance_metrics(poses, geometry))
        parameters = vars(controller._param) if controller is not None else None
        if "gjk_backend" in row:
            parameters = {**parameters, "backend": row["gjk_backend"]}
        if animation_path is not None and outcome["status"] != "interrupted":
            if len(poses) < 2:
                row["animation_error"] = "No recorded motion"
            else:
                partial_path = animation_path.with_suffix(".partial.mp4")
                try:
                    test_sim.animate_world(
                        test_sim.sim, maze_type=maze_type, include_initial_pose=True,
                        output_path=partial_path,
                    )
                    partial_path.replace(animation_path)
                    row["animation_file"] = animation_path.relative_to(animation_path.parent.parent).as_posix()
                except Exception as exc:
                    row["animation_error"] = f"{type(exc).__name__}: {exc}"
                finally:
                    partial_path.unlink(missing_ok=True)
        return row, step_rows, times, parameters
    finally:
        cleanup_simulation(test_sim)


def summarize(method, rows, times, seeds):
    completed = [row for row in rows if row["status"] != "interrupted"]
    counts = Counter(row["status"] for row in rows)
    seed_counts = Counter(row["seed"] for row in completed)
    rmse = [row["tracking_rmse_m"] for row in completed if "tracking_rmse_m" in row]
    clearance = [row["minimum_clearance_m"] for row in completed if "minimum_clearance_m" in row]
    wall_times = [row["wall_time_s"] for row in completed if "wall_time_s" in row]
    pose_path_fields = ("start_pose_matches", "reference_path_matches")
    return {
        "method": method, "expected_trials": len(seeds), "recorded_trials": len(rows),
        "completed_trials": len(completed),
        "missing_seeds": len(set(seeds) - seed_counts.keys()),
        "duplicate_seeds": sum(count - 1 for count in seed_counts.values()),
        **{status: counts[status] for status in ("success", "failure", "timeout", "error", "interrupted")},
        "success_rate": counts["success"] / len(completed) if completed else None,
        "wall_time_mean_s": float(np.mean(wall_times)) if wall_times else None,
        "tracking_rmse_mean_m": float(np.mean(rmse)) if rmse else None,
        "rmse_trials": len(rmse),
        "minimum_clearance_m": min(clearance, default=None),
        "clearance_trials": len(clearance),
        "collision_checked_trials": sum(row.get("collision_detected") is not None for row in completed),
        "collision_trials": sum(row.get("collision_detected") is True for row in completed),
        "collision_free_success": sum(
            row["status"] == "success" and row.get("collision_detected") is False for row in completed
        ),
        "timed_successful_steps": len(times),
        "trials_with_timing": sum(row["timed_successful_steps"] > 0 for row in completed),
        **time_statistics(times),
        "pose_path_verified_trials": sum(all(row[key] is True for key in pose_path_fields) for row in completed),
        "pose_path_mismatches": sum(any(row[key] is False for key in pose_path_fields) for row in completed),
        "backend_verified_trials": sum(row.get("backend_verified") is True for row in completed),
        "backend_mismatches": sum(row.get("backend_verified") is False for row in completed),
    }


def comparison_rows(maze_type, summary):
    def millimeters(meters):
        return meters * 1000 if meters is not None else None

    by_method = {row["method"]: row for row in summary}
    for method, label in CONTROLLER_LABELS.items():
        if method not in by_method:
            continue
        row = by_method[method]
        completed = row["completed_trials"]
        yield {
            "Environment": SCENARIOS[maze_type],
            "Controller": label,
            "Success [%]": 100 * row["collision_free_success"] / completed if completed else None,
            "Tracking RMSE [mm]": millimeters(row["tracking_rmse_mean_m"]),
            "Min. clearance [mm]": millimeters(row["minimum_clearance_m"]),
            "Mean time [ms]": row["computation_mean_ms"],
            "P95 time [ms]": row["computation_p95_ms"],
        }


def git_output(*args):
    try:
        return subprocess.check_output(
            ["git", *args], cwd=ROOT, text=True, stderr=subprocess.DEVNULL,
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def make_manifest(seeds, methods=METHODS, *, maze_type="maze_15", animations=False):
    import casadi
    import torch
    from acados_template import AcadosOcpSolver

    index = torch.cuda.current_device() if torch.cuda.is_available() else None
    if "psdf_gpu" in methods and index is None:
        raise RuntimeError("The psdf_gpu benchmark requires CUDA.")
    corridor_width = CORRIDOR_WIDTH if CONNECTED_MAZES.get(maze_type, maze_type) == "maze_15" else None
    return {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "source": {
            "commit": git_output("rev-parse", "HEAD"),
            "working_tree_status": git_output(
                "status", "--short", "--", Path(__file__).name, "benchmarks",
                "test_nmpc.py", "control", "models", "planning", "sim", "utils",
            ),
            "runner_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        },
        "environment": {
            "platform": platform.platform(), "python": sys.version, "numpy": np.__version__,
            "torch": str(torch.__version__), "casadi": casadi.__version__,
            "acados_template_path": sys.modules[AcadosOcpSolver.__module__].__file__,
            "cpu_count": os.cpu_count(), "torch_threads": torch.get_num_threads(),
            "cuda_build": torch.version.cuda, "cuda_device": f"cuda:{index}" if index is not None else None,
            "gpu_name": torch.cuda.get_device_name(index) if index is not None else None,
            "variables": {key: os.environ.get(key) for key in (
                "ACADOS_SOURCE_DIR", "CUDA_VISIBLE_DEVICES", "OMP_NUM_THREADS",
                "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
            )},
        },
        "scenario": {
            **CONFIG,
            **SCENARIO_CONFIG.get(maze_type, {}),
            "environment": maze_type, "dynamics": "differential_drive", "footprint": "rectangle",
            "corridor_width_m": corridor_width,
            "don": CONFIG["rectangle_geometry"]["width"] / corridor_width if corridor_width else None,
            "dt_s": DT, "simulation_time_s": SIMULATION_TIME,
            "global_planner": "A* + Line of Sight from nominal start", "astar_margin_m": ASTAR_MARGINS[maze_type],
            "goal_position_tolerance_l1_m": 0.02, "plot": False, "animation": animations,
            "seeds": list(seeds), "start_perturbation": START_PERTURBATION,
        },
        "controllers": {
            method: {
                "optimizer_type": optimizer_type, "requested_query_device": device,
                "use_cuda_graph": device == "cuda",
                "solver": "CasADi/IPOPT" if device is None else "acados SQP-RTI",
                "solver_device": "cpu", "parameters": None,
            }
            for method, (optimizer_type, device) in METHODS.items() if method in methods
        },
        "collision_check": {
            "sample_interval_s": DT,
            "samples": "initial true pose and true pose after each plant step",
            "criterion": "footprint contact or overlap with an obstacle polygon at a sampled pose",
        },
        "timing": {
            "clock": "time.perf_counter", "unit": "ms",
            "scope": "generate_control_input, including scene updates if enabled, setup, solve and first input",
            "psdf_gpu": "submit and collect each horizon inside the same control call before the acados solve",
            "excludes": "global/local planning, diagnostics, plant integration and result writes",
            "first_call": "recorded separately per trial, including lazy initialization and GPU graph capture",
            "summary": "pooled successful control steps after the first call from completed trials",
            "wall_time_s": (
                "perf_counter elapsed seconds for each navigate() call, including simulation "
                "setup and execution, excluding shared scenario preparation, metrics, animation, "
                "cleanup and file writes"
            ),
        },
    }


def run_scenario(output_dir, seeds, methods, manifest, *, maze_type, animations, dummy_obstacles=0):
    import yaml

    animation_dir = output_dir / "animations"
    if animations:
        animation_dir.mkdir()
    starts, path, geometry = prepare_scenario(
        output_dir, seeds, maze_type=maze_type, dummy_obstacles=dummy_obstacles,
    )
    manifest["scenario"]["dummy_obstacles"] = dummy_obstacles
    manifest["scenario"]["obstacle_edge_counts"] = [len(wall) for wall in geometry[1]]
    for name in ("start_poses.csv", "reference_path.csv"):
        manifest[name] = hashlib.sha256((output_dir / name).read_bytes()).hexdigest()

    trial_rows = {method: [] for method in methods}
    pooled_times = {method: [] for method in methods}
    interrupted = False
    try:
        with (output_dir / "trial_results.csv").open("x", encoding="utf-8", newline="") as trial_file, (
            output_dir / "control_steps.csv"
        ).open("x", encoding="utf-8", newline="") as step_file:
            trial_writer = csv.DictWriter(trial_file, fieldnames=TRIAL_FIELDS)
            step_writer = csv.DictWriter(step_file, fieldnames=STEP_FIELDS)
            trial_writer.writeheader()
            step_writer.writeheader()
            for method in methods:
                for seed in seeds:
                    print(f"\n{method}, seed {seed}", flush=True)
                    animation_path = animation_dir / f"{method}_seed{seed}.mp4" if animations else None
                    row, steps, times, params = run_trial(
                        method, seed, starts[seed], path, geometry, animation_path,
                        maze_type=maze_type, dummy_obstacles=dummy_obstacles,
                    )
                    trial_writer.writerow(row)
                    step_writer.writerows(steps)
                    trial_file.flush()
                    step_file.flush()
                    trial_rows[method].append(row)
                    if row["status"] == "interrupted":
                        interrupted = True
                        break
                    pooled_times[method].extend(times)
                    if params is not None:
                        # Parameter ndarrays become plain arrays in the manifest.
                        manifest["controllers"][method]["parameters"] = {
                            key: val.tolist() if isinstance(val, np.ndarray) else val
                            for key, val in params.items()
                        }
                if interrupted:
                    break
    except KeyboardInterrupt:
        interrupted = True

    summary = [
        summarize(method, trial_rows[method], pooled_times[method], seeds)
        for method in methods
    ]
    write_csv(output_dir / "summary.csv", SUMMARY_FIELDS, summary)
    for method, rows in trial_rows.items():
        backend = manifest["controllers"][method]
        backend["observed_query_devices"] = sorted({
            row["query_device"] for row in rows if "query_device" in row
        })
        backend["cuda_graph_captured_trials"] = sum(
            row.get("cuda_graph_captured") is True for row in rows
        )
        backend["persistent_cuda_trials"] = sum(row.get("persistent_cuda") is True for row in rows)

    ocp_params = []
    for method in ("psdf_cpu", "psdf_gpu", "gjk"):
        if method not in methods:
            continue
        params = manifest["controllers"][method]["parameters"] or {}
        ocp_params.append({
            key: value for key, value in params.items()
            if key not in ("device", "backend", "use_cuda_graph", "use_persistent_cuda", "E_max", "K_max")
        })
    ocp_params_match = all(params and params == ocp_params[0] for params in ocp_params)

    coverage_complete = all(row["missing_seeds"] == row["duplicate_seeds"] == 0 for row in summary)
    shared_inputs_verified = all(
        row["pose_path_verified_trials"] == row["completed_trials"] for row in summary
    )
    backends_verified = all(
        row["backend_mismatches"] == 0 and row["backend_verified_trials"] > 0
        for row in summary if METHODS[row["method"]][1] is not None
    )
    manifest["verification"] = {
        "interrupted": interrupted, "seed_coverage_complete": coverage_complete,
        "shared_inputs_verified": shared_inputs_verified, "distance_backends_verified": backends_verified,
        "psdf_and_gjk_ocp_parameters_match": ocp_params_match,
        "by_method": summary,
    }
    with (output_dir / "run_manifest.yaml").open("x", encoding="utf-8") as stream:
        yaml.safe_dump(manifest, stream, allow_unicode=True, sort_keys=False)

    print(f"Results: {output_dir}")
    if interrupted:
        return 130, summary
    if not (coverage_complete and shared_inputs_verified and backends_verified and ocp_params_match):
        print("Benchmark verification failed. See summary.csv and run_manifest.yaml.", file=sys.stderr)
        return 1, summary
    if animations and any("animation_file" not in row for rows in trial_rows.values() for row in rows):
        print("Some animations could not be saved. See trial_results.csv.", file=sys.stderr)
        return 1, summary
    return 0, summary


def run_benchmark(output_dir, seeds, methods=METHODS, *, scenarios=("maze_15",), animations=False,
                  dummy_obstacles=0):
    if dummy_obstacles and any(name not in CONNECTED_MAZES for name in scenarios):
        raise ValueError("Dummy obstacles require maze_50 or oblique_maze_50")
    if output_dir.exists():
        raise FileExistsError(f"Choose a new results directory: {output_dir}")
    seeds = tuple(seeds)
    methods = tuple(methods)
    manifests = {
        maze_type: make_manifest(seeds, methods, maze_type=maze_type, animations=animations)
        for maze_type in scenarios
    }
    output_dir.mkdir(parents=True)
    comparison = []
    exit_code = 0
    try:
        for maze_type, manifest in manifests.items():
            print(f"\n{SCENARIOS[maze_type]}", flush=True)
            scenario_dir = output_dir
            if len(manifests) > 1:
                scenario_dir = output_dir / maze_type
                scenario_dir.mkdir()
            status, summary = run_scenario(
                scenario_dir, seeds, methods, manifest, maze_type=maze_type, animations=animations,
                dummy_obstacles=dummy_obstacles,
            )
            comparison.extend(comparison_rows(maze_type, summary))
            if status == 130:
                return status
            exit_code = max(exit_code, status)
    except KeyboardInterrupt:
        return 130
    finally:
        if comparison:
            comparison_path = output_dir / "comparison.csv"
            write_csv(comparison_path, COMPARISON_FIELDS, comparison)
            print(f"Comparison CSV: {comparison_path}")
    return exit_code


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trials", type=int, default=100,
                        help="Trials per controller and environment, using seeds 0 through N-1.")
    parser.add_argument("--scenarios", nargs="+", choices=SCENARIOS, default=list(DEFAULT_SCENARIOS),
                        help="Maze environments to run (default: maze_15 oblique_maze_15).")
    parser.add_argument("--methods", nargs="+", choices=METHODS, default=list(METHODS),
                        help="Controllers to run sequentially (default: all).")
    parser.add_argument("--results-dir", type=Path, help="New directory for this run.")
    parser.add_argument("--dummy-obstacles", type=int, default=0,
                        help="Extra squares outside the right wall of each 50-obstacle map (default: 0).")
    parser.add_argument("--animations", action="store_true", help="Save an MP4 per trial.")
    parser.add_argument("--no-persistent-cuda", action="store_true",
                        help="Use the ordinary PSDF CUDA Graph while retaining the same static scene.")
    args = parser.parse_args()
    if args.dummy_obstacles < 0:
        parser.error("--dummy-obstacles must be nonnegative")
    if args.dummy_obstacles and any(name not in CONNECTED_MAZES for name in args.scenarios):
        parser.error("--dummy-obstacles requires --scenarios maze_50 and/or oblique_maze_50")
    if not 1 <= args.trials <= 100:
        parser.error("--trials must be between 1 and 100")
    if len(set(args.methods)) != len(args.methods):
        parser.error("--methods must list each controller only once")
    if len(set(args.scenarios)) != len(args.scenarios):
        parser.error("--scenarios must list each environment only once")
    if args.no_persistent_cuda:
        for scenario in args.scenarios:
            SCENARIO_CONFIG.setdefault(scenario, {}).setdefault("psdf", {})["use_persistent_cuda"] = False
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    output_dir = args.results_dir or ROOT / "benchmark_runs" / f"maze_navigation_{timestamp}"
    try:
        return run_benchmark(
            output_dir.resolve(), range(args.trials), args.methods,
            scenarios=args.scenarios, animations=args.animations, dummy_obstacles=args.dummy_obstacles,
        )
    except (FileExistsError, ImportError, RuntimeError) as exc:
        print(str(exc), file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
