import argparse
import copy
import signal
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional

import yaml

from control import (
    DEFAULT_OPTIMIZER_TYPE,
    SUPPORTED_OPTIMIZER_TYPES,
)
from sim.connected_mazes import CONNECTED_MAZES
from sim.simulation_mpc import simulation_mpc
from sim.start_perturbation import resolve_start_perturbation
from sim.trial_metrics import TrialMetricsRecorder, collect_successful_solver_steps


PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_CONFIG_PATH = Path("config") / "config_benchmark.yaml"


def resolve_config_path(config_arg: str) -> str:
    config_path = Path(config_arg)
    if config_path.is_absolute() and config_path.exists():
        return str(config_path)

    candidates = [PROJECT_ROOT / config_path]
    if len(config_path.parts) == 1:
        candidates.append(PROJECT_ROOT / "config" / config_path.name)

    for candidate in candidates:
        if candidate.exists():
            return str(candidate)

    return str(config_path)


def build_output_name(args: argparse.Namespace, interrupted: bool = False) -> str:
    return simulation_mpc.build_output_name(
        args.robot_shape,
        args.maze_type,
        args.optimizer_type,
        interrupted=interrupted,
        extra_suffix=getattr(args, "output_suffix", None),
    )


def load_runtime_config(config_arg: str) -> dict:
    resolved_config_path = resolve_config_path(config_arg)
    with open(resolved_config_path, encoding="utf-8") as stream:
        config = yaml.safe_load(stream)
    if not isinstance(config, dict):
        raise ValueError(f"Expected a YAML mapping in {resolved_config_path}")
    return config


def apply_start_perturbation_options(config: Optional[dict], args: argparse.Namespace) -> dict:
    """Apply CLI start-pose and diagnostic overrides to the runtime config."""
    runtime_config = copy.deepcopy(config or {})
    use_debug = getattr(args, "use_debug", None)
    if use_debug is not None:
        for method in SUPPORTED_OPTIMIZER_TYPES:
            runtime_config.setdefault(method, {})["use_debug"] = use_debug
    device = getattr(args, "device", None)
    if device is not None:
        runtime_config.setdefault("psdf", {}).update(device=device, use_cuda_graph=device == "cuda")
    cli_keys = {
        "perturb_start": "enabled",
        "start_seed": "seed",
        "start_position_std": "position_std",
        "start_heading_std_deg": "heading_std_deg",
        "start_min_clearance": "min_clearance",
    }
    overrides = {
        key: getattr(args, argument)
        for argument, key in cli_keys.items()
        if getattr(args, argument, None) is not None
    }
    common = runtime_config.get("start_perturbation", {})
    if not isinstance(common, dict):
        raise ValueError("start_perturbation must be a mapping.")
    runtime_config["start_perturbation"] = resolve_start_perturbation({**common, **overrides})
    test_configs = runtime_config.get("test_configs", [])
    if isinstance(test_configs, dict):
        test_configs = [test_configs]
    for test_config in test_configs:
        if overrides:
            per_test = test_config.get("start_perturbation", {})
            if not isinstance(per_test, dict):
                raise ValueError("Per-test start_perturbation must be a mapping.")
            test_config["start_perturbation"] = {**per_test, **overrides}
    return runtime_config


def has_animation_data(test_sim: simulation_mpc) -> bool:
    if not hasattr(test_sim, "sim") or test_sim.sim is None:
        return False
    if not hasattr(test_sim.sim, "_robot") or test_sim.sim._robot is None:
        return False

    robot = test_sim.sim._robot
    if hasattr(robot, "_system_logger") and len(robot._system_logger._xs) > 0:
        return True

    return hasattr(robot, "_system") and robot._system is not None and hasattr(robot._system, "get_state")


def generate_animation_if_possible(
    test_sim: simulation_mpc,
    args: argparse.Namespace,
    interrupted: bool = False,
) -> None:
    if not args.generate_animation:
        return

    if not has_animation_data(test_sim):
        if interrupted:
            print("Interrupted before any trajectory state was available; skipping animation generation.")
        return

    animation_name = getattr(test_sim, "current_name", build_output_name(args, interrupted=interrupted))
    if interrupted and animation_name == getattr(test_sim, "current_name", None):
        animation_name += "_interrupted"
    animation_suffix = getattr(args, "animation_suffix", None)
    if animation_suffix:
        animation_name += f"_{animation_suffix}"

    print("Generating animation..." if not interrupted else "Generating interrupted-run animation...")
    test_sim.animate_world(
        test_sim.sim,
        animation_name=animation_name,
        maze_type=args.maze_type,
        frame_skip=args.frame_skip,
        method_name=args.optimizer_type,
        return_html=False,
    )


def is_interrupt_runtime_error(exc: RuntimeError, interrupt_requested: bool) -> bool:
    if not interrupt_requested:
        return False

    message = str(exc)
    return (
        "KeyboardInterrupt" in message
        or "NonIpopt_Exception_Thrown" in message
        or "KeyboardInterruptException" in message
    )


def cleanup_simulation(test_sim: simulation_mpc) -> None:
    if hasattr(test_sim, "robot") and test_sim.robot is not None:
        if hasattr(test_sim.robot, "_controller") and hasattr(test_sim.robot._controller, "_optimizer"):
            optimizer = test_sim.robot._controller._optimizer
            if hasattr(optimizer, "cleanup"):
                optimizer.cleanup()

    test_sim.sim = None
    test_sim.robot = None


def collect_optimizer_runtime_stats(test_sim: simulation_mpc) -> dict:
    if not hasattr(test_sim, "robot") or test_sim.robot is None:
        return {}

    controller = getattr(test_sim.robot, "_controller", None)
    optimizer = getattr(controller, "_optimizer", None)
    if optimizer is None or not hasattr(optimizer, "get_runtime_stats"):
        return {}

    try:
        runtime_stats = optimizer.get_runtime_stats()
    except Exception:
        return {}

    if not isinstance(runtime_stats, dict):
        return {}

    return dict(runtime_stats)


def attach_runtime_stats(result: Optional[dict], test_sim: simulation_mpc) -> Optional[dict]:
    if result is None:
        return None

    runtime_stats = collect_optimizer_runtime_stats(test_sim)
    if not runtime_stats:
        return result

    enriched_result = dict(result)
    enriched_result["optimizer_runtime_stats"] = runtime_stats
    if "safe_stop_count" in runtime_stats:
        enriched_result["safe_stop_count"] = int(runtime_stats["safe_stop_count"])
    if "backup_feasible_qp_success_count" in runtime_stats:
        enriched_result["backup_feasible_qp_success_count"] = int(
            runtime_stats["backup_feasible_qp_success_count"]
        )
    if "plant_input_apply_count" in runtime_stats:
        enriched_result["plant_input_apply_count"] = int(runtime_stats["plant_input_apply_count"])
    if "last_solve_mode" in runtime_stats:
        enriched_result["last_solve_mode"] = runtime_stats["last_solve_mode"]
    return enriched_result


def failed_trial_result(test_sim: simulation_mpc, exc: Exception) -> dict:
    # An output/plot error must not turn an already completed navigation into a failure.
    result = dict(test_sim.last_run_outcome or {})
    result.setdefault("status", "error")
    result.setdefault("failure_reason", f"{type(exc).__name__}: {exc}")
    result["error"] = f"{type(exc).__name__}: {exc}"
    print(f"Trial error: {result['error']}")
    return result


def finalize_interrupted_trial(
    test_sim: simulation_mpc,
    args: argparse.Namespace,
    failure_reason: str,
    collect_metrics: bool,
) -> dict:
    result = {
        "status": "interrupted",
        "failure_reason": failure_reason,
        "current_name": getattr(test_sim, "current_name", None),
        "output_root_dir": getattr(test_sim, "output_root_dir", ""),
    }
    result = attach_runtime_stats(result, test_sim)
    try:
        generate_animation_if_possible(test_sim, args, interrupted=True)
    except Exception as exc:
        if not collect_metrics:
            raise
        # An optional animation failure must not prevent saving the interruption.
        result["error"] = f"{type(exc).__name__}: {exc}"
        print(f"Interrupted-run output error: {exc}")
    return result


def run_single_test(
    args: argparse.Namespace,
    config: Optional[dict] = None,
    *,
    collect_metrics: bool = False,
) -> Optional[dict]:
    print("Running single test...")
    config = apply_start_perturbation_options(config, args)
    test_sim = simulation_mpc()
    test_sim.profile_heatmap_scales = test_sim._resolve_profile_heatmap_scales(
        (config or {}).get("defaults", {}),
        config or {},
    )
    interrupt_requested = False
    result = None
    previous_sigint_handler = signal.getsignal(signal.SIGINT)

    def handle_sigint(signum, frame):
        nonlocal interrupt_requested
        interrupt_requested = True
        raise KeyboardInterrupt

    signal.signal(signal.SIGINT, handle_sigint)

    try:
        test_sim.mpc_test(
            maze_type=args.maze_type,
            robot_shape=args.robot_shape,
            optimizer_type=args.optimizer_type,
            dynamics_type=args.dynamics_type,
            path_planner=args.path_planner,
            simulation_time=args.simulation_time,
            config=config,
        )

        generate_animation_if_possible(test_sim, args)

        if args.generate_plots:
            print("Generating plots...")
            test_sim.plot_world(
                test_sim.sim,
                snapshot_indexes=[],
                figure_name=test_sim.current_name.lower(),
                local_traj_indexes=[],
                maze_type=args.maze_type,
            )
            test_sim.plot_profiles(
                test_sim.sim,
                figure_name=test_sim.current_name.lower(),
                maze_type=args.maze_type,
            )

        print("Single test completed.")
        result = dict(test_sim.last_run_outcome or {})
        result["current_name"] = getattr(test_sim, "current_name", None)
        result["output_root_dir"] = getattr(test_sim, "output_root_dir", "")
        result = attach_runtime_stats(result, test_sim)
    except KeyboardInterrupt:
        interrupt_requested = True
        print("\nKeyboard interrupt received. Finalizing outputs from the partial run...")
        result = finalize_interrupted_trial(
            test_sim, args, "keyboard_interrupt", collect_metrics,
        )
    except RuntimeError as exc:
        interrupted = is_interrupt_runtime_error(exc, interrupt_requested)
        if collect_metrics and interrupt_requested:
            interrupted = True
        if not interrupted:
            if not collect_metrics:
                raise
            result = failed_trial_result(test_sim, exc)
        else:
            print("\nSIGINT interrupted the solver. Finalizing outputs from the partial run...")
            result = finalize_interrupted_trial(
                test_sim, args, str(exc), collect_metrics,
            )
    except Exception as exc:
        if not collect_metrics:
            raise
        result = failed_trial_result(test_sim, exc)
    finally:
        signal.signal(signal.SIGINT, previous_sigint_handler)
        try:
            if collect_metrics:
                result = dict(result or test_sim.last_run_outcome or {})
                result.setdefault("status", "error")
                result["current_name"] = getattr(test_sim, "current_name", None)
                result["output_root_dir"] = getattr(test_sim, "output_root_dir", "")
                result["initial_pose"] = getattr(test_sim, "initial_pose", None)
                result["start_perturbation"] = getattr(test_sim, "start_perturbation_info", None)
                result["successful_solver_steps"] = collect_successful_solver_steps(test_sim)
                system = getattr(getattr(test_sim, "robot", None), "_system", None)
                if system is not None:
                    result.setdefault("final_time", float(system._time))
                result = attach_runtime_stats(result, test_sim)
            benchmark_logging = config.get("benchmark_logging", {})
            if isinstance(benchmark_logging, dict) and benchmark_logging.get("enabled", False):
                from utils.benchmark_trace import save_raw_trial_trace

                result = dict(result or test_sim.last_run_outcome or {})
                result.setdefault("status", "error")
                result = attach_runtime_stats(result, test_sim)
                try:
                    result.update(save_raw_trial_trace(test_sim, result))
                except Exception as exc:
                    result["raw_trace_error"] = f"{type(exc).__name__}: {exc}"
                    print(f"Raw trace export failed: {result['raw_trace_error']}")
        finally:
            try:
                cleanup_simulation(test_sim)
            except Exception as exc:
                if not collect_metrics:
                    raise
                print(f"Warning: trial cleanup failed: {exc}")
                result["error"] = f"{result.get('error', '')} Cleanup: {exc}".strip()

    return result


def run_trial_batch(args: argparse.Namespace, config: Optional[dict] = None) -> List[Dict]:
    """Repeat each configuration with matched seeds and persist every trial."""

    config = apply_start_perturbation_options(config, args)
    trials = args.trials if args.trials is not None else config.get("trials", 1)
    if isinstance(trials, bool) or not isinstance(trials, int) or trials < 1:
        raise ValueError("trials must be a positive integer.")
    defaults = config.get("defaults", {})
    if args.single:
        test_configs = [{
            key: getattr(args, key) for key in (
                "maze_type", "robot_shape", "optimizer_type", "dynamics_type", "path_planner"
            )
        }]
    else:
        test_configs = config.get("test_configs", [])
        if isinstance(test_configs, dict):
            test_configs = [test_configs]
    if not test_configs:
        raise ValueError("No test configurations found; provide test_configs or --single.")

    configurations = []
    for index, test_config in enumerate(test_configs, 1):
        run_args = argparse.Namespace(**vars(args))
        for key, default in (
            ("maze_type", "maze_15"),
            ("robot_shape", "rectangle"),
            ("optimizer_type", DEFAULT_OPTIMIZER_TYPE),
            ("dynamics_type", "differential_drive"),
            ("path_planner", "astar"),
        ):
            setattr(run_args, key, test_config.get(key, default))
        run_args.optimizer_type = simulation_mpc._resolve_optimizer_variant(
            run_args.optimizer_type
        )
        if not args.single:
            run_args.simulation_time = test_config.get(
                "simulation_time", defaults.get("simulation_time", 60.0)
            )
            run_args.frame_skip = defaults.get("frame_skip", 5)
            run_args.generate_animation = (
                args.generate_animation and defaults.get("generate_animation", True)
            )
            run_args.generate_plots = (
                args.generate_plots and defaults.get("generate_plots", True)
            )
        start_settings = resolve_start_perturbation({
            **config["start_perturbation"], **test_config.get("start_perturbation", {}),
        })
        identity = {
            key: getattr(run_args, key) for key in (
                "maze_type", "robot_shape", "optimizer_type", "dynamics_type", "path_planner"
            )
        }
        identity["configuration_id"] = f"config{index:02d}"
        configurations.append((identity, run_args, start_settings))

    results_dir = args.results_dir or config.get("results_dir")
    if results_dir is None:
        output_root = Path(config.get("output_root_dir") or PROJECT_ROOT)
        results_dir = output_root / "data" / f"trials_{datetime.now():%Y%m%d_%H%M%S_%f}"
    results_dir = Path(results_dir)
    if not results_dir.is_absolute():
        results_dir = PROJECT_ROOT / results_dir
    recorder = TrialMetricsRecorder(results_dir)
    manifest = {
        "trials_per_configuration": trials, "config": config, "cli": vars(args),
        "computation_time": {
            "unit": "s",
            "scope": "optimizer-defined solver time",
            "successful_steps_only": True,
        },
        "configurations": [
            {**identity, "start_perturbation": settings}
            for identity, _, settings in configurations
        ],
    }
    with (results_dir / "run_manifest.yaml").open("w", encoding="utf-8") as manifest_file:
        yaml.safe_dump(manifest, manifest_file, sort_keys=False)
    print(f"Trial CSV directory: {results_dir}")

    batch_timestamp = f"{datetime.now():%Y%m%d_%H%M%S_%f}"
    rows = []
    for trial_number in range(1, trials + 1):
        for identity, base_args, base_settings in configurations:
            run_args = argparse.Namespace(**vars(base_args))
            # Videos share a controller folder across batches and trials.
            run_args.animation_suffix = (
                f"{batch_timestamp}_{identity['configuration_id']}_trial{trial_number:04d}"
            )
            settings = dict(base_settings)
            if settings["seed"] is not None:
                settings["seed"] += trial_number - 1
            run_args.start_seed = settings["seed"]
            run_config = copy.deepcopy(config)
            run_config["start_perturbation"] = settings
            # Isolate raw histories/figures, including repeated unperturbed runs.
            run_config["output_root_dir"] = str(
                results_dir / "runs" / identity["configuration_id"] / f"trial_{trial_number:04d}"
            )
            print(
                f"\n[Trials] {identity['maze_type']} / {identity['optimizer_type']} "
                f"trial {trial_number}/{trials}, seed={settings['seed']}"
            )
            result = run_single_test(run_args, run_config, collect_metrics=True) or {}
            row = recorder.record(identity, trial_number, settings, result)
            rows.append(row)
            print(
                f"[Trials] Saved: status={row['status']}, "
                f"successful solver steps={row['successful_solver_steps']}"
            )
            if row["status"] == "interrupted":
                print(f"Trial batch interrupted. Results saved in {results_dir}")
                return rows

    print(f"Trial outcomes: {recorder.trial_path}")
    print(f"Success rates and solver mean/p95 [s]: {recorder.summary_path}")
    return rows


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run NMPC tests")
    parser.add_argument(
        "--config",
        "-c",
        default=str(DEFAULT_CONFIG_PATH),
        help="Path to configuration file (default: config/config_benchmark.yaml)",
    )
    parser.add_argument(
        "--single",
        "-s",
        action="store_true",
        help="Select one scenario with CLI options and keep YAML controller and seed settings",
    )
    parser.add_argument(
        "--trials", type=int, default=None,
        help="Repeat every YAML configuration (or --single) N times and save trial/timing CSVs",
    )
    parser.add_argument(
        "--results-dir", default=None,
        help="Directory for trial CSVs and raw runs (default: data/trials_<timestamp>)",
    )
    parser.add_argument(
        "--maze-type", default="maze_15",
        choices=("maze_15", "oblique_maze_15", *CONNECTED_MAZES, "straight_corridor", "s_path", "parking"),
        help="Environment for --single",
    )
    parser.add_argument("--robot-shape", default="rectangle", choices=("rectangle", "pentagon", "triangle"), help="Footprint for --single")
    parser.add_argument(
        "--optimizer-type",
        choices=SUPPORTED_OPTIMIZER_TYPES,
        default=DEFAULT_OPTIMIZER_TYPE,
        help="Controller for --single (default: %(default)s)",
    )
    parser.add_argument("--dynamics-type", default="differential_drive", choices=("differential_drive",), help="Dynamics type")
    parser.add_argument("--path-planner", default="astar", choices=("astar", "hybrid_astar"), help="Path planner for --single (hybrid_astar requires rectangle)")
    parser.add_argument("--simulation-time", type=float, default=60.0, help="Simulation duration [s]")
    parser.add_argument("--frame-skip", type=int, default=5, help="Animation frame skip")
    parser.add_argument(
        "--device", choices=("cpu", "cuda"), default=None,
        help="Override the PSDF query backend. CUDA also enables graph replay.",
    )
    # ROS Noetic's Python 3.8 predates argparse.BooleanOptionalAction.
    for option, description in (
        ("use-debug", "Record controller diagnostics and signed-distance profiles"),
        ("perturb-start", "Enable Gaussian start-pose perturbation"),
    ):
        group = parser.add_mutually_exclusive_group()
        group.add_argument(f"--{option}", action="store_true", default=None, help=description)
        group.add_argument(f"--no-{option}", dest=option.replace("-", "_"), action="store_false")
    parser.add_argument(
        "--start-seed", type=int, default=None,
        help="Nonnegative trial seed; reuse across optimizers, change between trials (default from YAML)",
    )
    parser.add_argument(
        "--start-position-std", type=float, default=None,
        help="Independent x/y Gaussian standard deviation [m] (bounded at 3 sigma by default)",
    )
    parser.add_argument(
        "--start-heading-std-deg", type=float, default=None,
        help="Heading Gaussian standard deviation [degrees]",
    )
    parser.add_argument(
        "--start-min-clearance", type=float, default=None,
        help="Minimum initial footprint clearance [m] (default: 0.01); unsafe samples are resampled",
    )
    parser.add_argument(
        "--no-animation",
        dest="generate_animation",
        action="store_false",
        help="Disable animation generation in --single mode",
    )
    parser.add_argument(
        "--no-plots",
        dest="generate_plots",
        action="store_false",
        help="Disable plot generation in --single mode",
    )
    parser.set_defaults(
        generate_animation=True,
        generate_plots=True,
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()
    config = load_runtime_config(args.config)

    rows = run_trial_batch(args, config=config)
    if any(row["status"] == "interrupted" for row in rows):
        raise SystemExit(130)
    if any(row["status"] == "error" or row["error"] or row["raw_trace_error"] for row in rows):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
