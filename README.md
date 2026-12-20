# GPU-Accelerated Polygonal Signed Distance Functions for Real-Time Collision Avoidance

This repository contains the experimental code for the paper, covering planar navigation, Scout Mini navigation in Gazebo, and autonomous parking in CARLA.

## Setup

Use Ubuntu 20.04 and Python 3.10 with [acados](https://docs.acados.org/installation/) and its [Python interface](https://docs.acados.org/python_interface/index.html).

**Recommended for GPU runs** — [CUDA Toolkit 11.8](https://developer.nvidia.com/cuda-11-8-0-download-archive) and [PyTorch 2.4.1 (cu118)](https://docs.pytorch.org/get-started/previous-versions/#v241).

```bash
export ACADOS_SOURCE_DIR="$HOME/acados"
export LD_LIBRARY_PATH="$ACADOS_SOURCE_DIR/lib:${LD_LIBRARY_PATH:-}"
python -m pip install torch==2.4.1 --index-url https://download.pytorch.org/whl/cu118
python -m pip install -r requirements.txt
```

## 1. Planar Navigation

![PSDF-MPC trajectories in Maze-50, Maze-15, and Oblique-Maze-15](psdf_mpc/assets/figures/maze.png)

Run PSDF-MPC on the [default maps](psdf_mpc/config/config_benchmark.yaml) (`maze_15` and `oblique_maze_15`) or use `--single` to choose a configuration.

```bash
# Default maps
python psdf_mpc/test_nmpc.py --device cuda

# Oblique-Maze-15 with a pentagonal footprint
python psdf_mpc/test_nmpc.py --single --device cuda \
  --optimizer-type psdf --maze-type oblique_maze_15 --robot-shape pentagon
```

| Option | Choices |
| --- | --- |
| `--optimizer-type` | `psdf`, `gjk`, `obca`, `dcbf` |
| `--maze-type` | `maze_15`, `maze_50`, `oblique_maze_15`, `oblique_maze_50`, `straight_corridor`, `s_path`, `parking` |
| `--robot-shape` | `rectangle`, `triangle`, `pentagon` |

With `--device cpu`, PSDF uses the [native CPU extension](psdf_mpc/benchmarks/psdf_cpu/README.md) when available and falls back to PyTorch. For GJK-EPA, [build the required Muli extension](psdf_mpc/benchmarks/gjk_muli/README.md).

## 2. ROS Simulation

### External dependencies

On Ubuntu 20.04, run `rosdep update --rosdistro=noetic` once for ROS Noetic. Then install the [ROS dependencies](psdf_ros/package.xml) from the repository root.

```bash
rosdep install --from-paths psdf_ros --ignore-src --rosdistro=noetic --skip-keys="laser_line_extraction scout_gazebo_sim" -y
```

| Experiment | Additional packages |
| --- | --- |
| Both simulators | [laser_line_extraction](https://github.com/kam3k/laser_line_extraction) |
| Scout Mini in Gazebo | [scout_description, scout_control, scout_gazebo_sim](https://github.com/agilexrobotics/ugv_gazebo_sim/tree/master/scout) |
| Scout Mini with RDA | [RDA-planner](https://github.com/hanruihua/RDA-planner), [rda_ros](https://github.com/hanruihua/rda_ros) |
| CARLA parking | [CARLA 0.9.15](https://github.com/carla-simulator/carla/releases/tag/0.9.15), [Python API](https://pypi.org/project/carla/0.9.15/), [carla_ros_bridge, carla_spawn_objects](https://github.com/carla-simulator/ros-bridge) |
| [CARLA global planner](psdf_ros/launch/carla/carla_navigation.launch) | `hybrid_a_star/HybridAstarGlobalPlanner` |

### Scout Mini Navigation in Gazebo

![Scout Mini navigating two corridors and a cluttered obstacle field](psdf_ros/assets/figures/narrow_corridor.png)

Start Gazebo in the first terminal.

```bash
roslaunch psdf_ros scout_gazebo.launch
```

Once the Scout spawns, run one of the following commands in a second terminal. For manual navigation, choose `psdf` (default), `psdf_cpu`, `gjk_epa_cpu`, `teb`, or `rda`.

```bash
# Manual navigation
roslaunch psdf_ros experiment_navigation.launch planner:=psdf

# Full comparison
roslaunch psdf_ros experiment_navigation.launch autorun:=true

# One PSDF trial per segment
roslaunch psdf_ros experiment_navigation.launch autorun:=true 'planners:=[psdf]' trials:=1

# One trial per segment and MPC backend
roslaunch psdf_ros experiment_navigation.launch autorun:=true \
  'planners:=[psdf, psdf_cpu, gjk_epa_cpu]' trials:=1
```

Automated runs save results in `psdf_ros/experiments/<session>/summary.csv`.

### Autonomous Parking in CARLA

![Autonomous parking in CARLA with vehicle views and obstacle maps](psdf_ros/assets/figures/autonomous_parking.png)

Run each command in a separate terminal, in order.

```bash
./CarlaUE4.sh  # From the CARLA installation directory
```

```bash
roslaunch psdf_ros carla_simulation.launch
```

```bash
roslaunch psdf_ros carla_navigation.launch
```

In RViz, use **2D Nav Goal** in the `map` frame to set the parking position and heading.
