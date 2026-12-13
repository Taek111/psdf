# PSDF-MPC for polygonal collision avoidance

Anonymous supplementary code for RA-L review. The two experiments use the same
polygonal signed distance function (PSDF) to compute obstacle clearance and its
gradient with respect to robot pose.

| Experiment | What to run | What to inspect |
| --- | --- | --- |
| 1. Planar navigation | [test_nmpc.py](psdf_mpc/test_nmpc.py) | Trajectories, goal outcomes and solver timings on Maze and Oblique Maze |
| 2. Scout Mini navigation | [experiment_autorun.launch](psdf_ros/launch/experiment_autorun.launch) | Navigation through three successive corridor sections with simulated LiDAR, ROS 1 and Gazebo |

For a standalone example, follow the shared setup and Experiment 1. Experiment 2
adds the ROS navigation stack. The [optional parking example](#optional-carla-parking)
uses the same ROS package with Ackermann dynamics.

## Shared setup

The reference environment uses Ubuntu 20.04, Python 3.10, PyTorch 2.4.1,
CasADi 3.7.0 and acados revision `ca2ff5047`. A CPU is sufficient for PSDF.
For GPU queries, choose a [PyTorch build](https://docs.pytorch.org/get-started/previous-versions/)
compatible with the NVIDIA driver and CUDA environment.

Start in the extracted repository or checkout. Use a Python environment that
can also import ROS if running Experiment 2.

```bash
export PSDF_ROOT="$PWD"
python -m pip install -r requirements.txt
python -m pip install torch==2.4.1  # skip if a compatible build is installed
```

Build [acados](https://docs.acados.org/installation/) with its shared libraries
and install the [Python interface](https://docs.acados.org/python_interface/index.html)
in the active environment. Solver generation needs a C compiler, Make and the
`t_renderer` executable in the acados `bin/` directory. Set the following
variables in every terminal, adjusting the first path to the acados checkout.

```bash
export ACADOS_SOURCE_DIR="$HOME/acados"
export LD_LIBRARY_PATH="$ACADOS_SOURCE_DIR/lib:${LD_LIBRARY_PATH:-}"
python -c 'import acados_template, casadi, torch; print(torch.__version__, torch.cuda.is_available())'
```

Both packages carry the same [PSDF](psdf_mpc/models/psdf.py),
[wrapper](psdf_mpc/models/psdf_wrapper.py) and [CasADi interface](psdf_mpc/control/analytic_psdf_casadi.py)
so the ROS package can be built separately. For a batch of `B` poses `(x, y, yaw)`,
the wrapper returns distances of shape `(B,)` and analytical gradients of shape
`(B, 3)`. The interface passes seven values per stage to acados, consisting of
the nominal pose, distance and gradient. The solver runs on the CPU for both
query devices.

From the repository root, check source parity, signed distances, numerical
gradients, empty obstacle updates and CUDA graph replay when available.
This check requires PyTorch, NumPy and CasADi and runs without a ROS master.

```bash
python -m unittest discover -s tests -v
```

## Experiment 1. Planar maze navigation

```bash
cd "$PSDF_ROOT/psdf_mpc"
python test_nmpc.py
```

The [default YAML](psdf_mpc/config/config_benchmark.yaml) runs one CPU trial
on each map with seed 0. A rectangular differential-drive robot
(0.150 m × 0.080 m) follows an A* path with line-of-sight shortcuts.
Each trial starts from a perturbed pose and plans from that pose. The simulator
uses a 0.1 s time step, a 60 s limit and a 0.02 m L1 goal-position tolerance.

### View a trajectory

```bash
python test_nmpc.py --single --maze-type maze --use-debug --frame-skip 1
```

This writes an MP4 under `animations/psdf/` and trajectory and profile plots
under the trial's `figures/` directory. Video export requires FFmpeg with
`libx264` on `PATH`. Use `--no-animation` to save plots alone, or add
`--no-plots` to skip figures as well. Set `MPLBACKEND=Agg` on a headless system.
The `--use-debug` flag records the distance samples used by the clearance plot.

### Repeat trials and compare controllers

```bash
# Both maps, seeds 0 through 4, GPU queries with CUDA graph replay
python test_nmpc.py --device cuda --trials 5 --start-seed 0

# One map, matching seeds across all four controllers
for method in psdf gjk obca dcbf; do
  python test_nmpc.py --single --maze-type oblique_maze --optimizer-type "$method" \
    --trials 5 --start-seed 0 --no-animation --no-plots
done
```

`--single` selects one configuration. Without it, edit `test_configs` in the
YAML to choose maps and methods. The initial perturbations have standard
deviations of 0.05 m in each position coordinate and 0.10 rad in yaw, with
a three-standard-deviation bound and at least 0.010 m initial clearance.
Use `--no-perturb-start` for the nominal pose.

Each invocation creates `data/trials_<timestamp>/`. Use `--results-dir` to
select a fresh directory relative to `psdf_mpc/` or an absolute path.

| Output | Contents |
| --- | --- |
| `run_manifest.yaml` | Effective configuration and command-line options |
| `trial_results.csv` | Seed, initial pose, outcome, reason, final time and distance to goal |
| `summary.csv` | Goal success rate and mean and 95th-percentile solver times in seconds |
| `computation_times_*.csv` | Individual successful solver steps by configuration |
| `runs/configXX/trial_XXXX/data/` | Pose and control traces, geometry and sampling metadata |

Success records goal attainment. Separate collision checks would be needed
to report collision-free success. The timing columns use each optimizer's
internal solve boundary. For PSDF and GJK they measure the acados solve and
exclude distance queries, planning and code generation.

## Experiment 2. Scout Mini navigation in Gazebo

The robot travels through a broad corridor, a narrow corridor and a cluttered
obstacle field. The three insets show the two passage widths and the final
obstacle layout.

![Scout corridor sections and obstacle layout](psdf_ros/assets/figures/narrow_corridor.png)

### ROS prerequisites and build

Use [ROS Noetic](https://wiki.ros.org/noetic/Installation/Ubuntu), Gazebo
Classic and a catkin workspace. Install or add compatible versions of the
following packages before building.

- The [Scout simulation packages](https://github.com/agilexrobotics/ugv_gazebo_sim)
  must provide `scout_gazebo_sim/launch/spawn_scout_mini.launch` with `x`, `y`,
  `z`, `yaw` and `robot_namespace` arguments. The model must publish
  `/velodyne_points` and world-frame `/odom` and accept `/cmd_vel`.
  The Velodyne model may require `velodyne_gazebo_plugins`.
- `laser_line_extraction` must provide `line_extraction_node` and the
  `LineSegment` and `LineSegmentList` messages. `pointcloud_to_laserscan`
  converts the point cloud to a scan. The remaining navigation dependencies
  are listed in [package.xml](psdf_ros/package.xml).

In the shell where `PSDF_ROOT` was set, link the ROS package into a fresh
workspace. Use the same Python interpreter throughout. If rosdep has never
been initialized on the machine, run `sudo rosdep init` once.

```bash
source /opt/ros/noetic/setup.bash
mkdir -p "$HOME/psdf_ws/src"
ln -s "$PSDF_ROOT/psdf_ros" "$HOME/psdf_ws/src/psdf_ros"
cd "$HOME/psdf_ws"
rosdep update --rosdistro=noetic --include-eol-distros
rosdep install --from-paths src --ignore-src --rosdistro=noetic -y
python -c 'import rospy, tf2_ros, catkin_pkg, em, netifaces, rospkg, torch, acados_template'
catkin_make -DPYTHON_EXECUTABLE="$(command -v python)"
source devel/setup.bash
```

For Conda, make the ROS Python modules visible to the active interpreter.
Install `netifaces`, `rospkg`, `catkin_pkg` and `empy==3.3.4` in that environment
if missing. Use the Ubuntu CMake 3.x executable for Noetic. For an interpreter
using `site-packages`, append `-DSETUPTOOLS_DEB_LAYOUT=OFF` to `catkin_make`
when building the install target.

Source `~/psdf_ws/devel/setup.bash` in every run terminal. The
`psdf_ros/PSDFLocalPlanner` plugin calls the `/psdf_mpc` service. The Python
node selects CUDA when available. Add `device: cpu` to the
[Scout planner YAML](psdf_ros/config/scout/psdf_local_planner.yaml) to force CPU queries.

An optional stationary optimizer check builds acados solvers for both
footprints, updates and clears obstacle edges, and checks their control outputs.
It requires the sourced workspace and runs without either simulator.

```bash
python "$PSDF_ROOT/tests/check_ros_optimizer.py" -v
```

### Automated trials

Start with the manual simulator and navigation launches stopped. This command
starts Gazebo, uses Gazebo odometry for localization and runs one PSDF trial
per segment without RViz.

```bash
roslaunch psdf_ros experiment_autorun.launch trials:=1 use_amcl:=false use_rviz:=false \
  output_dir:="$HOME/psdf_results"
```

The [task file](psdf_ros/config/scout/experiment_tasks.yaml) defines A → B,
B → C and C → D. Each trial resets the robot and starts a fresh controller.
The default Gaussian start perturbations have standard deviations of 0.02 m,
0.02 m and 0.05 rad. Pass `initial_pose_stddev:="[0.0, 0.0, 0.0]"` for fixed
starts. `trials:=0` uses the counts in the task file. For scan-based
localization use `use_amcl:=true`, the launch default. AMCL must settle within
the configured pose tolerances before the goal is dispatched.

Inspect the timestamped directory in `~/psdf_results/` for `experiment.yaml`,
`planner_configs/`, `events.jsonl`, `trials.csv`, `solver_calls.csv` and
`summary.csv`. The PSDF timing topic measures the whole `PSDFOptimizer.solve`
call. After the completion message, stop the launch with Ctrl+C.

### Manual trial and optional baselines

Start the simulator in one terminal and navigation in another.

```bash
# Terminal 1
roslaunch psdf_ros scout_gazebo.launch
```

```bash
# Terminal 2
roslaunch psdf_ros test_psdf.launch spawn_point:=A
```

Wait for `Scout reset complete`, then select a goal with **2D Nav Goal**
in RViz. Choose `A`, `B`, `C` or `D`, or pass
`spawn_point:=custom x:=0.0 y:=0.0 z:=0.01 yaw:=0.0`. Use
`respawn_robot:=false` to retain the current pose. If the simulator already
broadcasts the odometry transform, set `publish_odom_tf:=false`.

Keep Gazebo running, stop the current planner, and choose one alternative.

```bash
roslaunch psdf_ros test_teb.launch spawn_point:=A
roslaunch psdf_ros test_rda.launch spawn_point:=A
```

Both baselines require `costmap_converter`. [TEB](https://github.com/rst-tu-dortmund/teb_local_planner)
supports manual use. Automated TEB trials require a version publishing
`diagnostic_msgs/DiagnosticArray` on `/experiment/solver_stats` with planner
name `teb`, the run ID in `hardware_id`, `duration_sec` and
`success_scope=computeVelocityCommands`. The RDA adapter expects
[`rda_ros`](https://github.com/hanruihua/rda_ros) with `src/rda_core.py`,
[RDA-planner](https://github.com/hanruihua/RDA-planner) and `pathos`.
After installing compatible versions, set `planners: [psdf, teb, rda]` in the
task file to include them in automated comparisons.

## Optional CARLA parking

![Parking lot, vehicle views and local obstacle maps](psdf_ros/assets/figures/autonomous_parking.png)

This example requires a matching [CARLA server and Python API](https://carla.readthedocs.io/en/latest/start_quickstart/),
the [ROS 1 bridge](https://carla.readthedocs.io/projects/ros-bridge/en/latest/ros_installation_ros1/),
`carla_spawn_objects`, `carla_msgs`, `ackermann_msgs` and an external
`hybrid_a_star/HybridAstarGlobalPlanner` plugin. The custom global planner is
not bundled. The map is `Town04_Opt` with map-layer support, the server is
`localhost:2000` and the role is `ego_vehicle`. The launch files resolve the
[vehicle configuration](psdf_ros/config/carla) inside the ROS package.

Run the following commands in order in three separate terminals.

```bash
# Terminal 1, in the CARLA installation directory
./CarlaUE4.sh

# Terminal 2
roslaunch psdf_ros carla_simulation.launch

# Terminal 3
roslaunch psdf_ros carla_navigation.launch
```

Use **2D Nav Goal** in the RViz `map` frame to choose a parking goal.
Start with a clean CARLA world before repeating a run.
