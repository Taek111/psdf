# GPU-Accelerated Polygonal Signed Distance Functions for Real-Time Collision Avoidance

This repository contains the experimental code for the paper, covering planar navigation, Scout Mini navigation in Gazebo, and autonomous parking in CARLA.

## Setup

Use Ubuntu 20.04, Python 3.10 and [PyTorch 2.4.1](https://docs.pytorch.org/get-started/previous-versions/) with CUDA support.
Install [acados](https://docs.acados.org/installation/) (revision `ca2ff5047`) and its [Python interface](https://docs.acados.org/python_interface/index.html).
From the repository root, adjust the acados path and install the remaining dependencies.

```bash
export ACADOS_SOURCE_DIR="$HOME/acados"
export LD_LIBRARY_PATH="$ACADOS_SOURCE_DIR/lib:${LD_LIBRARY_PATH:-}"
python -m pip install -r requirements.txt
```

## 1. Planar Navigation

![PSDF-MPC trajectories in (a) Maze and (b) Oblique Maze](psdf_mpc/assets/figures/maze.png)

Run PSDF-MPC on both [maps](psdf_mpc/config/config_benchmark.yaml), or use `--single` to select one configuration.

```bash
python psdf_mpc/test_nmpc.py --device cuda

python psdf_mpc/test_nmpc.py --single --device cuda \
  --optimizer-type psdf --maze-type oblique_maze --robot-shape rectangle
```

| Setting | Option for `--single` | Choices |
| --- | --- | --- |
| Controller | `--optimizer-type` | `psdf`, `gjk`, `obca`, `dcbf` |
| Map | `--maze-type` | `maze`, `oblique_maze`, `straight_corridor`, `s_path`, `parking` |
| Footprint | `--robot-shape` | `rectangle`, `triangle`, `pentagon` |

Single-run video export requires FFmpeg. Results are saved in `psdf_mpc/data/trials_<timestamp>/summary.csv`.

## 2. ROS Simulation

Install ROS Noetic and `laser_line_extraction`. Add the simulator dependencies listed below, then build from the repository root.

```bash
source /opt/ros/noetic/setup.bash
mkdir -p ~/psdf_ws/src
ln -s "$PWD/psdf_ros" ~/psdf_ws/src/psdf_ros
cd ~/psdf_ws
rosdep install --from-paths src --ignore-src --rosdistro=noetic --skip-keys=scout_gazebo_sim -y
catkin_make -DPYTHON_EXECUTABLE="$(command -v python)"
```

Run `source ~/psdf_ws/devel/setup.bash` in each ROS terminal.

### Scout Mini Navigation in Gazebo

![Scout Mini navigating two corridors and a cluttered obstacle field](psdf_ros/assets/figures/narrow_corridor.png)

Install Gazebo Classic and the [Scout Mini simulation packages](https://github.com/agilexrobotics/ugv_gazebo_sim) with `spawn_scout_mini.launch`. Start Gazebo first. Once the Scout has spawned, start navigation in a second terminal.

```bash
# Terminal 1
roslaunch psdf_ros scout_gazebo.launch

# Terminal 2 — choose one local planner
roslaunch psdf_ros experiment_navigation.launch planner:=psdf  # default
roslaunch psdf_ros experiment_navigation.launch planner:=teb
roslaunch psdf_ros experiment_navigation.launch planner:=rda
```

Select a goal with **2D Nav Goal** in RViz. To switch planners, stop navigation with Ctrl+C in Terminal 2 and keep Gazebo running.

**Automated trials** use the `planners` list in [experiment_tasks.yaml](psdf_ros/config/scout/experiment_tasks.yaml). The default is `[psdf]`. To compare all three, set `planners: [psdf, teb, rda]` and run this in Terminal 2 after stopping manual navigation.

```bash
roslaunch psdf_ros experiment_navigation.launch autorun:=true
```

TEB and RDA require their respective packages and `costmap_converter`. Automated TEB trials also require solver timing instrumentation.
Results are saved in `psdf_ros/experiments/<session>/summary.csv`.

### Autonomous Parking in CARLA

![Autonomous parking in CARLA with vehicle views and obstacle maps](psdf_ros/assets/figures/autonomous_parking.png)

Use a matching CARLA server and Python API with `Town04_Opt`, the [ROS 1 bridge](https://carla.readthedocs.io/projects/ros-bridge/en/latest/ros_installation_ros1/), `ackermann_msgs` and the external `hybrid_a_star/HybridAstarGlobalPlanner` plugin.

In separate terminals, start the server, launch the simulation, then start navigation.

```bash
./CarlaUE4.sh  # From the CARLA installation directory
roslaunch psdf_ros carla_simulation.launch
roslaunch psdf_ros carla_navigation.launch
```

In RViz, use **2D Nav Goal** in the `map` frame to set the parking position and heading.
