# GPU-Accelerated Polygonal Signed Distance Functions for Real-Time Collision Avoidance

This repository provides the code for the planar maze and Gazebo navigation experiments reported in the paper.

## Setup

Use Ubuntu 20.04, Python 3.10 and [PyTorch 2.4.1](https://docs.pytorch.org/get-started/previous-versions/) with CUDA support.
Install [acados](https://docs.acados.org/installation/) (revision `ca2ff5047`) and its [Python interface](https://docs.acados.org/python_interface/index.html).
From the repository root, set the path to your acados installation and install the remaining dependencies.

```bash
export ACADOS_SOURCE_DIR="$HOME/acados"
export LD_LIBRARY_PATH="$ACADOS_SOURCE_DIR/lib:${LD_LIBRARY_PATH:-}"
python -m pip install -r requirements.txt
```

## 1. Planar maze navigation

Run PSDF-MPC once on each map, **Maze** and **Oblique Maze**.

```bash
python psdf_mpc/test_nmpc.py --device cuda
```

Use `--device cpu` for CPU queries or `--trials N` to repeat each [scenario](psdf_mpc/config/config_benchmark.yaml).
Results are saved in `psdf_mpc/data/trials_<timestamp>/summary.csv`.

## 2. Scout Mini navigation in Gazebo

Install ROS Noetic, Gazebo Classic, the [Scout Mini simulation packages](https://github.com/agilexrobotics/ugv_gazebo_sim) and `laser_line_extraction`.
Build and launch from the repository root using the same Python environment with ROS available.

```bash
source /opt/ros/noetic/setup.bash
mkdir -p ~/psdf_ws/src
ln -s "$PWD/psdf_ros" ~/psdf_ws/src/psdf_ros
cd ~/psdf_ws
rosdep install --from-paths src --ignore-src --rosdistro=noetic -y
catkin_make -DPYTHON_EXECUTABLE="$(command -v python)"
source devel/setup.bash
roslaunch psdf_ros experiment_autorun.launch trials:=1 use_amcl:=false
```

This runs one trial on each [route](psdf_ros/config/scout/experiment_tasks.yaml) (A → B, B → C and C → D) using Gazebo odometry.
Results are saved in `psdf_ros/experiments/<session>/summary.csv`.
