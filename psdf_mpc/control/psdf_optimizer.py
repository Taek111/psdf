import datetime
from itertools import islice
import casadi as ca
import numpy as np
from acados_template import AcadosOcp, AcadosOcpSolver, AcadosModel
from acados_template.utils import ACADOS_INFTY
import time
import os
import json
import hashlib
import sys
from control import DEFAULT_Q_DIAG, DEFAULT_R_DIAG, DEFAULT_TERMINAL_WEIGHT
from models.dd_dynamics import DifferentialDriveDynamics
from utils.acados_codegen import AcadosCodegenMixin


class PSDFOptimizerParam:
    def __init__(self):
        self.horizon = 15
        self.trust_region_stages = 5  # number of future nodes with a pose box and tightening
        self.mat_Q = np.diag(DEFAULT_Q_DIAG)
        self.mat_R = np.diag(DEFAULT_R_DIAG)
        self.terminal_weight = DEFAULT_TERMINAL_WEIGHT

        self.tf = 0.1 * self.horizon
        self.qp_solver = 'PARTIAL_CONDENSING_HPIPM'
        self.hessian_approx = 'GAUSS_NEWTON'
        self.integrator_type = 'ERK'
        self.nlp_solver_type = 'SQP_RTI'
        self.qp_solver_iter_max = 50
        self.nlp_solver_max_iter = 20
        self.tol = 1e-4

        # Input constraints
        self.vmin, self.vmax = -0.6, 0.6
        self.omegamin, self.omegamax = -1.0, 1.0

        # Safety distance parameter
        self.d_safe = 0.0005  # minimum safe distance to obstacles [m]

        # Soft-constraint parameters
        # If `use_soft_constraint` is True, the obstacle avoidance constraint will be softened
        # by introducing a non-negative slack variable that is penalised in the cost function
        # with quadratic weight `slack_weight`.
        self.use_soft_constraint = False
        self.slack_weight = 1e16

        # Obstacle detection parameters
        self.detection_window_width = 4.0   # local window width [m]
        self.detection_window_height = 4.0  # local window height [m]
        self.detection_safety_margin = 0.05 # safety margin for obstacle caps [m]
        self.detection_frequency = 10.0     # obstacle detection frequency [Hz]

        self.E_max = 100  # edges per obstacle
        self.K_max = 20   # obstacle clusters
        self.device = "auto"  # Prefer CUDA when available.
        self.backend = "auto"  # Native CUDA or CPU queries with a PyTorch fallback.
        self.use_cuda_graph = None  # Auto-enable for fixed CUDA horizons. False opts out.
        self.static_obstacles = False  # Simulation may reuse the initial scene.
        self.use_persistent_cuda = True  # Only eligible fixed CUDA scenes use this.
        self.use_debug = True

        # Reuse code only within this optimizer's temporary workspace.
        # Cleanup removes it; separate experiments never share build artifacts.
        self.reuse_acados_codegen = True


class PSDFOptimizer(AcadosCodegenMixin):
    _codegen_name = "psdf"
    _stop_on_solver_failure = True

    def __init__(self, variables=None, costs=None, dynamics_opt=None):
        self.ocp = None
        self.solver = None
        self.solver_times = []
        self.state = None
        self.reference_trajectory = None
        self.N = None
        self.nx = None
        self.nu = None
        self.variables = {}
        self.costs = {} if costs is None else costs
        self.dynamics_opt = dynamics_opt
        self.psdf_wrapper = None
        self._is_initialized = False
        self._can_shift_solution = False
        self._persistent = None
        self._deferred_reference = None

        # Local window obstacle detector
        self.obstacle_detector = None

    @property
    def use_debug(self):
        return bool(getattr(getattr(self, "param", None), "use_debug", True))

    @property
    def _has_obstacles(self):
        return self.psdf_wrapper.active_clusters > 0

    def cleanup(self, purge_codegen=False):
        """Release the solver and its temporary build, then reset state.

        The legacy purge_codegen argument is accepted for compatibility;
        temporary build artifacts are now always removed.
        """
        self._close_persistent()
        self._deferred_reference = None
        self.ocp = None
        self.solver = None
        self._cleanup_codegen_workspace()
        self.solver_times = []
        self.psdf_wrapper = None
        self.ped_model = None
        self._is_initialized = False
        self._can_shift_solution = False

    def __del__(self):
        """Destructor to ensure cleanup"""
        self.cleanup()

    def reset(self):
        """Reset optimizer state for new test"""
        self.cleanup()

    def set_state(self, state):
        self.state = state

    def set_reference_trajectory(self, reference_trajectory):
        """Set the reference trajectory for the optimizer"""
        self.reference_trajectory = reference_trajectory
        if self.solver is not None and reference_trajectory is not None:
            # Set stage costs
            for i in range(self.N):
                yref = np.zeros(self.nx + self.nu)
                yref[:self.nx] = reference_trajectory[i, :]
                self.solver.set(i, "yref", yref)

            # Set terminal cost
            yref_e = reference_trajectory[-1, :]
            self.solver.set(self.N, "yref", yref_e)

    def create_model(self, param):
        """Build the differential-drive model for acados."""
        nx = 3  # x, y, theta
        nu = 2  # v, omega

        x = ca.MX.sym('x', nx)
        xdot = ca.MX.sym('xdot', nx)
        u = ca.MX.sym('u', nu)

        f_expl = ca.vertcat(
            u[0] * ca.cos(x[2]),
            u[0] * ca.sin(x[2]),
            u[1],
        )

        model = AcadosModel()
        model.f_expl_expr = f_expl
        model.x = x
        model.xdot = xdot
        model.u = u
        model.name = 'differential_drive_psdf'

        return model

    def setup_ocp(self, param, reference_trajectory):
        self.ocp = AcadosOcp()
        model = self.create_model(param)
        self.ocp.model = model

        nx = model.x.size()[0]
        nu = model.u.size()[0]
        N = param.horizon
        self.N = N
        self.nx = nx
        self.nu = nu
        self.ocp.dims.N = N

        self.ocp.cost.cost_type = 'LINEAR_LS'
        self.ocp.cost.cost_type_e = 'LINEAR_LS'

        Q = param.mat_Q
        R = param.mat_R
        self.ocp.cost.W = np.block([[Q, np.zeros((nx, nu))],
                                   [np.zeros((nu, nx)), R]])
        self.ocp.cost.W_e = Q * param.terminal_weight

        self.ocp.cost.Vx = np.zeros((nx + nu, nx))
        self.ocp.cost.Vx[:nx, :nx] = np.eye(nx)
        self.ocp.cost.Vu = np.zeros((nx + nu, nu))
        self.ocp.cost.Vu[nx:, :] = np.eye(nu)
        self.ocp.cost.Vx_e = np.eye(nx)

        yref_init = np.zeros((nx + nu,))
        if reference_trajectory.size > 0:
            yref_init[:nx] = reference_trajectory[0, :]
        self.ocp.cost.yref = yref_init
        self.ocp.cost.yref_e = reference_trajectory[-1, :]

        self.ocp.constraints.lbu = np.array([param.vmin, param.omegamin])
        self.ocp.constraints.ubu = np.array([param.vmax, param.omegamax])
        self.ocp.constraints.idxbu = np.array([0, 1])

        if self.state is not None:
            self.ocp.constraints.x0 = self.state._x
        else:
            self.ocp.constraints.x0 = np.zeros(nx)

        # Inscribed position box and yaw interval for the SQP pose increments.
        dt = param.tf / N
        self.rho_p = max(abs(param.vmin), abs(param.vmax)) * dt
        self.rho_theta = max(abs(param.omegamin), abs(param.omegamax)) * dt
        xy_half_width = self.rho_p / np.sqrt(2.0)
        self.pose_half_width = np.array([xy_half_width, xy_half_width, self.rho_theta])
        if not isinstance(param.trust_region_stages, (int, np.integer)) or param.trust_region_stages < 0:
            raise ValueError("trust_region_stages must be a nonnegative integer")
        self.last_trust_stage = min(param.trust_region_stages, N)
        self.ocp.constraints.idxbx = np.arange(nx)
        self.ocp.constraints.idxbx_e = np.arange(nx)
        initial_half_width = self.pose_half_width
        if self.last_trust_stage < N:
            # Mask the tail; solve_nlp sets finite bounds on the leading stages.
            initial_half_width = np.full(nx, ACADOS_INFTY)
        self.ocp.constraints.lbx = -initial_half_width
        self.ocp.constraints.ubx = initial_half_width.copy()
        self.ocp.constraints.lbx_e = -initial_half_width
        self.ocp.constraints.ubx_e = initial_half_width.copy()

        # Set options
        self.ocp.solver_options.qp_solver = param.qp_solver
        self.ocp.solver_options.hessian_approx = param.hessian_approx
        self.ocp.solver_options.integrator_type = param.integrator_type
        if param.integrator_type == "ERK":
            # Classical RK4, matching the plant and the CC discrete pose map.
            self.ocp.solver_options.sim_method_num_stages = 4
            self.ocp.solver_options.sim_method_num_steps = 1
        self.ocp.solver_options.nlp_solver_type = param.nlp_solver_type
        self.ocp.solver_options.qp_solver_iter_max = param.qp_solver_iter_max
        self.ocp.solver_options.nlp_solver_max_iter = param.nlp_solver_max_iter
        self.ocp.solver_options.tol = param.tol
        # Set warm start options
        self.ocp.solver_options.qp_solver_warm_start = True
        self.ocp.solver_options.nlp_solver_warm_start_first_qp = True
        # Set prediction horizon
        self.ocp.solver_options.tf = param.tf

        # Store reference trajectory
        self.reference_trajectory = reference_trajectory



    def create_solver(self):
        """Create the acados solver"""
        ped_model = getattr(self, "ped_model", None)
        if ped_model is not None and getattr(ped_model, "requires_external_shared_lib", True):
            from l4casadi.realtime import RealTimeL4CasADi

            if not isinstance(ped_model, RealTimeL4CasADi):
                self.ocp.solver_options.model_external_shared_lib_dir = ped_model.shared_lib_dir
                self.ocp.solver_options.model_external_shared_lib_name = ped_model.name

        self.variables["x"] = "x"
        self.variables["u"] = "u"
        self.ocp.code_export_directory = self.code_export_directory
        reuse_codegen = bool(getattr(self.param, "reuse_acados_codegen", True))
        build_signature = self._compute_build_signature()

        if reuse_codegen and self._can_reuse_codegen(build_signature):
            if self.use_debug:
                print(f"Reusing cached acados {self._codegen_name.upper()} build artifacts (no recompile).")
            self.solver = AcadosOcpSolver(
                None,
                json_file=self.json_filename,
                generate=False,
                build=False,
            )
        else:
            if self.use_debug:
                reason = "cache miss or source/config changed" if reuse_codegen else "codegen cache disabled"
                print(f"acados {self._codegen_name.upper()} {reason}: rebuilding.")
            self.solver = AcadosOcpSolver(self.ocp, json_file=self.json_filename)
            if reuse_codegen:
                self._write_codegen_meta(build_signature)

    @staticmethod
    def _to_jsonable(value):
        if isinstance(value, np.ndarray):
            return value.tolist()
        if isinstance(value, np.generic):
            return value.item()
        if isinstance(value, (list, tuple)):
            return [PSDFOptimizer._to_jsonable(v) for v in value]
        if isinstance(value, dict):
            return {str(k): PSDFOptimizer._to_jsonable(v) for k, v in value.items()}
        return value

    @staticmethod
    def _hash_file(path):
        if not os.path.exists(path) or not os.path.isfile(path):
            return None
        h = hashlib.sha256()
        with open(path, "rb") as f:
            for chunk in iter(lambda: f.read(65536), b""):
                h.update(chunk)
        return h.hexdigest()

    @staticmethod
    def _shared_lib_ext():
        if os.name == "nt":
            return ".dll"
        if sys.platform == "darwin":
            return ".dylib"
        return ".so"

    def _get_code_export_dir(self):
        if self.ocp is not None and getattr(self.ocp, "code_export_directory", None):
            return self.ocp.code_export_directory
        return self.code_export_directory

    def _get_solver_shared_lib_path(self):
        model_name = "differential_drive_psdf"
        if self.ocp is not None and getattr(self.ocp, "model", None) is not None:
            model_name = self.ocp.model.name
        lib_prefix = "" if os.name == "nt" else "lib"
        lib_name = f"{lib_prefix}acados_ocp_solver_{model_name}{self._shared_lib_ext()}"
        return os.path.join(self._get_code_export_dir(), lib_name)

    @staticmethod
    def _safe_dim_int(value):
        if value is None:
            return 0
        try:
            return int(value)
        except Exception:
            return 0

    def _compute_build_signature(self):
        project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
        tracked_files = {
            "control/psdf_optimizer.py": os.path.abspath(__file__),
            "control/analytic_psdf_casadi.py": os.path.join(project_root, "control", "analytic_psdf_casadi.py"),
            "models/psdf_wrapper.py": os.path.join(project_root, "models", "psdf_wrapper.py"),
            "models/psdf.py": os.path.join(project_root, "models", "psdf.py"),
            "models/psdf_torch.py": os.path.join(project_root, "models", "psdf_torch.py"),
            "models/psdf_cpu.py": os.path.join(project_root, "models", "psdf_cpu.py"),
            "benchmarks/psdf_cpu/query.cpp": os.path.join(project_root, "benchmarks", "psdf_cpu", "query.cpp"),
            "models/psdf_cuda.py": os.path.join(project_root, "models", "psdf_cuda.py"),
            "models/cuda/psdf.cu": os.path.join(project_root, "models", "cuda", "psdf.cu"),
        }
        file_hashes = {k: self._hash_file(v) for k, v in tracked_files.items()}

        dims = self.ocp.dims if self.ocp is not None else None
        payload = {
            "signature_version": 1,
            "model_name": self.ocp.model.name if self.ocp is not None else "differential_drive_psdf",
            "dims": {
                "N": self._safe_dim_int(getattr(dims, "N", None)),
                "np": self._safe_dim_int(getattr(dims, "np", None)),
                "nh": self._safe_dim_int(getattr(dims, "nh", None)),
                "ns": self._safe_dim_int(getattr(dims, "ns", None)),
            },
            "param": self._to_jsonable(getattr(self, "param", None).__dict__ if hasattr(self, "param") else {}),
            "file_hashes": file_hashes,
        }
        payload_bytes = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
        return hashlib.sha256(payload_bytes).hexdigest()

    def _write_codegen_meta(self, build_signature):
        meta = {
            "build_signature": build_signature,
            "json_file": self.json_filename,
            "shared_lib": self._get_solver_shared_lib_path(),
            "code_export_dir": self._get_code_export_dir(),
            "updated_at": datetime.datetime.now().isoformat(),
        }
        with open(self.codegen_meta_filename, "w", encoding="utf-8") as f:
            json.dump(meta, f, indent=2, sort_keys=True)

    def _read_codegen_meta(self):
        if not os.path.exists(self.codegen_meta_filename):
            return None
        try:
            with open(self.codegen_meta_filename, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            return None

    def _can_reuse_codegen(self, build_signature):
        if not os.path.exists(self.json_filename):
            return False
        if not os.path.exists(self._get_code_export_dir()):
            return False
        if not os.path.exists(self._get_solver_shared_lib_path()):
            return False

        meta = self._read_codegen_meta()
        if meta is None:
            return False
        if meta.get("build_signature") != build_signature:
            return False
        return True

    @property
    def persistent_cuda(self):
        return self._persistent is not None

    def _close_persistent(self):
        if self._persistent is not None:
            self._persistent.close()
            self._persistent = None

    def _start_horizon(self, poses):
        """Submit this call's nominal poses, or return None for synchronous backends."""
        if self._persistent is not None:
            return self._persistent.start(poses)
        submit = getattr(self.ped_model, "start_params", None)
        return submit(poses) if submit is not None else None

    def update_obstacles(self, obstacles_geo):
        """Replace the active polygons, retaining the configured cluster limit."""
        wrapper = self.psdf_wrapper
        if wrapper is None:
            if self._is_initialized and self.use_debug:
                print("Warning: PSDF wrapper not initialized, skipping obstacle update")
            return

        # An explicit update is allowed even on a nominally static map. Stop
        # the reader before touching its device buffers or publishing new data.
        self._close_persistent()
        obstacles = islice(obstacles_geo, wrapper.K_max)
        wrapper.update_polygons(obs.get_ccw_vertices() for obs in obstacles)
        if (getattr(self, "param", None) is not None
                and self.param.static_obstacles and self.param.use_persistent_cuda):
            from models.psdf_cuda import PersistentMPC

            self._persistent = PersistentMPC.try_create(wrapper)

    def add_obstacle_avoidance_constraint(self, param, system, obstacles_geo):

        self.update_obstacles(obstacles_geo)

        # Add obstacle avoidance constraint using PED model
        if self.ped_model is not None and self.ocp is not None:
            # Both distance backends query the first footprint component.
            self.r_max = system._geometry._geometries[0].r_max
            # The distance intercept in p already includes the stage tightening.
            constraint_expr = self.ped_model(self.ocp.model.x) - param.d_safe

            # Set up nonlinear constraint
            self.ocp.constraints.constr_type = 'BGH'

            # --- expose real-time Taylor parameters as model parameter vector ---
            p_sym = self.ped_model.get_sym_params()  # (np, 1)
            self.ocp.model.p = p_sym
            self.ocp.dims.np = p_sym.shape[0]
            # Provide default parameter values (will be overwritten each iteration)
            self.ocp.parameter_values = np.zeros((p_sym.shape[0], ))

            # Stage 0 is fixed by x0. Only stages 1..N have a safety row.
            nh = 1  # number of constraints (scalar sdf)
            self.ocp.dims.nh = nh

            # Set constraint expression (depends on p)
            self.ocp.model.con_h_expr = constraint_expr
            self.ocp.model.con_h_expr_e = constraint_expr

            # Set constraint bounds: h(x) >= 0 (hard lower bound)
            self.ocp.constraints.lh = np.array([0.0])
            self.ocp.constraints.uh = np.array([1e8])  # effectively no upper bound
            self.ocp.constraints.lh_e = self.ocp.constraints.lh.copy()
            self.ocp.constraints.uh_e = self.ocp.constraints.uh.copy()

            # ------------------------------------------------------------------
            # Soft-constraint handling using slack variables in acados
            # ------------------------------------------------------------------
            if getattr(param, "use_soft_constraint", False):
                # Soften only the safety row. acados defaults both slack minima to zero.
                self.ocp.constraints.idxsh = np.arange(nh, dtype=np.int64)
                self.ocp.constraints.idxsh_e = self.ocp.constraints.idxsh.copy()

                # Quadratic cost on slack variables
                slack_w = float(getattr(param, "slack_weight", 1e4))
                self.ocp.cost.Zl = np.full(nh, slack_w)
                self.ocp.cost.Zu = np.full(nh, slack_w)
                self.ocp.cost.zl = np.zeros(nh)
                self.ocp.cost.zu = np.zeros(nh)
                self.ocp.cost.Zl_e = self.ocp.cost.Zl.copy()
                self.ocp.cost.Zu_e = self.ocp.cost.Zu.copy()
                self.ocp.cost.zl_e = self.ocp.cost.zl.copy()
                self.ocp.cost.zu_e = self.ocp.cost.zu.copy()

                if self.use_debug:
                    print(f"Obstacle avoidance constraint softened with slack weight = {slack_w}")
            elif self.use_debug:
                print(f"Added HARD obstacle avoidance constraint with d_safe = {param.d_safe}")
        elif self.use_debug:
            print("Warning: PED model not initialized, skipping obstacle avoidance constraint")

    def add_warm_start(self, param, system):
        """Add warm start based on nominal safe controller"""
        if self.solver is None:
            return

        # Get warm start trajectory from nominal safe controller
        try:
            x_ws, u_ws = system._dynamics.nominal_safe_controller(
                self.state._x, 0.1, self.state._u[0], -1.0, 1.0
            )
            if self.use_debug:
                print("x_ws, u_ws :", x_ws, u_ws)

            self.solver.set_flat("x", np.tile(x_ws, self.N + 1))
            self.solver.set_flat("u", np.tile(u_ws, self.N))

        except Exception as e:
            if self.use_debug:
                print(f"Error in warm start: {e}")

    def setup(self, param, system, reference_trajectory, obstacles):
        """Setup the complete optimization problem"""
        self.param = param
        self.set_state(system._state)

        if not self._is_initialized:
            if self.use_debug:
                print(f"Setting up {self._codegen_name.upper()} optimizer...")
            # Setup the OCP Problem
            self.setup_ocp(param, reference_trajectory)
            self.initialize_distance_query(
                system, obstacles, E_max=param.E_max, K_max=param.K_max,
                device=getattr(param, "device", "auto"),
            )

            self.add_obstacle_avoidance_constraint(param, system, obstacles)
            # Create the acados solver
            self.create_solver()
            self.add_warm_start(param, system)
            self._is_initialized = True
        else:
            # Set references after submitting the current horizon so that both
            # persistent CUDA and ordinary CUDA Graph queries can overlap them.
            self._deferred_reference = reference_trajectory
            if not self._can_shift_solution:
                self.add_warm_start(param, system)

    def _shifted_solution(self):
        """Build the current RTI warm start from the last successful solve."""
        # get_flat returns independent NumPy arrays. Keep the last input for
        # the extrapolated terminal step, also when the horizon is one.
        states = self.solver.get_flat("x").reshape(self.N + 1, self.nx)
        inputs = self.solver.get_flat("u").reshape(self.N, self.nu)
        states[:-1] = states[1:]
        inputs[:-1] = inputs[1:]
        dt = self.param.tf / self.N
        states[-1] = DifferentialDriveDynamics.forward_dynamics(states[-2], inputs[-1], dt)
        return states, inputs

    def solve_nlp(self):
        """Solve the NLP using SQP"""
        # ------------------------------------------------------------------
        # Update real-time Taylor parameters for each stage (batch evaluation)
        # ------------------------------------------------------------------
        if not self._can_shift_solution:
            x_guess = self.solver.get_flat("x").reshape(self.N + 1, self.nx)
            u_guess = None
        else:
            x_guess, u_guess = self._shifted_solution()
            if self.state is not None:
                # A wrapped yaw measurement can cross the branch cut between solves.
                turns = np.rint((self.state._x[2] - x_guess[0, 2]) / (2 * np.pi))
                x_guess[:, 2] += turns * (2 * np.pi)

        # Submit the yaw-adjusted poses before independent CPU work. CPU PSDF
        # and GJK use the same flat solver I/O and evaluate synchronously below.
        # The setters below overwrite the last solution. Only a successful
        # solve makes the solver buffers eligible for another shift.
        self._can_shift_solution = False
        future_poses = x_guess[1:]
        pending = self._start_horizon(future_poses)
        try:
            if self._deferred_reference is not None:
                self.set_reference_trajectory(self._deferred_reference)
                self._deferred_reference = None
            if self.state is not None:
                self.solver.set(0, "lbx", self.state._x)
                self.solver.set(0, "ubx", self.state._x)

            if u_guess is not None:
                self.solver.set_flat("x", x_guess.ravel())
                self.solver.set_flat("u", u_guess.ravel())

            for stage in range(1, self.last_trust_stage + 1):
                self.solver.constraints_set(stage, "lbx", x_guess[stage] - self.pose_half_width)
                self.solver.constraints_set(stage, "ubx", x_guess[stage] + self.pose_half_width)
        finally:
            # Never leave a transfer in flight if the solver setters raise.
            if pending is not None:
                future_params = pending.finish(dtype=float)

        if self.ped_model is not None:
            if pending is None:
                future_params = self.ped_model.get_params(future_poses)
            # acados expects a parameter row even at stage 0, where it is unused.
            params = np.zeros((self.N + 1, 7))
            params[1:] = future_params
            if self._has_obstacles:
                phi = params[1:self.last_trust_stage + 1, 3]
                gamma = 0.5 * (self.r_max + phi) * self.rho_theta**2 + self.rho_p * self.rho_theta
                # Deep penetration is outside the local bound; never relax the safety row.
                phi -= np.maximum(gamma, 0.0)
            self.solver.set_flat("p", params.ravel())

        start = time.perf_counter()
        status = self.solver.solve()
        solve_time = time.perf_counter() - start
        self._can_shift_solution = status == 0

        # Record solver time
        self.solver_times.append(solve_time)
        if self.use_debug:
            print("solver time: ", solve_time)
            if status != 0:
                print(f"{self._codegen_name.upper()} acados solver failed with status {status}")


        stop_input = np.zeros(self.nu) if status != 0 and self._stop_on_solver_failure else None
        return AcadosSolution(self.solver, self.N, self.variables, first_input_override=stop_input)


    def initialize_distance_query(self, system, obstacles, E_max=100, K_max=20, device="auto"):
        """
        Initialize the exact PSDF evaluator and its first-order CasADi bridge.

        Args:
            system: robot system with geometry
            obstacles: initial obstacles list
            E_max: maximum number of edges to handle
            K_max: maximum number of clusters to handle
            device: "auto" prefers CUDA. An explicit torch device overrides it.
        """
        import torch
        from control.analytic_psdf_casadi import AnalyticPSDFCasADi
        from models.psdf_wrapper import PSDFWrapper

        param = getattr(self, "param", None)

        if hasattr(system, '_geometry'):
            geometry = system._geometry._geometries[0]  # Get the first geometry
            vertices = geometry._region.get_ccw_vertices() # Get vertices in counter-clockwise order

            if self.use_debug:
                print(f"vertices.shape: {vertices.shape}")
            self.psdf_wrapper = PSDFWrapper(
                verts=torch.tensor(vertices, dtype=torch.float32),
                E_max=E_max,
                K_max=K_max,
                device=device,
                backend=getattr(param, "backend", "auto"),
                use_cuda_graph=getattr(param, "use_cuda_graph", None),
                graph_batch_size=self.N,
            )

            if self.use_debug:
                print(f"PSDF wrapper initialized with vertices shape: {vertices.shape}")

        else:
            raise ValueError("System must have _geometry attribute")

        self.device = self.psdf_wrapper.device
        self.ped_model = AnalyticPSDFCasADi(self.psdf_wrapper, device=self.device)


class AcadosSolution:
    """Helper class to mimic casadi solution interface"""

    def __init__(self, solver, N, variables, *, first_input_override=None):
        self.solver = solver
        self.N = N
        self.variables = variables
        self._first_input_override = first_input_override

    def value(self, var_expr):
        """Get the value of a variable expression"""
        if var_expr == "x" or (isinstance(var_expr, str) and var_expr == "x"):
            return self.solver.get_flat("x").reshape(self.N + 1, -1).T
        elif var_expr == "u" or (isinstance(var_expr, str) and var_expr == "u"):
            return self.solver.get_flat("u").reshape(self.N, -1).T
        else:
            raise NotImplementedError("Only 'x' and 'u' supported in AcadosSolution.value")

    def get_state_trajectory(self):
        """Get the optimized state trajectory"""
        return self.value("x")

    def get_input_trajectory(self):
        """Get the optimized input trajectory"""
        return self.value("u")

    def get_first_input(self):
        if self._first_input_override is not None:
            return self._first_input_override
        return self.solver.get(0, "u")

    def stats(self):
        """Get solver statistics"""
        return {"return_status": "success" if self.solver.status == 0 else "failure"}
