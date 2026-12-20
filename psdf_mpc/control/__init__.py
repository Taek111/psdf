"""Shared defaults for the planar MPC controllers."""

SUPPORTED_OPTIMIZER_TYPES = ("psdf", "gjk", "obca", "dcbf")
DEFAULT_OPTIMIZER_TYPE = "psdf"

DEFAULT_Q_DIAG = (50.0, 50.0, 1.0)  # x, y, yaw
DEFAULT_R_DIAG = (5.0, 0.05)  # v, omega
DEFAULT_TERMINAL_WEIGHT = 1.0
