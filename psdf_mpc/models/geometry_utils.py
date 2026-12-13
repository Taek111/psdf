from abc import ABCMeta

import casadi as ca
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
import torch

from models.dd_dynamics import DifferentialDriveDynamics

try:
    from pypoman import compute_polytope_vertices

    HAS_PYPOMAN = True
except ImportError:
    compute_polytope_vertices = None
    HAS_PYPOMAN = False

try:
    import polytope as pt

    HAS_POLYTOPE = True
except ImportError:
    pt = None
    HAS_POLYTOPE = False



class ConvexRegion2D:
    __metaclass__ = ABCMeta

    def get_convex_rep(self):
        raise NotImplementedError()

    def get_plot_patch(self):
        raise NotImplementedError()


class RectangleRegion(ConvexRegion2D):
    """[Rectangle shape]"""

    def __init__(self, left, right, down, up):
        self.left = left
        self.right = right
        self.down = down
        self.up = up

    def get_convex_rep(self):
        mat_A = np.array([[-1, 0], [0, -1], [1, 0], [0, 1]])
        vec_b = np.array([[-self.left], [-self.down], [self.right], [self.up]])
        return mat_A, vec_b

    def get_ccw_vertices(self):
        # Returns the vertices of the rectangle in counter-clockwise order
        return np.array([
            [self.left, self.down],
            [self.right, self.down],
            [self.right, self.up],
            [self.left, self.up],
        ])

    def get_plot_patch(self):
        return patches.Rectangle(
            (self.left, self.down),
            self.right - self.left,
            self.up - self.down,
            linewidth=1,
            edgecolor="k",
            facecolor="r",
            alpha=0.4
        )


class PolytopeRegion(ConvexRegion2D):
    """[General polytope shape]"""

    def __init__(self, mat_A, vec_b):
        self.mat_A = mat_A
        self.vec_b = vec_b
        if HAS_POLYTOPE:
            self.points = pt.extreme(pt.Polytope(mat_A, vec_b))
        else:
            # Fallback: compute vertices using simple method
            self.points = self._compute_vertices_fallback(mat_A, vec_b)

    @classmethod
    def convex_hull(cls, points):
        """Convex hull of N points in d dimensions as Nxd numpy array"""
        if HAS_POLYTOPE:
            P = pt.reduce(pt.qhull(points))
            return PolytopeRegion(P.A, P.b)
        else:
            # Fallback: use scipy convex hull if available
            try:
                from scipy.spatial import ConvexHull
                hull = ConvexHull(points)
                # Convert hull to Ax <= b format
                A = hull.equations[:, :-1]
                b = -hull.equations[:, -1]
                return PolytopeRegion(A, b.reshape(-1, 1))
            except ImportError:
                raise NotImplementedError("convex_hull requires either polytope or scipy package")

    def _compute_vertices_fallback(self, mat_A, vec_b):
        """Fallback method to compute vertices without polytope package"""
        # Simple fallback for 2D case - find intersection points
        if mat_A.shape[1] != 2:
            raise NotImplementedError("Fallback vertex computation only supports 2D")

        vertices = []
        n_constraints = mat_A.shape[0]

        # Find intersections of constraint lines
        for i in range(n_constraints):
            for j in range(i + 1, n_constraints):
                # Solve A[i] * x = b[i] and A[j] * x = b[j]
                A_sub = np.array([mat_A[i], mat_A[j]])
                b_sub = np.array([vec_b[i], vec_b[j]]).flatten()

                try:
                    vertex = np.linalg.solve(A_sub, b_sub)
                    # Check if vertex satisfies all constraints
                    if np.all(mat_A @ vertex <= vec_b.flatten() + 1e-10):
                        vertices.append(vertex)
                except np.linalg.LinAlgError:
                    continue

        return np.array(vertices) if vertices else np.array([[0, 0]])

    def get_convex_rep(self):
        # TODO: Move this change into constructor instead of API here
        return self.mat_A, self.vec_b.reshape(self.vec_b.shape[0], -1)

    def get_plot_patch(self):
        # Vertex enumeration does not guarantee boundary order.
        return patches.Polygon(
            self.get_ccw_vertices(), closed=True, linewidth=1, edgecolor="k", facecolor="r"
        )

    def get_ccw_vertices(self):
        """Returns the vertices of the polytope in counter-clockwise order"""
        if HAS_PYPOMAN:
            vertices = compute_polytope_vertices(self.mat_A, self.vec_b)
        else:
            # Use fallback or pre-computed points
            vertices = self.points

        if len(vertices) == 0:
            return np.array([])

        centroid = np.mean(vertices, axis=0)
        def angle_from_centroid(pt):
            dx = pt[0] - centroid[0]
            dy = pt[1] - centroid[1]
            return np.arctan2(dy, dx)

        vertices_ccw = sorted(vertices, key=angle_from_centroid)

        return np.array(vertices_ccw)  # Ensure numpy array is returned


def get_dist_point_to_region(point, mat_A, vec_b):
    """Return distance between a point and a convex region"""
    opti = ca.Opti()
    # variables and cost
    point_in_region = opti.variable(mat_A.shape[-1], 1)
    cost = 0
    # constraints
    constraint = ca.mtimes(mat_A, point_in_region) <= vec_b
    opti.subject_to(constraint)
    dist_vec = point - point_in_region
    cost += ca.mtimes(dist_vec.T, dist_vec)
    # solve optimization
    opti.minimize(cost)
    option = {"verbose": False, "ipopt.print_level": 0, "print_time": 0}
    opti.solver("ipopt", option)
    opt_sol = opti.solve()
    # minimum distance & dual variables
    dist = opt_sol.value(ca.norm_2(dist_vec))
    if dist > 0:
        lamb = opt_sol.value(opti.dual(constraint)) / (2 * dist)
    else:
        lamb = np.zeros(shape=(mat_A.shape[0],))
    return dist, lamb


def get_dist_region_to_region(mat_A1, vec_b1, mat_A2, vec_b2):
    opti = ca.Opti()
    # variables and cost
    point1 = opti.variable(mat_A1.shape[-1], 1)
    point2 = opti.variable(mat_A2.shape[-1], 1)
    cost = 0
    # constraints
    constraint1 = ca.mtimes(mat_A1, point1) <= vec_b1
    constraint2 = ca.mtimes(mat_A2, point2) <= vec_b2
    opti.subject_to(constraint1)
    opti.subject_to(constraint2)
    dist_vec = point1 - point2
    cost += ca.mtimes(dist_vec.T, dist_vec)
    # solve optimization
    opti.minimize(cost)
    option = {"verbose": False, "ipopt.print_level": 0, "print_time": 0}
    opti.solver("ipopt", option)
    opt_sol = opti.solve()
    # minimum distance & dual variables
    dist = opt_sol.value(ca.norm_2(dist_vec))
    if dist > 0:
        lamb = opt_sol.value(opti.dual(constraint1)) / (2 * dist)
        mu = opt_sol.value(opti.dual(constraint2)) / (2 * dist)
    else:
        lamb = np.zeros(shape=(mat_A1.shape[0],))
        mu = np.zeros(shape=(mat_A2.shape[0],))
    return dist, lamb, mu


def polygon_to_edges(polytope_region):
    """
    Convert a PolytopeRegion to edge endpoints A and B tensors.

    Args:
        polytope_region: PolytopeRegion object

    Returns:
        tuple: (edgesA, edgesB) where each is a torch tensor of shape (N, 2)
               representing the start and end points of each edge
    """
    # Get vertices in counter-clockwise order
    vertices = polytope_region.get_ccw_vertices()
    vertices = np.array(vertices)

    starts = torch.as_tensor(vertices, dtype=torch.float32)
    return starts, torch.roll(starts, -1, dims=0)


class DifferentialDriveStates:
    def __init__(self, x, u=np.array([0.0, 0.0])):
        self._x = x
        self._u = u

    def translation(self):
        return np.array([[self._x[0]], [self._x[1]]])

    def rotation(self):
        return np.array(
            [
                [math.cos(self._x[2]), -math.sin(self._x[2])],
                [math.sin(self._x[2]), math.cos(self._x[2])],
            ]
        )
