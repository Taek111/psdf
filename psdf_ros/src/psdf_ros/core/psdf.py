"""Polygon-Set Distance Field with an analytic, tie-aware pose gradient."""

from __future__ import annotations

import torch
from torch import Tensor, nn


def _tie_weights(values: Tensor, extremum: Tensor, dim: int) -> Tensor:
    """Distribute the derivative equally over the equal inputs of one reduction."""
    tied = values == extremum.unsqueeze(dim)
    count = tied.sum(dim, keepdim=True, dtype=values.dtype)
    return tied / count.clamp_min(1)


def _minimum_left_weight(left: Tensor, right: Tensor) -> Tensor:
    return 0.5 * ((left < right).to(left.dtype) + (left <= right).to(left.dtype))


def _cross(a: Tensor, b: Tensor) -> Tensor:
    return a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]


def _edge_geometry(edges: Tensor) -> tuple[Tensor, Tensor]:
    """Return edge lengths and unit normals, with a zero normal for a point."""
    length = torch.hypot(edges[..., 0], edges[..., 1])
    denominator = torch.where(length > 0, length, 1.0)
    normal = torch.stack((-edges[..., 1], edges[..., 0]), -1) / denominator[..., None]
    return length, normal


def _point_segment(
    point: Tensor, start: Tensor, end: Tensor, length: Tensor, normal: Tensor
) -> tuple[Tensor, Tensor]:
    """Return squared distance and its derivative with respect to the query point."""
    offset = point - start
    along = _cross(offset, normal)
    interior = ((along > 0) & (along < length)).unsqueeze(-1)
    endpoint_residual = torch.where(along.unsqueeze(-1) > 0, point - end, offset)
    # Form the perpendicular residual directly to avoid cancellation along the edge.
    perpendicular = (offset * normal).sum(-1, keepdim=True) * normal
    residual = torch.where(interior, perpendicular, endpoint_residual)
    return residual.square().sum(-1), 2.0 * residual


class PSDF(nn.Module):
    """Return ``(distance[B], pose_gradient[B, 3])`` in world coordinates.

    The footprint vertices are convex and CCW in the robot body frame.
    Each obstacle cluster is a closed convex polygon with edge endpoints
    of shape (K, E, 2) and a validity mask of shape (K, E). Pose columns
    are x, y, and yaw. Distances are the minimum of the pairwise signed
    translational distances at the supplied yaw. The pose gradient follows
    the active features and averages ties within each reduction.
    An optional ``cluster_mask[K]`` excludes padded clusters from the minimum.
    """

    def __init__(self, verts: Tensor, eps: float = 1e-8):
        """Initialize footprint caches. The legacy eps argument is accepted."""
        super().__init__()

        vertices = verts.clone().detach()
        ends = torch.roll(vertices, -1, 0)
        edges = ends - vertices
        lengths, normals = _edge_geometry(edges)
        self.register_buffer("V", vertices)
        self.register_buffer("S", edges)
        self.register_buffer("LS", edges.square().sum(-1, keepdim=True))
        self.register_buffer("n", normals)
        self.register_buffer("c", -(normals * vertices).sum(-1))
        self.register_buffer("_ends", ends, persistent=False)
        self.register_buffer("_lengths", lengths, persistent=False)

        projections = vertices @ normals.T
        self.register_buffer("poly_min", projections.amin(0))
        self.register_buffer("poly_max", projections.amax(0))

    def _separation(
        self,
        A: Tensor,
        B: Tensor,
        lengths: Tensor,
        normals: Tensor,
        points: Tensor,
        mask: Tensor,
        point_mask: Tensor,
    ) -> tuple[Tensor, Tensor]:
        vertices = self.V.view(1, 1, 1, -1, 2)
        robot_sq, robot_grad = _point_segment(
            vertices, A.unsqueeze(3), B.unsqueeze(3), lengths[..., None], normals.unsqueeze(3)
        )
        edge_valid = mask[None, :, :, None]
        robot_sq = robot_sq.masked_fill(~edge_valid, torch.inf)
        per_vertex = robot_sq.amin(2)
        robot_min = per_vertex.amin(2)
        robot_weights = _tie_weights(robot_sq, per_vertex, 2)
        robot_weights = robot_weights.masked_fill(~edge_valid, 0.0)
        vertex_grad = (robot_grad * robot_weights.unsqueeze(-1)).sum(2)
        vertex_grad = vertex_grad * _tie_weights(per_vertex, robot_min, 2).unsqueeze(-1)
        robot_pose_grad = torch.cat(
            (vertex_grad.sum(2), _cross(self.V, vertex_grad).sum(2, keepdim=True)), -1
        )

        obstacle_sq, obstacle_grad = _point_segment(
            points.unsqueeze(3),
            vertices,
            self._ends.view(1, 1, 1, -1, 2),
            self._lengths.view(1, 1, 1, -1),
            self.n.view(1, 1, 1, -1, 2),
        )
        point_valid = point_mask[None, :, :, None]
        obstacle_sq = obstacle_sq.masked_fill(~point_valid, torch.inf)
        per_point = obstacle_sq.amin(3)
        obstacle_min = per_point.amin(2)
        obstacle_weights = _tie_weights(obstacle_sq, per_point, 3)
        obstacle_weights = obstacle_weights.masked_fill(~point_valid, 0.0)
        # Moving the robot moves obstacle points in the opposite direction
        # in its body frame. Heading acts about the corresponding query point.
        point_grad = -(obstacle_grad * obstacle_weights.unsqueeze(-1)).sum(3)
        point_grad = point_grad * _tie_weights(per_point, obstacle_min, 2).unsqueeze(-1)
        obstacle_pose_grad = torch.cat(
            (point_grad.sum(2), _cross(points, point_grad).sum(2, keepdim=True)), -1
        )

        distance_sq = torch.minimum(robot_min, obstacle_min)
        distance = distance_sq.sqrt()
        left = _minimum_left_weight(robot_min, obstacle_min)
        grad_sq = (
            left.unsqueeze(-1) * robot_pose_grad
            + (1 - left).unsqueeze(-1) * obstacle_pose_grad
        )
        positive = distance > 0
        scale = 0.5 * positive / torch.where(positive, distance, 1.0)
        return distance, grad_sq * scale.unsqueeze(-1)

    def _penetration(
        self,
        A: Tensor,
        axes: Tensor,
        axis_valid: Tensor,
        points: Tensor,
        mask: Tensor,
        point_mask: Tensor,
    ) -> tuple[Tensor, Tensor]:
        # SAT axes attached to the robot. The average of the tied endpoints
        # suffices because projection yaw derivatives are linear in position.
        point_valid = point_mask[None, :, :, None]
        projections = points @ self.n.T
        low_values = projections.masked_fill(~point_valid, torch.inf)
        high_values = projections.masked_fill(~point_valid, -torch.inf)
        low = low_values.amin(2)
        high = high_values.amax(2)
        poly_left = high - self.poly_min
        poly_right = self.poly_max - low
        overlap_poly = torch.minimum(poly_left, poly_right).masked_fill(
            self._lengths == 0, torch.inf
        )
        low_weights = _tie_weights(low_values, low, 2).masked_fill(~point_valid, 0.0)
        high_weights = _tie_weights(high_values, high, 2).masked_fill(~point_valid, 0.0)
        low_points = low_weights.transpose(-1, -2) @ points
        high_points = high_weights.transpose(-1, -2) @ points
        poly_mix = _minimum_left_weight(poly_left, poly_right)
        poly_xy = (1 - 2 * poly_mix).unsqueeze(-1) * self.n
        poly_yaw = (
            poly_mix * _cross(self.n, high_points)
            + (1 - poly_mix) * _cross(low_points, self.n)
        )

        # SAT axes attached to obstacle edges. On each such axis all obstacle
        # endpoints have the same translation derivative and zero yaw derivative:
        # the endpoint and the axis rotate together. No pairwise Jacobian is needed.
        projections = axes @ self.V.T
        low_values = projections.masked_fill(~axis_valid.unsqueeze(-1), torch.inf)
        high_values = projections.masked_fill(~axis_valid.unsqueeze(-1), -torch.inf)
        robot_low = low_values.amin(-1)
        robot_high = high_values.amax(-1)
        all_projections = (axes.unsqueeze(3) * A.unsqueeze(2)).sum(-1)
        projection_valid = mask[None, :, None, :]
        obstacle_low = all_projections.masked_fill(~projection_valid, torch.inf).amin(-1)
        obstacle_high = all_projections.masked_fill(~projection_valid, -torch.inf).amax(-1)
        seg_left = obstacle_high - robot_low
        seg_right = robot_high - obstacle_low
        overlap_seg = torch.minimum(seg_left, seg_right).masked_fill(~axis_valid, torch.inf)
        low_vertices = _tie_weights(low_values, robot_low, -1) @ self.V
        high_vertices = _tie_weights(high_values, robot_high, -1) @ self.V
        seg_mix = _minimum_left_weight(seg_left, seg_right)
        seg_xy = (1 - 2 * seg_mix).unsqueeze(-1) * axes
        seg_yaw = (
            (1 - seg_mix) * _cross(high_vertices, axes)
            - seg_mix * _cross(low_vertices, axes)
        )

        overlaps = torch.cat((overlap_poly, overlap_seg), 2)
        least_overlap = overlaps.amin(2)
        weights = _tie_weights(overlaps, least_overlap, 2)
        poly_weights, seg_weights = weights.split((self.V.size(0), A.size(2)), dim=2)
        seg_weights = seg_weights.masked_fill(~axis_valid, 0.0)
        xy = (
            (poly_weights.unsqueeze(-1) * poly_xy).sum(2)
            + (seg_weights.unsqueeze(-1) * seg_xy).sum(2)
        )
        yaw = (poly_weights * poly_yaw).sum(2) + (seg_weights * seg_yaw).sum(2)
        return least_overlap, torch.cat((xy, yaw.unsqueeze(-1)), -1)

    @torch.no_grad()
    def forward(
        self,
        A: Tensor,
        B: Tensor,
        mask: Tensor,
        poses: Tensor,
        *,
        cluster_mask: Tensor | None = None,
    ) -> tuple[Tensor, Tensor]:
        batch, clusters, edges = poses.size(0), *A.shape[:2]
        cos, sin = poses[:, 2].cos(), poses[:, 2].sin()
        rotation = torch.stack((torch.stack((cos, sin), 1), torch.stack((-sin, cos), 1)), 1)
        xy = poses[:, :2].view(batch, 1, 1, 2)
        axes = rotation.transpose(1, 2)
        if cluster_mask is not None:
            mask = mask & cluster_mask[:, None]
        valid = mask[None, :, :, None]
        A_rel = (A.unsqueeze(0) - xy).masked_fill(~valid, 0.0).view(batch, -1, 2)
        A_loc = torch.bmm(A_rel, axes).view(batch, clusters, edges, 2)
        B_rel = (B.unsqueeze(0) - xy).masked_fill(~valid, 0.0).view(batch, -1, 2)
        B_loc = torch.bmm(B_rel, axes).view(batch, clusters, edges, 2)
        # Form geometry in world coordinates before rotation so short edges
        # retain their direction even when transformed endpoints nearly coincide.
        edge_lengths, edge_normals = _edge_geometry((B - A).masked_fill(~mask[..., None], 0.0))
        normals_flat = edge_normals.view(1, -1, 2).expand(batch, -1, -1)
        normals_loc = torch.bmm(normals_flat, axes).view(batch, clusters, edges, 2)
        points = torch.cat((A_loc, B_loc), 2)
        point_mask = torch.cat((mask, mask), 1)

        distance, distance_grad = self._separation(
            A_loc, B_loc, edge_lengths, normals_loc, points, mask, point_mask
        )
        overlap, overlap_grad = self._penetration(
            A_loc, normals_loc, edge_lengths > 0, points, mask, point_mask
        )
        separated = overlap < 0
        per_cluster = torch.where(separated, distance, -overlap)
        per_cluster_grad = torch.where(separated[..., None], distance_grad, -overlap_grad)
        valid_clusters = mask.any(1)
        per_cluster = per_cluster.masked_fill(~valid_clusters, torch.inf)
        per_cluster_grad = per_cluster_grad.masked_fill(~valid_clusters[:, None], 0.0)
        signed_distance = per_cluster.amin(1)
        weights = _tie_weights(per_cluster, signed_distance, 1)
        body_grad = (weights.unsqueeze(-1) * per_cluster_grad).sum(1)
        world_xy = torch.bmm(body_grad[:, None, :2], rotation).squeeze(1)
        gradient = torch.cat((world_xy, body_grad[:, 2:]), -1)
        # Keep the direct evaluator's legacy fallback for clusters without edges.
        empty = ~valid_clusters.any()
        if cluster_mask is not None:
            empty = empty & cluster_mask.any()
        return signed_distance.masked_fill(empty, 1e6), gradient
