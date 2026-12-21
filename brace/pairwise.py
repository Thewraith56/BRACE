"""Pairwise braking-path constraints between drones with a reciprocal split.

For drones i and j braking together (a = -c v for both), their exact discrete braking paths
(backup.BrakingPath) are p_i(tau) = p_i + D(tau) * v_i, so their difference is

    Delta(tau) = (p_i - p_j) + D(tau) * (v_i - v_j)          (elementwise in each axis)

Barrier per sample k:

    h_ij,k(x_i, x_j) = |Delta(tau_k)|^2 - D_sep^2 - eps_k,   D_sep = 2r + delta_a

Covering. Each axis of Delta(tau) is monotone in tau (D is, and v_i - v_j is fixed), so between
samples Delta lies in the box spanned by Delta(tau_k), Delta(tau_k+1); the same argument as
for the obstacle constraints (backup.py) gives |Delta(tau)| >= |Delta(tau_k)| - rho_k for every
tau covered by sample k, with rho_k the covering radius of the relative velocity. Then
|Delta_k| >= D_sep + rho_k suffices, i.e. |Delta_k|^2 >= D_sep^2 + 2 D_sep rho_k + rho_k^2.
We take eps_k = 2 D_sep rho_k + rho_k^2 with rho_k at the worst-case relative velocity
(|v_i - v_j| = 2 v_lim per axis), a constant: this keeps h a convex quadratic in the velocities.

Reciprocal split (exact, thanks to convexity). After one step, p_i+ = p_i + dt v_i does not
depend on the action (explicit Euler), and only v_i+ does. f_k(v_i+, v_j+) = |Delta_k|^2 is
convex in (v_i+, v_j+), so it is at least its linearisation at any reference point. Both drones
use the same reference, known to both from the broadcast states: both braking,
v_bar_i+ = rho * v_i, v_bar_j+ = rho * v_j. With f_bar = f at the reference and
grad_i = 2 D_k * Delta_bar_k (gradient in v_i+; grad_j = -grad_i):

    f_k(v_i+, v_j+) >= f_bar + grad_i . (v_i+ - v_bar_i+) + grad_j . (v_j+ - v_bar_j+).

Each drone enforces its half, linear in its own exact next velocity:

    grad_i . (v_i+ - v_bar_i+) >= (T_k - f_bar_k) / 2,   T_k = (1 - gamma) max(h_k(x), 0) + D_sep^2 + eps_k

and if both do, f_k(x+) >= T_k, i.e. h_k(x+) >= (1 - gamma) max(h_k(x), 0) exactly (velocity
clipping included, since the condition is on the exact v_i+). Not covered: a step where one
drone falls back to braking (its half is then 0) while the condition needed a positive
contribution from it; the runner logs these cases (see controller.MultiController).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .backup import BrakingPath


@dataclass
class PairParams:
    delta_a: float = 0.02      # separation margin added to 2r (m)
    gamma: float = 0.2         # same rate as the obstacle constraints


class PairConstraints:
    """Half-constraints of drone i against its neighbours, as a function of v_i+."""

    def __init__(self, path: BrakingPath, r: float, pp: PairParams | None = None):
        self.path = path
        self.pp = pp or PairParams()
        self.D_sep = 2 * r + self.pp.delta_a
        vmax = 2 * path.v_lim
        rho, _ = path.radii(np.concatenate([np.zeros(3), np.full(3, vmax)]))
        self.eps = 2 * self.D_sep * rho + rho ** 2                      # (K,)

    def h(self, xi: np.ndarray, xj: np.ndarray) -> np.ndarray:
        """h_ij,k (K,) for the current states."""
        Dk = self.path.Dk
        delta = (xi[:3] - xj[:3])[None] + Dk * (xi[3:] - xj[3:])[None]
        return (delta ** 2).sum(1) - self.D_sep ** 2 - self.eps

    def build(self, xi: np.ndarray, neighbours: list[np.ndarray]):
        """Precompute the half-constraints of drone i. Returns (W (M, 3), w0 (M,), v_bar_i+)
        such that the constraints are W @ v_i+ >= w0 (M = K * number of neighbours)."""
        if not neighbours:
            return np.zeros((0, 3)), np.zeros(0), None
        P, Dk, rho = self.path.P, self.path.Dk, self.path.rho
        gam = self.pp.gamma
        pi_n = xi[:3] + P.dt * xi[3:]
        vbi = rho * xi[3:]
        Ws, w0s = [], []
        for xj in neighbours:
            pj_n = xj[:3] + P.dt * xj[3:]
            vbj = rho * xj[3:]
            dbar = (pi_n - pj_n)[None] + Dk * (vbi - vbj)[None]            # (K, 3)
            fbar = (dbar ** 2).sum(1)
            T = (1 - gam) * np.maximum(self.h(xi, xj), 0.0) + self.D_sep ** 2 + self.eps
            gi = 2 * Dk * dbar                                             # (K, 3)
            Ws.append(gi)
            w0s.append(gi @ vbi + (T - fbar) / 2)
        return np.vstack(Ws), np.concatenate(w0s), vbi


def dense_pair_distance(path: BrakingPath, xi: np.ndarray, xj: np.ndarray,
                        taus: np.ndarray) -> float:
    """Minimum distance between two drones braking together (dense in tau, rest included)."""
    a = np.vstack([path.positions(xi, taus), path.rest_point(xi)[None]])
    b = np.vstack([path.positions(xj, taus), path.rest_point(xj)[None]])
    return float(np.linalg.norm(a - b, axis=1).min())
