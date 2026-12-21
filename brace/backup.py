"""Braking backup path, its samples, and the per-sample barriers h_k.

Backup policy: a = -c v with c = a_lim / v_lim = 2, so |a_k| = c |v_k| <= a_lim whenever
|v_k| <= v_lim, which the simulator guarantees (it clips v after every step). The action
is therefore never clipped and the velocity never reaches the clip again.

Exact discrete path (what the simulator does: explicit Euler, dt). Per axis j, with
lambda_j = k_j + g c (k = (1.1, 1.1, 6) damping, g = 10 gain):

    v_{n+1} = rho_j v_n,  rho_j = 1 - dt lambda_j          (0.367 in x, y; 0.22 in z)
    p_{n+1} = p_n + dt v_n

The position moves on a straight segment during each step, so the simulator's trajectory,
including the points between steps, is the piecewise-linear curve

    p(tau) = p_0 + D(tau) * v_0  (elementwise),  tau = n + f, n integer, f in [0, 1)
    D_j(tau) = dt [ (1 - rho_j^n) / (1 - rho_j) + f rho_j^n ]

and it comes to rest at p_inf = p_0 + v_0 / lambda_j per axis (dt / (1 - rho_j) = 1 / lambda_j).
This is the closed form used here. It is linear in the state, so dp/dp_0 = I and
dp/dv_0 = diag(D(tau)). It is not the continuous-time solution p_0 + v_0 (1 - e^{-lambda t}) / lambda:
both end at the same rest point, but the discrete path decays faster per step and, because
rho differs between x-y and z, follows a different curve. tests/test_backup.py checks the
closed form against the simulator's own step (LinearDroneEnv.step_states) to 1e-12.

Samples. K_b fixed sample times tau_0 = 0 < ... < tau_{K-1} are chosen once, so that in the
slowest axis the fraction of the stopping distance covered, F(tau) = D_j(tau) / D_j(inf), is
evenly spaced from 0 to F_end, where F_end makes the residual motion |p_inf - p(tau_{K-1})|
at most eps_T for any |v_j| <= v_lim. (The z axis always covers a larger fraction.)

Barriers. h_k(x) = h_map(p(tau_k)) - eps_k, eps_k = L_h * r_k, where L_h is a Lipschitz bound
of h_map and r_k bounds the distance from a trajectory point to sample k:
  * each axis of p(tau) is monotone in tau (rho_j > 0, so v_j keeps its sign), so the
    trajectory between tau_k and tau_{k+1} lies in the axis-aligned box spanned by the two
    samples, whose diagonal is g_k = |p(tau_{k+1}) - p(tau_k)|. Any point q of that box has
    |q - p_k|^2 + |q - p_{k+1}|^2 <= g_k^2, so it is within g_k / sqrt(2) of one of them;
  * the tail after the last sample lies in the box between p(tau_{K-1}) and p_inf, so it is
    within the residual distance of the last sample.
  r_0 = g_0 / sqrt2;  r_k = max(g_{k-1}, g_k) / sqrt2;  r_{K-1} = max(g_{K-2} / sqrt2, residual).
Hence: if h_k(x) >= 0 for every k, then h_map >= 0 at every point of the braking trajectory
from x, between steps and at rest included. The first segment of that trajectory is also
the next step's actual motion, whatever action is applied (the Euler position update uses
the current velocity only).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np

from .env.linear_drone import LinearDroneParams

SQRT2 = np.sqrt(2.0)

# h_fn(Z (Q, 3)) -> (h (Q,), grad h (Q, 3)); e.g. a BeliefMap after solve():
#   lambda Z: (lambda q: (q["h"], q["grad_h"]))(bm.query(Z))
HFn = Callable[[np.ndarray], tuple[np.ndarray, np.ndarray]]


@dataclass
class BackupParams:
    c: float | None = None     # braking gain; None = a_lim / v_lim
    K_b: int = 8               # samples along the braking path
    eps_T: float = 1e-3        # residual motion after the last sample, worst case (m)


class BrakingPath:
    """Exact discrete braking trajectory of LinearDrone under a = -c v, and its samples."""

    def __init__(self, env_params: LinearDroneParams | None = None, bp: BackupParams | None = None):
        P = env_params or LinearDroneParams()
        bp = bp or BackupParams()
        self.P, self.bp = P, bp
        self.dt = P.dt
        self.v_lim = P.v_lim
        self.c = P.a_lim / P.v_lim if bp.c is None else bp.c
        if self.c * P.v_lim > P.a_lim + 1e-12:
            raise ValueError("c * v_lim > a_lim: braking action would be clipped; closed form invalid")
        if bp.K_b < 2:
            raise ValueError("K_b must be at least 2")
        self.lam = np.asarray(P.damping, float) + P.gain * self.c          # (3,)
        self.rho = 1.0 - P.dt * self.lam
        if not np.all((self.rho > 0) & (self.rho < 1)):
            raise ValueError(f"need 0 < 1 - dt lambda < 1 per axis, got {self.rho}")
        self.D_inf = P.dt / (1.0 - self.rho)                               # = 1 / lambda
        # sample times, evenly spaced in the slowest axis' covered fraction
        j = int(np.argmax(self.rho))
        F_end = 1.0 - bp.eps_T / (P.v_lim * np.linalg.norm(self.D_inf))
        if F_end <= 0:
            raise ValueError("eps_T larger than the whole stopping distance")
        self.taus = np.array([self._tau_of_fraction(F, self.rho[j]) for F in np.linspace(0.0, F_end, bp.K_b)])
        self.Dk = self.D(self.taus)                                        # (K, 3)
        self.dD = np.diff(self.Dk, axis=0)                                 # (K-1, 3)
        self.D_res = self.D_inf - self.Dk[-1]                              # (3,)

    # -------------------------------------------------------------- closed form
    @staticmethod
    def _tau_of_fraction(F: float, rho: float) -> float:
        """Inverse of F(tau) = 1 - rho^n (1 - f (1 - rho)) for one axis."""
        if F <= 0:
            return 0.0
        n = int(np.floor(np.log(1.0 - F) / np.log(rho) + 1e-12))
        f = (1.0 - (1.0 - F) / rho ** n) / (1.0 - rho)
        f = min(max(f, 0.0), 1.0)
        return n + f

    def D(self, tau) -> np.ndarray:
        """D(tau) (T, 3) for times tau (T,) in steps: p(tau) = p_0 + D(tau) * v_0."""
        tau = np.atleast_1d(np.asarray(tau, float))
        n = np.floor(tau + 1e-12)
        f = np.clip(tau - n, 0.0, 1.0)
        rn = self.rho[None, :] ** n[:, None]
        return self.dt * ((1.0 - rn) / (1.0 - self.rho) + f[:, None] * rn)

    def positions(self, x: np.ndarray, tau=None) -> np.ndarray:
        """Positions (T, 3) of the braking trajectory from state x (6,) at times tau (default: samples)."""
        Dm = self.Dk if tau is None else self.D(tau)
        return x[None, :3] + Dm * x[None, 3:]

    def velocities(self, x: np.ndarray, n) -> np.ndarray:
        """Velocities (T, 3) after integer numbers of steps n (T,)."""
        n = np.atleast_1d(np.asarray(n))
        return x[None, 3:] * self.rho[None, :] ** n[:, None]

    def rest_point(self, x: np.ndarray) -> np.ndarray:
        return x[:3] + self.D_inf * x[3:]

    def residual(self, x: np.ndarray) -> float:
        """|p_inf - p(tau_{K-1})|: motion left after the last sample."""
        return float(np.linalg.norm(self.D_res * x[3:]))

    # ---------------------------------------------------------------- barriers
    def radii(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Covering radii r_k (K,) and their gradients w.r.t. v_0 (K, 3)."""
        v = x[3:]
        K = self.taus.size

        def norm_and_grad(Dv):                    # |Dv * v| and its gradient in v
            u = Dv * v[None, :]
            nr = np.linalg.norm(u, axis=1)
            g = np.where(nr[:, None] > 0, Dv * u / np.maximum(nr, 1e-300)[:, None], 0.0)
            return nr, g

        gap, ggap = norm_and_grad(self.dD)                     # (K-1,), (K-1, 3)
        res, gres = norm_and_grad(self.D_res[None, :])
        half, ghalf = gap / SQRT2, ggap / SQRT2
        left = np.concatenate([[-np.inf], half])                # segment before sample k
        right = np.concatenate([half, [res[0]]])                # segment after k (tail for the last)
        gleft = np.concatenate([np.zeros((1, 3)), ghalf])
        gright = np.concatenate([ghalf, gres])
        use_left = left > right
        r = np.where(use_left, left, right)
        gr = np.where(use_left[:, None], gleft, gright)
        assert r.shape == (K,)
        return r, gr

    def barriers(self, x: np.ndarray, h_fn: HFn, L_h: float) -> dict:
        """h_k(x) (K,) and dh_k/dx (K, 6) for the braking path from x.

        h_k = h_map(p(tau_k)) - L_h r_k(v). If every h_k >= 0, h_map >= 0 on the whole
        braking trajectory from x (module docstring)."""
        pts = self.positions(x)
        hm, gm = h_fn(pts)
        hm, gm = np.asarray(hm, float), np.asarray(gm, float)
        r, gr = self.radii(x)
        h = hm - L_h * r
        grad = np.concatenate([gm, self.Dk * gm - L_h * gr], axis=1)
        return {"h": h, "grad": grad, "points": pts, "h_map": hm, "eps": L_h * r, "radii": r}


def map_h_fn(bm) -> HFn:
    """h_fn for a BeliefMap (after bm.solve(...))."""
    def f(Z):
        q = bm.query(Z)
        return q["h"], q["grad_h"]
    return f
