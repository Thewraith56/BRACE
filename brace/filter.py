"""Backup-CBF safety filter with a commitment rule.

Per control step, for one drone with state x and nominal action a_nom:

    min ||a - a_nom||^2   s.t.  for each sample k = 1..K_b:
        bc_k(x+(a)) >= (1 - gamma) bc_k(x)   if the current map certifies sample k now (bc_k(x) >= 0)
        b_k(x+(a))  >= 0                     otherwise (it is certified only by the commitment)
    and |a_j| <= a_lim.

bc is the current-map certificate and b the union certificate (below). The CBF rate
condition applies to the map only: applying it to b would treat leaving a committed ball
(whose margin can exceed the map's h) as a fall of the barrier and slow the drone for
nothing. x+(a) is the simulator's exact step (Euler, then velocity clip); the constraints
are linearised in a and the QP is solved with OSQP, re-linearising up to max_sqp times,
then backtracking towards braking. The result is accepted only if the exact (not
linearised) constraints hold and b_k(x+(a)) >= 0 for every k; otherwise the drone brakes
(a = -c v).

Certificate b_k. A braking-path sample p_k (covering radius r_k, see backup.py) is
certified if the ball B(p_k, r_k) is free by the current map, or lies inside the committed
set. With L = L_h:
    current map:  h(p_k) >= L r_k
    committed:    the commitment stores the samples p_j of the last accepted braking path
                  with their certificate values m_j >= L r_j; each certifies the ball
                  B(p_j, m_j / L) (h was >= 0 there when it was committed, if L bounds the
                  slope). So c_old(z) = max_j (m_j - L |z - p_j|) is a lower bound on h at
                  commitment time, and B(p_k, r_k) is inside a committed ball iff c_old(p_k) >= L r_k.
    b_k = max(h(p_k), c_old(p_k)) - L r_k.
On acceptance, the commitment becomes the samples of the braking path from x+ with
m_k = b_k(x+) + L r_k >= L r_k. On braking, it is kept: the braking path from x+ is then
the tail of the committed path, so the drone only ever follows paths certified at some
time, whatever the map later says. After an accepted step, b_k(x) >= 0 for all k by
construction; after braking steps it can dip slightly below 0 (new samples fall between
old ones); acceptance still needs b_k(x+) >= 0. At rest the path is a
point within the residual of the last committed sample, so b >= 0 again and the drone can restart.

Initial commitment: the drone starts at rest in a ball of radius init_ball known to be free
(scenes guarantee more than 4r = 0.2 m of clearance from obstacle surfaces at the start).

Monitoring: |grad h| at every map query point is logged; values
above L_h are assumption violations. Ground truth is never used here; E-events are
checked after the episode from the stored commitments (brace/controller.py).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import osqp
import scipy.sparse as sp

from .backup import BackupParams, BrakingPath, HFn
from .env.linear_drone import LinearDroneParams


@dataclass
class FilterParams:
    gamma: float = 0.2          # discrete CBF rate: b may fall by at most this fraction per step
    L_h: float = 35.0           # Lipschitz bound of h
    init_ball: float = 0.1      # radius of the known-free ball at the start (m)
    max_sqp: int = 3            # linearisations per step
    accept_tol: float = 0.0     # exact b_k(x+) >= -accept_tol to accept
    backtrack: tuple = (0.5, 0.25, 0.125)   # step fractions from braking towards the QP solution
    use_commit: bool = True     # False: ablation FROZEN-nocommit: the certificate
                                # uses the current map only, no initial ball; paths still recorded for audit


@dataclass
class Commitment:
    points: np.ndarray          # (K, 3) committed samples
    margins: np.ndarray         # (K,) certificate values m_j (h units)
    state: np.ndarray           # (6,) state whose braking path is committed
    step: int = 0

    def lower_bound(self, Z: np.ndarray, L: float) -> tuple[np.ndarray, np.ndarray]:
        """c_old(Z) = max_j m_j - L |Z - p_j|, and its gradient (Q, 3)."""
        d = Z[:, None, :] - self.points[None]                         # (Q, K, 3)
        nr = np.linalg.norm(d, axis=-1)
        val = self.margins[None] - L * nr
        j = val.argmax(axis=1)
        q = np.arange(Z.shape[0])
        nj = nr[q, j]
        g = np.where(nj[:, None] > 1e-12, -L * d[q, j] / np.maximum(nj, 1e-12)[:, None], 0.0)
        return val[q, j], g


@dataclass
class StepInfo:
    accepted: bool
    braked: bool
    qp_status: str
    b_now: np.ndarray
    b_next: np.ndarray | None
    sqp_iters: int
    grad_max: float             # max |grad h| over this step's map queries
    grad_viol: int              # queries with |grad h| > L_h
    n_queries: int


class BackupFilter:
    def __init__(self, env_params: LinearDroneParams | None = None, bp: BackupParams | None = None,
                 fp: FilterParams | None = None):
        self.P = env_params or LinearDroneParams()
        self.fp = fp or FilterParams()
        self.path = BrakingPath(self.P, bp)
        self.commit: Commitment | None = None
        self.history: list[Commitment] = []
        self.t = 0
        self._gmax, self._gviol, self._nq = 0.0, 0, 0
        self.last_pair_ok = True     # False: braked although braking breaks this drone's pair half

    # ------------------------------------------------------------------ setup
    def reset(self, x0: np.ndarray):
        K = self.path.taus.size
        L = self.fp.L_h
        self.commit = Commitment(np.tile(x0[:3], (K, 1)), np.full(K, L * self.fp.init_ball), x0.copy(), 0)
        self.history = [self.commit]
        self.t = 0

    # -------------------------------------------------------------- dynamics
    def step_state(self, x: np.ndarray, a: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Exact simulator step and d v+/d a (diagonal, 3) (zero on clipped axes)."""
        P = self.P
        a = np.clip(a, -P.a_lim, P.a_lim)
        lam = np.asarray(P.damping)
        vn = x[3:] + P.dt * (-lam * x[3:] + P.gain * a)
        xn = np.concatenate([x[:3] + P.dt * x[3:], np.clip(vn, -P.v_lim, P.v_lim)])
        dv = np.where(np.abs(vn) < P.v_lim, P.dt * P.gain, 0.0)
        return xn, dv

    def brake_action(self, x: np.ndarray) -> np.ndarray:
        return -self.path.c * x[3:]

    # ----------------------------------------------------------- certificate
    def certificate(self, x: np.ndarray, h_fn: HFn) -> dict:
        """Certificates of the braking path from x.

        b (K,): union certificate max(h, c_old) - L r, and its gradient gb (K, 6);
        bc (K,): current-map certificate h - L r, and gbc; c = b + L r (certificate values)."""
        L = self.fp.L_h
        pts = self.path.positions(x)
        h, gh = h_fn(pts)
        h, gh = np.asarray(h, float), np.asarray(gh, float)
        gn = np.linalg.norm(gh, axis=1)
        self._gmax = max(self._gmax, float(gn.max()))
        self._gviol += int((gn > L).sum())
        self._nq += pts.shape[0]
        if self.fp.use_commit:
            lb, glb = self.commit.lower_bound(pts, L)
        else:
            lb, glb = np.full(pts.shape[0], -np.inf), np.zeros_like(pts)
        use_old = lb > h
        c = np.where(use_old, lb, h)
        gc = np.where(use_old[:, None], glb, gh)
        r, gr = self.path.radii(x)
        Dk = self.path.Dk

        def full(g):
            return np.concatenate([g, Dk * g - L * gr], axis=1)

        return {"b": c - L * r, "gb": full(gc), "bc": h - L * r, "gbc": full(gh), "c": c}

    # ------------------------------------------------------------------- QP
    def _solve_qp(self, a_nom, a0, b0, G, rhs):
        """min |a - a_nom|^2 s.t. b0 + G (a - a0) >= rhs, |a| <= a_lim."""
        lim = self.P.a_lim
        Pm = sp.csc_matrix(2.0 * np.eye(3))
        q = -2.0 * a_nom
        A = sp.csc_matrix(np.vstack([G, np.eye(3)]))
        lo = np.concatenate([rhs - b0 + G @ a0, -lim * np.ones(3)])
        hi = np.concatenate([np.full(G.shape[0], np.inf), lim * np.ones(3)])
        solver = osqp.OSQP()
        solver.setup(Pm, q, A, lo, hi, verbose=False, eps_abs=1e-7, eps_rel=1e-7, polishing=False,
                     max_iter=4000)
        res = solver.solve(raise_error=False)
        status = str(res.info.status)
        ok = res.x is not None and "solved" in status.lower() and "inaccurate" not in status.lower()
        return (np.clip(res.x, -lim, lim) if ok else None), status

    def step(self, x: np.ndarray, a_nom: np.ndarray, h_fn: HFn,
             pair: tuple[np.ndarray, np.ndarray] | None = None) -> tuple[np.ndarray, StepInfo]:
        """Filtered action for state x. Updates the commitment.

        pair: optional linear constraints W @ v+ >= w0 on the exact next velocity (the
        drone's halves of the pairwise constraints, pairwise.PairConstraints.build).

        Constraints, per sample k:
          if the current map certifies sample k now (bc_k(x) >= 0): the discrete CBF condition
              bc_k(x+) >= (1 - gamma) bc_k(x)   (smooth approach to the map's boundary);
          otherwise (certified only by the commitment): b_k(x+) >= 0.
        Acceptance (exact, after the QP): every constraint holds and b_k(x+) >= 0 for all k."""
        fp = self.fp
        self._gmax, self._gviol, self._nq = 0.0, 0, 0
        self.t += 1
        a_nom = np.clip(np.asarray(a_nom, float), -self.P.a_lim, self.P.a_lim)
        now = self.certificate(x, h_fn)
        cur = now["bc"] >= 0
        rhs = np.where(cur, (1.0 - fp.gamma) * now["bc"], 0.0)
        W, w0 = pair if pair is not None else (np.zeros((0, 3)), np.zeros(0))
        rhs = np.concatenate([rhs, w0])

        def evaluate(a):
            xn, dv = self.step_state(x, a)
            cn = self.certificate(xn, h_fn)
            g = np.concatenate([np.where(cur, cn["bc"], cn["b"]), W @ xn[3:]])
            G = np.vstack([np.where(cur[:, None], cn["gbc"], cn["gb"])[:, 3:], W]) * dv[None, :]
            ok = bool(np.all(g >= rhs - 1e-9) and np.all(cn["b"] >= -fp.accept_tol))
            return xn, cn, g, G, ok

        best, status, it, a_qp = None, "not run", 0, None
        a_lin = a_nom.copy()
        for it in range(1, fp.max_sqp + 1):
            xn, cn, g, G, ok = evaluate(a_lin)
            if ok:
                best = (a_lin, xn, cn)
                status = "nominal" if it == 1 else status
                break
            a_qp, status = self._solve_qp(a_nom, a_lin, g, G, rhs)
            if a_qp is None:
                break
            a_lin = a_qp
        else:
            xn, cn, g, G, ok = evaluate(a_lin)
            if ok:
                best = (a_lin, xn, cn)
        if best is None and a_qp is not None:
            # norms make the certificate convex in a, so linearisation is optimistic:
            # backtrack from the last QP solution towards the braking action
            a_br = self.brake_action(x)
            for s_ in fp.backtrack:
                a_try = a_br + s_ * (a_qp - a_br)
                xn, cn, g, G, ok = evaluate(a_try)
                if ok:
                    best = (a_try, xn, cn)
                    status = f"backtrack {s_}"
                    break
        if best is None:
            self.last_pair_ok = bool(W.shape[0] == 0 or np.all(W @ self.step_state(x, self.brake_action(x))[0][3:] >= w0 - 1e-9))
            return self.brake_action(x), StepInfo(False, True, status, now["b"], None, it,
                                                  self._gmax, self._gviol, self._nq)
        self.last_pair_ok = True
        a, xn, cn = best
        self.commit = Commitment(self.path.positions(xn), cn["c"], xn.copy(), self.t)
        self.history.append(self.commit)
        return a, StepInfo(True, False, status, now["b"], cn["b"], it, self._gmax, self._gviol, self._nq)
