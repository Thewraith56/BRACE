"""Deterministic 3D sub-goal layer.

Every `period` steps each drone picks a sub-goal that replaces its goal in the nominal LQR:

  candidates  two shells (r_in, r_out) x n_dirs Fibonacci-sphere directions, plus the goal if
              within r_out; clipped to the arena box [r, L - r]^3
  feasible    h >= h_sg at n_seg points of the segment from the drone to the candidate, and the
              braking path from the candidate at the largest velocity along that direction is
              certified-free on the current map (h(p_k) - L_h r_k >= 0 for all samples)
  score       |candidate - goal| + w_rev * (recorded positions within r_rev of the candidate)
  choice      lowest-score feasible candidate; none feasible -> the goal (a fallback)

Positions are recorded every `hist_stride` steps, the last `hist_len` kept. Candidates are
checked in score order in batches, stopping at the first batch containing a feasible one,
which selects the same candidate as checking all of them.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .backup import BrakingPath


@dataclass
class SubgoalParams:
    r_in: float = 0.2            # 0.4 x sensing range
    r_out: float = 0.4           # 0.8 x sensing range
    n_dirs: int = 48
    n_seg: int = 6
    h_sg: float = 0.05           # selection rule 3 picks from {0, 0.05, 0.1}
    w_rev: float = 0.3
    r_rev: float = 0.15
    period: int = 17             # 0.51 s
    hist_stride: int = 17
    hist_len: int = 24           # 12 s
    plan_reach: float = 0.46     # planning window reach: r_out + braking distance + margin
    batch: int = 8
    cruise: bool = False         # 2026-12-07 correction: fly to a sub-goal at cruise speed (see
                                 # cruise_action); the LQR only when the target is the final goal
    recovery: bool = False       # 2026-12-07: nominal = unit(+grad h) while h(own position) < 0
    clip_margin: float | None = None   # candidates clipped to [m, L - m]^3; None = r; FROZEN sets 0
                                       # (the arena itself), so a goal at the edge is never moved.
    # 2026-12-08 F4 search fix (off unless set). (a) stall-triggered lateral commitment
    stall: bool = False
    stall_window: int = 67       # steps (2 s at dt = 0.03)
    stall_dist: float = 0.1      # m of progress towards the goal expected per window
    w_dir: float = 1.0           # penalty for candidates whose lateral component opposes l
    # (b) long-horizon coverage memory
    w_cov: float = 0.0           # score += w_cov x decayed visit count of the candidate's cell
    cov_cell: float = 0.25       # m
    cov_tau: float = 20.0        # s, visits decay as exp(-age / tau)
    dt: float = 0.03


def fibonacci_sphere(n: int) -> np.ndarray:
    i = np.arange(n) + 0.5
    z = 1 - 2 * i / n
    rad = np.sqrt(1 - z ** 2)
    phi = np.pi * (3 - np.sqrt(5)) * i
    return np.stack([rad * np.cos(phi), rad * np.sin(phi), z], 1)


class SubgoalPlanner:
    """One drone's sub-goal state and planner."""

    def __init__(self, path: BrakingPath, L_h: float, r: float, arena: float = 2.0,
                 sp: SubgoalParams | None = None):
        self.sp = sp or SubgoalParams()
        self.path = path
        self.L_h = L_h
        cm = r if self.sp.clip_margin is None else self.sp.clip_margin
        self.lo, self.hi = cm, arena - cm
        self.dirs = fibonacci_sphere(self.sp.n_dirs)
        self.hist: list[np.ndarray] = []
        self.t = 0
        self.target: np.ndarray | None = None
        self.target_is_goal = True
        self.n_plans = 0
        self.n_fallback = 0
        self.n_goal_chosen = 0
        # F4 search fix state
        self.dgoal: list[float] = []
        self.lat_dir: np.ndarray | None = None      # committed lateral direction l
        self.d_commit = 0.0                         # distance to goal when committed
        self.t_check = 0                            # start of the current lateral-progress window
        self.p_check = None
        self.n_stalls = 0
        self.n_flips = 0
        self.cov: dict[tuple, list[int]] = {}        # cell -> record steps

    def candidates(self, p: np.ndarray, goal: np.ndarray) -> tuple[np.ndarray, int]:
        sp = self.sp
        c = np.concatenate([p + sp.r_in * self.dirs, p + sp.r_out * self.dirs])
        goal_in = np.linalg.norm(goal - p) <= sp.r_out
        if goal_in:
            c = np.vstack([goal[None], c])
        return np.clip(c, self.lo, self.hi), int(goal_in)

    @staticmethod
    def lateral(v: np.ndarray, u: np.ndarray) -> np.ndarray:
        """Component of v (..., 3) perpendicular to the unit goal direction u."""
        return v - (v @ u)[..., None] * u

    def coverage(self, cands: np.ndarray) -> np.ndarray:
        sp = self.sp
        keys = np.floor(cands / sp.cov_cell).astype(int)
        out = np.zeros(cands.shape[0])
        for k, key in enumerate(map(tuple, keys)):
            ts = self.cov.get(key)
            if ts:
                out[k] = np.exp(-(self.t - np.array(ts)) * sp.dt / sp.cov_tau).sum()
        return out

    def scores(self, cands: np.ndarray, goal: np.ndarray, p: np.ndarray | None = None) -> np.ndarray:
        sp = self.sp
        s = np.linalg.norm(cands - goal, axis=1)
        if self.hist:
            H = np.array(self.hist)
            s = s + sp.w_rev * (np.linalg.norm(cands[:, None] - H[None], axis=-1) < sp.r_rev).sum(1)
        if sp.w_cov > 0:
            s = s + sp.w_cov * self.coverage(cands)
        if self.lat_dir is not None and p is not None:
            u = (goal - p) / max(np.linalg.norm(goal - p), 1e-9)
            opp = self.lateral(cands - p, u) @ self.lat_dir < -1e-9
            s = s + sp.w_dir * opp
        return s

    def feasible(self, p: np.ndarray, cands: np.ndarray, h_fn) -> np.ndarray:
        """Feasibility of each candidate (C,)."""
        sp = self.sp
        C = cands.shape[0]
        f = np.arange(1, sp.n_seg + 1) / sp.n_seg
        seg = p[None, None] + f[None, :, None] * (cands - p)[:, None]          # (C, S, 3)
        u = cands - p
        un = np.abs(u).max(axis=1, keepdims=True)
        v = np.where(un > 1e-12, self.path.v_lim * u / np.maximum(un, 1e-12), 0.0)
        K = self.path.taus.size
        brk = cands[:, None] + self.path.Dk[None] * v[:, None]                 # (C, K, 3)
        rad = np.array([self.path.radii(np.concatenate([np.zeros(3), vi]))[0] for vi in v])  # (C, K)
        Z = np.concatenate([seg.reshape(-1, 3), brk.reshape(-1, 3)])
        h, _ = h_fn(Z)
        hs = h[:C * sp.n_seg].reshape(C, sp.n_seg)
        hb = h[C * sp.n_seg:].reshape(C, K)
        return np.all(hs >= sp.h_sg, axis=1) & np.all(hb - self.L_h * rad >= 0, axis=1)

    def plan(self, p: np.ndarray, goal: np.ndarray, h_fn) -> tuple[np.ndarray, bool]:
        cands, goal_in = self.candidates(p, goal)
        order = np.argsort(self.scores(cands, goal, p), kind="stable")
        for a in range(0, order.size, self.sp.batch):
            idx = order[a:a + self.sp.batch]
            ok = self.feasible(p, cands[idx], h_fn)
            if ok.any():
                k = idx[int(np.argmax(ok))]
                self.n_goal_chosen += int(goal_in and k == 0)
                return cands[k], True
        return goal.copy(), False

    def step(self, p: np.ndarray, goal: np.ndarray, h_fn_factory) -> np.ndarray:
        """Call once per control step. h_fn_factory() prepares the map for planning (wide
        window) and returns h_fn; it is only called on re-plan steps."""
        sp = self.sp
        if self.t % sp.hist_stride == 0:
            self.hist.append(p.copy())
            self.hist = self.hist[-sp.hist_len:]
            if sp.w_cov > 0:
                self.cov.setdefault(tuple(np.floor(p / sp.cov_cell).astype(int)), []).append(self.t)
        d = float(np.linalg.norm(goal - p))
        self.dgoal.append(d)
        replan = self.t % sp.period == 0 or self.target is None
        onset = False
        if sp.stall:
            W = sp.stall_window
            if self.lat_dir is None:
                # (a) stall: less than stall_dist of progress over the last window
                if len(self.dgoal) > W and self.dgoal[-1 - W] - d < sp.stall_dist and d > sp.r_out:
                    onset = replan = True
            else:
                if d < self.d_commit - sp.stall_dist:          # progress resumed: reset
                    self.lat_dir = None
                    self.dgoal = [d]
                elif self.t - self.t_check >= W:
                    # no lateral progress along l over a window (e.g. at the arena's edge): flip l
                    if (p - self.p_check) @ self.lat_dir < sp.stall_dist:
                        self.lat_dir = -self.lat_dir
                        self.n_flips += 1
                        replan = True
                    self.t_check, self.p_check = self.t, p.copy()
        if replan:
            self.target, ok = self.plan(p, goal, h_fn_factory())
            self.target_is_goal = bool(np.allclose(self.target, goal))
            self.n_plans += 1
            self.n_fallback += int(not ok)
            if onset:
                # commit to the lateral side of the best feasible candidate
                u = (goal - p) / max(d, 1e-9)
                lv = self.lateral(self.target - p, u)
                if np.linalg.norm(lv) < 1e-6:                  # straight at the goal: a fixed perpendicular
                    lv = np.cross(u, [0.0, 0.0, 1.0])
                    if np.linalg.norm(lv) < 1e-6:
                        lv = np.cross(u, [1.0, 0.0, 0.0])
                self.lat_dir = lv / np.linalg.norm(lv)
                self.d_commit = d
                self.t_check, self.p_check = self.t, p.copy()
                self.n_stalls += 1
                self.target, ok = self.plan(p, goal, h_fn_factory())   # re-plan with the penalty
                self.target_is_goal = bool(np.allclose(self.target, goal))
        self.t += 1
        return self.target


def cruise_action(x: np.ndarray, target: np.ndarray, params) -> np.ndarray:
    """Nominal action towards a sub-goal at cruise speed: velocity command
    v_cmd = v_max * unit(target - p) (|v_cmd| = v_lim), tracked in one step where the action
    limits allow: a = ((v_cmd - v) / dt + k v) / g, clipped to |a_j| <= a_lim."""
    d = target - x[:3]
    nd = np.linalg.norm(d)
    v_cmd = params.v_lim * d / nd if nd > 1e-9 else np.zeros(3)
    k = np.asarray(params.damping)
    a = ((v_cmd - x[3:]) / params.dt + k * x[3:]) / params.gain
    return np.clip(a, -params.a_lim, params.a_lim)
