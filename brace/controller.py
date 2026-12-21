"""Multi-drone controller: shared belief maps, braking-backup CBF filters, pairwise constraints,
sub-goal planners, and the post-episode audits.

Map pipeline: every control step the map forgets, takes one
CG relaxation step and solves its local window around the drone (boundary 'glob'); every
map_every-th step (3, ~11 Hz) it also scans, labels and adds the scan. The drone's h is
h = -(mu + beta kappa sigma), with kappa the window-sigma inflation (1.1).

The controller never reads ground truth. audit_filter() checks the stored commitments against
ground truth after the episode: an E-event is a step whose committed braking path (dense,
between steps and at rest included) has a point within r of an obstacle.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .backup import BackupParams
from .env.geometry import sdf_all
from .env.linear_drone import LinearDroneEnv, Scene
from .filter import BackupFilter, FilterParams, StepInfo
from .pairwise import PairConstraints, PairParams, dense_pair_distance
from .subgoal3d import SubgoalParams, SubgoalPlanner, cruise_action
from .labelling3d import LabelParams, label_scan
from .map3d import BeliefMap, Lattice, MapParams, scan_increment


@dataclass
class ControllerParams:
    kappa: float = 1.1           # window sigma inflation 
    map_every: int = 3           # scan / map update period, control steps
    prune_every: int = 30
    relax_iters: int = 1


def audit_filter(filt: BackupFilter, scene: Scene, r: float, dense_step: float = 0.05,
                 horizon: float = 12.0) -> dict:
    path = filt.path
    taus = np.arange(0.0, horizon + 1e-9, dense_step)
    e_steps, min_clear = [], np.inf
    for c in filt.history[1:]:                            # [0] is the initial known-free ball
        Z = np.vstack([path.positions(c.state, taus), path.rest_point(c.state)[None]])
        d = sdf_all(Z, scene.obs_centers, scene.obs_radii, scene.capsules, scene.boxes) - r
        min_clear = min(min_clear, float(d.min()))
        if d.min() <= 0:
            e_steps.append(c.step)
    return {"e_events": len(e_steps), "e_event_steps": e_steps[:20], "committed_paths": len(filt.history) - 1,
            "min_committed_clearance": min_clear}


def sharing_radius(env_params, D_sep: float, factor: float = 1.5) -> float:
    """R_c from the design condition: 1.5 x (both stopping distances + D_sep + one step of
    travel of each drone), with worst-case speeds (|v_j| = v_lim per axis)."""
    from .backup import BrakingPath
    path = BrakingPath(env_params)
    stop = env_params.v_lim * float(np.linalg.norm(path.D_inf))
    step = env_params.dt * env_params.v_lim * np.sqrt(3.0)
    return factor * (2 * stop + D_sep + 2 * step)


@dataclass
class MultiParams:
    R_safe: float = 0.375        # pairwise constraints
    R_share: float = 1.0         # scan sharing 
    # F5 degraded sensing; defaults = FROZEN
    scan_period: int | None = None   # LiDAR scans every scan_period steps; None: at each map update
    noise_e: float = 0.0             # hit noise U[-e, e]^3 (m)
    noise_seed: int = 0              # episode seed; the noise rng is seeded (noise_seed, step, drone)


class MultiController:
    """N drones, each with its own map (own + neighbours' scans within R_share) and filter
    (obstacles + pairwise half-constraints against neighbours within R_safe).

    Each drone uses only: its own scans, increments broadcast by drones within R_share at the
    scan step, and the broadcast states (p_j, v_j) of drones within R_safe."""

    def __init__(self, env: LinearDroneEnv, mp: MapParams | None = None, lp: LabelParams | None = None,
                 bp: BackupParams | None = None, fp: FilterParams | None = None,
                 cp: ControllerParams | None = None, pp: PairParams | None = None,
                 mup: MultiParams | None = None, lattice: Lattice | None = None,
                 sp: SubgoalParams | None = None):
        self.env = env
        self.n = env.n
        self.mp = mp or MapParams()
        self.lp = lp or LabelParams()
        self.cp = cp or ControllerParams()
        self.mup = mup or MultiParams()
        self.lat = lattice or Lattice(self.mp)
        self.maps = [BeliefMap(self.lat) for _ in range(self.n)]
        self.filters = [BackupFilter(env.p, bp, fp) for _ in range(self.n)]
        self.pairs = PairConstraints(self.filters[0].path, env.p.drone_radius, pp)
        # optional sub-goal layer (None: the goal is fed straight to the LQR)
        self.planners = None if sp is None else [
            SubgoalPlanner(self.filters[0].path, self.filters[0].fp.L_h, env.p.drone_radius,
                           env.p.area_size, sp) for _ in range(self.n)]
        self.t = 0
        self.infos: list[list[StepInfo]] = [[] for _ in range(self.n)]
        self.pair_gap = np.zeros(self.n, int)        # braked while braking broke its pair half
        self.n_neighbour_steps = 0
        self.shared_increments = 0      # increments received from other drones (sum over drones)
        self.scan_steps = 0
        self.recovery_steps = 0
        self._latest = None          # F5: newest scans [(step, p, dirs, d, hit)] per drone
        self._added_t = -1
        self._started = False

    def h_fn(self, i: int):
        bm = self.maps[i]
        k = self.mp.beta * self.cp.kappa

        def f(Z):
            q = bm.query(Z)
            return -(q["mu"] + k * q["sigma"]), -(q["grad_mu"] + k * q["grad_sigma"])
        return f

    def _update_maps(self, xs: np.ndarray, near: np.ndarray):
        cp = self.cp
        incs = None
        mup = self.mup
        if mup.scan_period is None:
            if self.t % cp.map_every == 0:                       # FROZEN: scan at each map update
                incs = []
                self.scan_steps += 1
                for i in range(self.n):
                    p, dirs, d, hit = self._scan(i, xs)
                    pts, y = label_scan(p, dirs, d, hit, self.lp)
                    incs.append(scan_increment(self.lat, pts, y))
        else:
            if self.t % mup.scan_period == 0:                    # F5: the LiDAR scans on its own clock
                self._latest = [(self.t, *self._scan(i, xs)) for i in range(self.n)]
            if self.t % cp.map_every == 0 and self._latest is not None and self._latest[0][0] > self._added_t:
                incs = []                                        # newest scan not yet added (maybe stale)
                self.scan_steps += 1
                for (t_s, p, dirs, d, hit) in self._latest:
                    pts, y = label_scan(p, dirs, d, hit, self.lp)
                    incs.append(scan_increment(self.lat, pts, y))
                self._added_t = self._latest[0][0]
        for i, bm in enumerate(self.maps):
            bm.forget()
            if incs is not None:
                js = np.nonzero(near[i])[0]
                bm.add([incs[j] for j in js])
                self.shared_increments += len(js) - 1
            if cp.prune_every and self.t % cp.prune_every == cp.prune_every - 1:
                bm.prune()
            bm.relax(cp.relax_iters)
            bm.solve(xs[i, :3], boundary="glob")

    def _scan(self, i: int, xs: np.ndarray):
        """Drone i's scan: (position, ray directions, ranges, hit flags), with F5 hit noise if set."""
        p = xs[i, :3].copy()
        d, hit = self.env.scan(i)
        dirs = self.env.ray_dirs
        e = self.mup.noise_e
        if e > 0:
            rng = np.random.default_rng([int(self.mup.noise_seed), int(self.t), int(i)])
            q = p + dirs * d[:, None] + rng.uniform(-e, e, size=dirs.shape)
            v = q - p
            dn = np.linalg.norm(v, axis=1)
            dirs = np.where(hit[:, None], v / np.maximum(dn, 1e-12)[:, None], dirs)
            d = np.where(hit, dn, d)
        return p, dirs, d, hit

    def __call__(self, env: LinearDroneEnv, xs: np.ndarray) -> np.ndarray:
        if not self._started:
            for i, f in enumerate(self.filters):
                f.reset(xs[i])
            self._started = True
        pos = xs[:, :3]
        dist = np.linalg.norm(pos[:, None] - pos[None], axis=-1)
        near = dist <= self.mup.R_safe                                      # includes self
        self._update_maps(xs, dist <= self.mup.R_share)
        goals = env.scene.goals
        if self.planners is not None:
            targets = np.zeros_like(goals)
            for i, pl in enumerate(self.planners):
                used = []

                def factory(i=i, used=used):
                    self.maps[i].solve(xs[i, :3], q_reach=pl.sp.plan_reach, boundary="glob")
                    used.append(True)
                    return self.h_fn(i)
                targets[i] = pl.step(xs[i, :3], goals[i], factory)
                if used:                                  # back to the control window
                    self.maps[i].solve(xs[i, :3], boundary="glob")
            goals = targets
        a_nom = env.u_ref(xs, goals)
        if self.planners is not None:
            sp = self.planners[0].sp
            for i, pl in enumerate(self.planners):
                if sp.cruise and not pl.target_is_goal:
                    a_nom[i] = cruise_action(xs[i], goals[i], env.p)
                if sp.recovery:
                    h, g = self.h_fn(i)(xs[i:i + 1, :3])
                    if h[0] < 0:
                        gn = np.linalg.norm(g[0])
                        if gn > 1e-12:
                            a_nom[i] = g[0] / gn
                            self.recovery_steps += 1
        out = np.zeros((self.n, 3))
        for i in range(self.n):
            nb = [xs[j] for j in np.nonzero(near[i])[0] if j != i]
            self.n_neighbour_steps += len(nb)
            W, w0, _ = self.pairs.build(xs[i], nb)
            a, info = self.filters[i].step(xs[i], a_nom[i], self.h_fn(i), (W, w0))
            if info.braked and not self.filters[i].last_pair_ok:
                self.pair_gap[i] += 1
            self.infos[i].append(info)
            out[i] = a
        self.t += 1
        return out

    def stats(self) -> dict:
        inf = [x for li in self.infos for x in li]
        return {
            "drone_steps": len(inf),
            "brake_steps": int(sum(i.braked for i in inf)),
            "qp_infeasible": int(sum("infeasible" in i.qp_status for i in inf)),
            "nominal_steps": int(sum(i.qp_status == "nominal" for i in inf)),
            "grad_h_max": float(max((i.grad_max for i in inf), default=0.0)),
            "grad_h_violations": int(sum(i.grad_viol for i in inf)),
            "pair_gap_steps": int(self.pair_gap.sum()),
            "neighbour_steps": int(self.n_neighbour_steps),
            "shared_increments": int(self.shared_increments),
            "shared_per_drone_scan": self.shared_increments / max(self.n * self.scan_steps, 1),
            "shared_per_drone_step": self.shared_increments / max(self.n * self.t, 1),
            "subgoal_plans": int(sum(p.n_plans for p in self.planners)) if self.planners else 0,
            "subgoal_fallbacks": int(sum(p.n_fallback for p in self.planners)) if self.planners else 0,
            "recovery_steps": int(self.recovery_steps),
        }


def audit_pairs(path, traj: np.ndarray, D_sep: float, r: float, R_c: float,
                dense_step: float = 0.05, horizon: float = 12.0) -> dict:
    """Pairwise check of the joint braking paths at every visited state (ground-truth states).

    pair E-event: two drones whose braking paths (both braking from that state) come within
    2r; margin violation: within D_sep. Counted over (step, pair) with the pair within R_c."""
    taus = np.arange(0.0, horizon + 1e-9, dense_step)
    T, n = traj.shape[0], traj.shape[1]
    e_pair, margin, min_d = 0, 0, np.inf
    for t in range(T):
        xs = traj[t]
        for i in range(n):
            for j in range(i + 1, n):
                if np.linalg.norm(xs[i, :3] - xs[j, :3]) > R_c:
                    continue
                d = dense_pair_distance(path, xs[i], xs[j], taus)
                min_d = min(min_d, d)
                e_pair += int(d < 2 * r)
                margin += int(d < D_sep)
    return {"pair_e_events": e_pair, "pair_margin_violations": margin, "min_pair_braking_distance": min_d}
