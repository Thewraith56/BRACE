"""NumPy LinearDrone environment matching GCBF+'s implementation (gcbfplus/env/linear_drone.py).

Matches the released code, which differs from equation (49) of the T-RO paper:
    x = [p (3), v (3)],  x_dot = A x + B a
    A: p_dot = v;  v_dot = diag(-1.1, -1.1, -6) v
    B: v_dot += 10 a
    |a_k| <= 1 per axis (action clipped), |v_k| <= 0.5 per axis (state clipped after each step)
    explicit Euler step, dt = 0.03
Sensor: 32 x 16 rays + up + down, range 0.5 (= comm_radius), keep the 16 nearest hits;
GCBF+ further ignores hits farther than comm_radius - 0.1 = 0.4 m when building its graph.
Safety (collision_mask): ||p_i - p_j|| < 2r, or ||p_i - c|| <= R_obs + r.
Reaching (finish_mask): ||p_i - g_i|| < 2r.  r = 0.05.
Obstacles: n_obs spheres, centres U[0, L]^3, radii U[0.075, 0.15] (obs_len_range / 2).
Starts/goals: sequential rejection sampling as in get_node_goal_rng (min_dist = 4r),
including its quirk that not-yet-placed agents sit at the origin and count in the
distance check. Our RNG stream differs from JAX's; for identical scenes, load GCBF+
scenes exported by scripts/export_gcbf_scenes.py via reset_from().
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.linalg import expm, inv, solve_discrete_are

from .geometry import NO_BOXES, NO_CAPS, scan_primitives, sdf_boxes, sdf_capsules
from .lidar import gcbf_returns, ray_directions, scan


@dataclass
class LinearDroneParams:
    drone_radius: float = 0.05
    comm_radius: float = 0.5
    n_beams: int = 32           # GCBF+ "n_rays": rays per ring; 16 rings + up + down = 514 rays
    max_returns: int = 16       # GCBF+ keeps the 16 nearest hits
    obs_len_range: tuple = (0.15, 0.3)   # diameter range; radius = half
    n_obs: int = 8
    area_size: float = 2.0
    dt: float = 0.03
    max_step: int = 256
    v_lim: float = 0.5
    a_lim: float = 1.0
    damping: tuple = (1.1, 1.1, 6.0)
    gain: float = 10.0
    max_travel: float | None = None


@dataclass
class Scene:
    obs_centers: np.ndarray                 # (M, 3)
    obs_radii: np.ndarray                   # (M,)
    starts: np.ndarray                      # (N, 3)
    goals: np.ndarray                       # (N, 3)
    meta: dict = field(default_factory=dict)
    capsules: np.ndarray = field(default_factory=lambda: NO_CAPS.copy())   # (K, 7) [a, b, rho]
    boxes: np.ndarray = field(default_factory=lambda: NO_BOXES.copy())     # (B, 6) [centre, half]

    @property
    def has_primitives(self) -> bool:
        """True if the scene has obstacles other than spheres (F2, F3)."""
        return self.capsules.shape[0] > 0 or self.boxes.shape[0] > 0


class LinearDroneEnv:
    def __init__(self, num_agents: int, params: LinearDroneParams | None = None):
        self.n = num_agents
        self.p = params or LinearDroneParams()
        P = self.p
        self.A = np.zeros((6, 6))
        self.A[0, 3] = self.A[1, 4] = self.A[2, 5] = 1.0
        self.A[3, 3], self.A[4, 4], self.A[5, 5] = (-P.damping[0], -P.damping[1], -P.damping[2])
        self.B = np.zeros((6, 3))
        self.B[3, 0] = self.B[4, 1] = self.B[5, 2] = P.gain
        # Nominal LQR exactly as GCBF+: discrete A, but the continuous B.
        Q = np.diag([5e1, 5e1, 5e1, 1.0, 1.0, 1.0])
        R = np.eye(3)
        Ad = expm(self.A * P.dt)
        X = solve_discrete_are(Ad, self.B, Q, R)
        self.K_lqr = inv(self.B.T @ X @ self.B + R) @ (self.B.T @ X @ Ad)
        self.ray_dirs = ray_directions(P.n_beams)
        self.scene: Scene | None = None
        self.x = np.zeros((num_agents, 6))
        self.t = 0

    # ------------------------------------------------------------------ scenes
    def sample_scene(self, rng: np.random.Generator) -> Scene:
        P = self.p
        L = P.area_size
        centers = rng.uniform(0.0, L, size=(P.n_obs, 3))
        radii = rng.uniform(P.obs_len_range[0] / 2, P.obs_len_range[1] / 2, size=P.n_obs)
        min_dist = 4 * P.drone_radius
        max_iter = 1024

        def inside(pt, r):
            return centers.shape[0] > 0 and bool(np.any(np.linalg.norm(pt - centers, axis=1) <= radii + r))

        while True:  # restart from scratch if any agent or goal fails (as GCBF+ does)
            states = np.zeros((self.n, 3))
            goals = np.zeros((self.n, 3))
            ok = True
            for i in range(self.n):
                for it in range(max_iter + 1):
                    cand = rng.uniform(0.0, L, size=3)
                    if np.linalg.norm(states - cand, axis=1).min() > min_dist and not inside(cand, min_dist):
                        break
                else:
                    ok = False
                if not ok:
                    break
                states[i] = cand
                for it in range(max_iter + 1):
                    if P.max_travel is None:
                        g = rng.uniform(0.0, L, size=3)
                        too_long = False
                    else:
                        g = rng.uniform(-P.max_travel, P.max_travel, size=3) + cand
                        too_long = np.linalg.norm(g - cand) > P.max_travel
                    outside = np.any(g < 0) or np.any(g > L)
                    if (np.linalg.norm(goals - g, axis=1).min() > min_dist and not inside(g, min_dist)
                            and not outside and not too_long):
                        break
                else:
                    ok = False
                if not ok:
                    break
                goals[i] = g
            if ok:
                return Scene(centers, radii, states, goals)

    def reset(self, rng: np.random.Generator) -> np.ndarray:
        return self.reset_from(self.sample_scene(rng))

    def reset_from(self, scene: Scene) -> np.ndarray:
        self.scene = scene
        self.x = np.zeros((self.n, 6))
        self.x[:, :3] = scene.starts
        self.t = 0
        return self.x.copy()

    # ---------------------------------------------------------------- dynamics
    def clip_action(self, a: np.ndarray) -> np.ndarray:
        return np.clip(a, -self.p.a_lim, self.p.a_lim)

    def xdot(self, x: np.ndarray, a: np.ndarray) -> np.ndarray:
        return x @ self.A.T + a @ self.B.T

    def step_states(self, x: np.ndarray, a: np.ndarray) -> np.ndarray:
        """One GCBF+ step: clip action, explicit Euler, clip velocity."""
        a = self.clip_action(a)
        xn = x + self.xdot(x, a) * self.p.dt
        xn[:, 3:] = np.clip(xn[:, 3:], -self.p.v_lim, self.p.v_lim)
        return xn

    def step(self, a: np.ndarray) -> np.ndarray:
        self.x = self.step_states(self.x, a)
        self.t += 1
        return self.x.copy()

    # ------------------------------------------------------------- nominal u
    def u_ref(self, x: np.ndarray | None = None, goals: np.ndarray | None = None) -> np.ndarray:
        """GCBF+'s nominal controller: LQR on (goal - agent), error clipped to comm_radius."""
        x = self.x if x is None else x
        goals = self.scene.goals if goals is None else goals
        g6 = np.concatenate([goals, np.zeros_like(goals)], axis=1)
        err = g6 - x
        nrm = np.linalg.norm(err, axis=1, keepdims=True)
        err_max = np.abs(err / nrm * self.p.comm_radius)
        err = np.clip(err, -err_max, err_max)
        return self.clip_action(err @ self.K_lqr.T)

    # ----------------------------------------------------------------- sensing
    def scan(self, i: int) -> tuple[np.ndarray, np.ndarray]:
        """Clean per-ray scan of agent i: (ranges d (R,), hit flags (R,))."""
        s = self.scene
        d, hit = scan(self.x[i, :3], s.obs_centers, s.obs_radii, self.ray_dirs, self.p.comm_radius)
        if s.has_primitives:
            d2, hit2 = scan_primitives(self.x[i, :3], s.capsules, s.boxes, self.ray_dirs, self.p.comm_radius)
            d, hit = np.minimum(d, d2), hit | hit2
        return d, hit

    def gcbf_lidar(self, i: int) -> np.ndarray:
        """GCBF+'s LiDAR output for agent i (max_returns hit points).

        Sphere-only scenes: GCBF+'s exact output. Scenes with capsules or boxes: the
        max_returns nearest hits from the clean scan, with missed rays placed at full range
        (GCBF+ ignores returns beyond comm_radius - 0.1 either way, so only hits matter).
        """
        s = self.scene
        if s.has_primitives:
            d, hit = self.scan(i)
            key = np.where(hit, d, np.inf)
            order = np.argsort(key, kind="stable")[:self.p.max_returns]
            return self.x[i, :3][None, :] + self.ray_dirs[order] * d[order, None]
        return gcbf_returns(self.x[i, :3], s.obs_centers, s.obs_radii,
                            self.p.n_beams, self.p.comm_radius, self.p.max_returns)

    # -------------------------------------------------------------- monitoring
    def collision_mask(self, x: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
        """(agent-agent collision, agent-obstacle collision) per agent, GCBF+ definitions."""
        x = self.x if x is None else x
        pos = x[:, :3]
        r = self.p.drone_radius
        d = np.linalg.norm(pos[:, None] - pos[None], axis=-1) + np.eye(self.n) * (2 * r + 1)
        aa = (d < 2 * r).any(axis=1)
        s = self.scene
        if s.obs_centers.shape[0]:
            ao = (np.linalg.norm(pos[:, None] - s.obs_centers[None], axis=-1) <= s.obs_radii[None] + r).any(axis=1)
        else:
            ao = np.zeros(self.n, dtype=bool)
        if s.has_primitives:
            dp = np.concatenate([sdf_capsules(pos, s.capsules), sdf_boxes(pos, s.boxes)], axis=1)
            ao = ao | (dp <= r).any(axis=1)
        return aa, ao

    def finish_mask(self, x: np.ndarray | None = None) -> np.ndarray:
        x = self.x if x is None else x
        return np.linalg.norm(x[:, :3] - self.scene.goals, axis=1) < 2 * self.p.drone_radius

    def clearance(self, x: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
        """Signed clearances per agent: (min over others ||p_i-p_j|| - 2r, min over obstacles dist - r)."""
        x = self.x if x is None else x
        pos = x[:, :3]
        r = self.p.drone_radius
        d = np.linalg.norm(pos[:, None] - pos[None], axis=-1) + np.eye(self.n) * 1e6
        ca = d.min(axis=1) - 2 * r
        s = self.scene
        if s.obs_centers.shape[0]:
            co = (np.linalg.norm(pos[:, None] - s.obs_centers[None], axis=-1) - s.obs_radii[None]).min(axis=1) - r
        else:
            co = np.full(self.n, np.inf)
        if s.has_primitives:
            dp = np.concatenate([sdf_capsules(pos, s.capsules), sdf_boxes(pos, s.boxes)], axis=1)
            co = np.minimum(co, dp.min(axis=1) - r)
        return ca, co
