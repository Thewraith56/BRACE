"""Episode runner and metrics.

Two conventions are supported:
  * GCBF+ (default): agents keep moving after a collision; an agent is unsafe if it
    collides at any of the T+1 visited states, and finished if it is ever within 2r of
    its goal. safe / finish / success rates as in gcbfplus/test.py.
  * UNISON (stop_on_collision=True): a colliding agent stops for the rest of the episode;
    counts of collided, reached and timed-out agents are reported.
Both conventions report the same per-agent record, so either set of metrics can be
computed from one run.
"""
from __future__ import annotations

import os
import pickle
import time
from dataclasses import dataclass, field
from typing import Callable

import numpy as np

from ..env.linear_drone import LinearDroneEnv, Scene

Controller = Callable[[LinearDroneEnv, np.ndarray], np.ndarray]


def nominal_controller(env: LinearDroneEnv, x: np.ndarray) -> np.ndarray:
    return env.u_ref(x)


@dataclass
class EpisodeResult:
    collided_agent: np.ndarray      # (N,) bool: ever in agent-agent collision
    collided_obs: np.ndarray        # (N,) bool: ever in agent-obstacle collision
    first_collision: np.ndarray     # (N,) int step, -1 if never
    reached: np.ndarray             # (N,) bool: ever within 2r of goal
    first_reach: np.ndarray         # (N,) int step, -1 if never
    min_clear_agent: np.ndarray     # (N,) min signed clearance to other agents (m)
    min_clear_obs: np.ndarray       # (N,) min signed clearance to obstacles (m)
    steps: int
    ctrl_ms_per_step: float
    traj: np.ndarray | None = None  # (T+1, N, 6) if recorded
    meta: dict = field(default_factory=dict)

    @property
    def unsafe(self) -> np.ndarray:
        return self.collided_agent | self.collided_obs

    def gcbf_rates(self) -> dict:
        safe = 1 - self.unsafe.mean()
        finish = self.reached.mean()
        success = ((~self.unsafe) & self.reached).mean()
        return {"safe": safe, "finish": finish, "success": success}

    def unison_counts(self) -> dict:
        success = (~self.unsafe) & self.reached
        return {"success": int(success.sum()), "collided": int(self.unsafe.sum()),
                "timed_out": int(((~self.unsafe) & ~self.reached).sum())}


class EpisodeSuspended(Exception):
    """Raised when an episode stops at its deadline after saving a checkpoint (resume later)."""


@dataclass
class Checkpoint:
    """Resumable episodes: the whole episode state (environment,
    controller, monitor accumulators) is pickled to `path` every `every` steps and when the wall
    clock passes `deadline` (unix time; then EpisodeSuspended is raised). If `path` exists when the
    episode starts, it continues from there; the result equals an uninterrupted run. After a resume,
    `env` and `controller` hold the restored objects (use them for the episode's audit)."""
    path: str
    every: int = 50
    deadline: float | None = None
    env: object = None
    controller: object = None
    resumed_from: int = 0

    def save(self, state: dict) -> None:
        tmp = self.path + ".tmp"
        with open(tmp, "wb") as f:
            pickle.dump(state, f, protocol=pickle.HIGHEST_PROTOCOL)
        os.replace(tmp, self.path)


def run_episode(env: LinearDroneEnv, scene: Scene, controller: Controller = nominal_controller,
                max_step: int | None = None, stop_on_collision: bool = False,
                stop_when_all_done: bool = False, record: bool = False,
                checkpoint: Checkpoint | None = None) -> EpisodeResult:
    T = max_step or env.p.max_step
    x = env.reset_from(scene)
    n = env.n
    col_a = np.zeros(n, bool)
    col_o = np.zeros(n, bool)
    first_col = np.full(n, -1)
    reached = np.zeros(n, bool)
    first_reach = np.full(n, -1)
    mca = np.full(n, np.inf)
    mco = np.full(n, np.inf)
    traj = [x.copy()] if record else None
    ctrl_time = 0.0
    t_start = 1
    if checkpoint is not None and os.path.exists(checkpoint.path):
        with open(checkpoint.path, "rb") as f:
            st = pickle.load(f)
        env, controller = st["env"], st["controller"]
        col_a, col_o, first_col, reached, first_reach, mca, mco = (st[k] for k in (
            "col_a", "col_o", "first_col", "reached", "first_reach", "mca", "mco"))
        traj, ctrl_time, t_start = st["traj"], st["ctrl_time"], st["t"] + 1
        checkpoint.env, checkpoint.controller, checkpoint.resumed_from = env, controller, st["t"]

    def monitor(t):
        nonlocal col_a, col_o, reached, mca, mco
        aa, ao = env.collision_mask()
        new_col = (aa | ao) & ~(col_a | col_o)
        first_col[new_col] = t
        col_a |= aa
        col_o |= ao
        fin = env.finish_mask()
        new_fin = fin & ~reached
        first_reach[new_fin] = t
        reached |= fin
        ca, co = env.clearance()
        mca = np.minimum(mca, ca)
        mco = np.minimum(mco, co)

    def snapshot(t):
        return {"t": t, "env": env, "controller": controller, "col_a": col_a, "col_o": col_o,
                "first_col": first_col, "reached": reached, "first_reach": first_reach, "mca": mca,
                "mco": mco, "traj": traj, "ctrl_time": ctrl_time}

    if t_start == 1:
        monitor(0)
    steps = t_start - 1
    for t in range(t_start, T + 1):
        t0 = time.perf_counter()
        a = controller(env, env.x.copy())
        ctrl_time += time.perf_counter() - t0
        if stop_on_collision:
            stopped = col_a | col_o
            x_new = env.step_states(env.x, a)
            x_new[stopped] = env.x[stopped]
            x_new[stopped, 3:] = 0.0
            env.x = x_new
            env.t += 1
        else:
            env.step(a)
        steps = t
        if record:
            traj.append(env.x.copy())
        monitor(t)
        if stop_when_all_done and np.all(reached | col_a | col_o):
            break
        if checkpoint is not None and t < T:
            late = checkpoint.deadline is not None and time.time() > checkpoint.deadline
            if late or t % checkpoint.every == 0:
                checkpoint.save(snapshot(t))
            if late:
                raise EpisodeSuspended(f"stopped at step {t} of {T}; state saved to {checkpoint.path}")
    if checkpoint is not None:
        checkpoint.env, checkpoint.controller = env, controller
        if os.path.exists(checkpoint.path):
            os.remove(checkpoint.path)

    return EpisodeResult(col_a, col_o, first_col, reached, first_reach, mca, mco, steps,
                         1000.0 * ctrl_time / max(steps, 1),
                         np.stack(traj) if record else None, dict(scene.meta))


def summarize(results: list[EpisodeResult]) -> dict:
    """Pooled agent-level rates (GCBF+) and counts (UNISON) over episodes."""
    unsafe = np.concatenate([r.unsafe for r in results])
    reached = np.concatenate([r.reached for r in results])
    per_epi = np.array([[r.gcbf_rates()[k] for k in ("safe", "finish", "success")] for r in results])
    return {
        "episodes": len(results),
        "agents": int(unsafe.size),
        "safe_rate": float(1 - unsafe.mean()),
        "finish_rate": float(reached.mean()),
        "success_rate": float(((~unsafe) & reached).mean()),
        "safe_std_over_epi": float(per_epi[:, 0].std()),
        "success_std_over_epi": float(per_epi[:, 2].std()),
        "collided_agents": int(unsafe.sum()),
        "collided_with_agent": int(np.concatenate([r.collided_agent for r in results]).sum()),
        "collided_with_obstacle": int(np.concatenate([r.collided_obs for r in results]).sum()),
        "timed_out_agents": int(((~unsafe) & ~reached).sum()),
        "ctrl_ms_per_step": float(np.mean([r.ctrl_ms_per_step for r in results])),
    }
