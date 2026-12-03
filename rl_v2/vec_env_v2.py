"""Multiprocess vectorized wrapper for CN2DirectGraspEnv with online curriculum dr_scale updates."""
from __future__ import annotations

import multiprocessing as mp
import numpy as np


def _worker(pipe, n_envs: int, seed: int, kwargs: dict) -> None:
    from rl_v2.env_cn2 import CN2DirectGraspEnv

    envs = [CN2DirectGraspEnv(**kwargs, seed=seed + i) for i in range(n_envs)]
    rets = [0.0] * n_envs
    lens = [0] * n_envs
    try:
        while True:
            cmd, payload = pipe.recv()
            if cmd == "reset":
                obs = np.stack([e.reset()[0] for e in envs])
                rets = [0.0] * n_envs
                lens = [0] * n_envs
                pipe.send(obs)
            elif cmd == "set_dr_scale":
                for e in envs:
                    e.set_dr_scale(float(payload))
                pipe.send(True)
            elif cmd == "step":
                obs_l, rew_l, term_l, trunc_l, fobs_l, eps = [], [], [], [], [], []
                for i, (e, a) in enumerate(zip(envs, payload)):
                    o, r, te, tr, info = e.step(a)
                    rets[i] += r
                    lens[i] += 1
                    fobs = o
                    if te or tr:
                        eps.append(
                            {
                                "ret": rets[i],
                                "length": lens[i],
                                "success": bool(info["is_success"]),
                                "latency": int(info["latency"]),
                                "grasp_tilt_deg": float(info["grasp_tilt_deg"]),
                                "elbow_sat_ratio": float(info["elbow_sat_ratio"]),
                                "wrist_clip_ratio": float(info["wrist_clip_ratio"]),
                            }
                        )
                        o, _ = e.reset()
                        rets[i] = 0.0
                        lens[i] = 0
                    obs_l.append(o)
                    rew_l.append(r)
                    term_l.append(te)
                    trunc_l.append(tr)
                    fobs_l.append(fobs)
                pipe.send(
                    (
                        np.stack(obs_l),
                        np.asarray(rew_l, dtype=np.float32),
                        np.asarray(term_l, dtype=bool),
                        np.asarray(trunc_l, dtype=bool),
                        np.stack(fobs_l),
                        eps,
                    )
                )
            elif cmd == "close":
                for e in envs:
                    e.close()
                break
    finally:
        pipe.close()


class VecCN2Env:
    """N_workers x envs_per_worker parallel CN2DirectGraspEnv pool."""

    def __init__(self, workers: int = 8, envs_per_worker: int = 4, seed: int = 0, **env_kwargs):
        self.workers = int(workers)
        self.envs_per_worker = int(envs_per_worker)
        self.n_envs = self.workers * self.envs_per_worker
        act_hist = int(env_kwargs.get("act_hist", 4))
        self.obs_dim = 14 + 5 * act_hist
        self.act_dim = 5

        ctx = mp.get_context("spawn")
        self._pipes = []
        self._procs = []
        for w in range(self.workers):
            parent, child = ctx.Pipe()
            p = ctx.Process(target=_worker, args=(child, self.envs_per_worker, seed + 1000 * w, env_kwargs), daemon=True)
            p.start()
            child.close()
            self._pipes.append(parent)
            self._procs.append(p)

    def reset(self) -> np.ndarray:
        for pipe in self._pipes:
            pipe.send(("reset", None))
        return np.concatenate([pipe.recv() for pipe in self._pipes], axis=0)

    def set_dr_scale(self, scale: float) -> None:
        for pipe in self._pipes:
            pipe.send(("set_dr_scale", float(scale)))
        for pipe in self._pipes:
            pipe.recv()

    def step(self, actions: np.ndarray):
        k = self.envs_per_worker
        for w, pipe in enumerate(self._pipes):
            pipe.send(("step", actions[w * k : (w + 1) * k]))
        res = [pipe.recv() for pipe in self._pipes]
        obs = np.concatenate([r[0] for r in res], axis=0)
        rew = np.concatenate([r[1] for r in res], axis=0)
        term = np.concatenate([r[2] for r in res], axis=0)
        trunc = np.concatenate([r[3] for r in res], axis=0)
        fobs = np.concatenate([r[4] for r in res], axis=0)
        eps = [e for r in res for e in r[5]]
        return obs, rew, term, trunc, fobs, eps

    def close(self) -> None:
        for pipe in self._pipes:
            try:
                pipe.send(("close", None))
            except Exception:
                pass
        for p in self._procs:
            p.join(timeout=3.0)
            if p.is_alive():
                p.terminate()
