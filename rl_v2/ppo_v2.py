"""Clean PyTorch PPO actor-critic, GAE, clipped surrogate update, and checkpoint loader for rl_v2."""
from __future__ import annotations

from pathlib import Path
import numpy as np
import torch
import torch.nn as nn


def mlp(inp: int, out: int, hidden: int = 256, layers: int = 2, out_gain: float = 1.0) -> nn.Sequential:
    mods: list[nn.Module] = []
    d = inp
    for _ in range(layers):
        lin = nn.Linear(d, hidden)
        nn.init.orthogonal_(lin.weight, np.sqrt(2.0))
        nn.init.zeros_(lin.bias)
        mods.extend([lin, nn.Tanh()])
        d = hidden
    last = nn.Linear(d, out)
    nn.init.orthogonal_(last.weight, out_gain)
    nn.init.zeros_(last.bias)
    mods.append(last)
    return nn.Sequential(*mods)


class ActorCriticV2(nn.Module):
    """Separate actor and critic MLPs (34 -> 256 -> 256 -> 5, ~150k params, <0.3 ms CPU inference)."""

    def __init__(self, obs_dim: int = 34, act_dim: int = 5, hidden: int = 256, init_std: float = 0.5):
        super().__init__()
        self.obs_dim = obs_dim
        self.act_dim = act_dim
        self.hidden = hidden
        self.actor = mlp(obs_dim, act_dim, hidden, out_gain=0.01)
        self.critic = mlp(obs_dim, 1, hidden, out_gain=1.0)
        self.log_std = nn.Parameter(torch.full((act_dim,), float(np.log(init_std))))

    def dist(self, obs: torch.Tensor) -> torch.distributions.Normal:
        return torch.distributions.Normal(self.actor(obs), self.log_std.exp().clamp(0.08, 2.0))

    def value(self, obs: torch.Tensor) -> torch.Tensor:
        return self.critic(obs).squeeze(-1)

    @torch.no_grad()
    def act(self, obs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        d = self.dist(obs)
        a = d.sample()
        return a, d.log_prob(a).sum(-1), self.value(obs)


def compute_gae(rew: np.ndarray, val: np.ndarray, val_next: np.ndarray, done: np.ndarray, gamma: float = 0.99, lam: float = 0.95):
    """Generalized Advantage Estimation on (T, N) arrays.
    Caller sets val_next[t] = 0 on physical termination and V(final_obs) on time truncation."""
    T = rew.shape[0]
    delta = rew + gamma * val_next - val
    adv = np.zeros_like(rew)
    last = np.zeros_like(rew[0])
    for t in reversed(range(T)):
        last = delta[t] + gamma * lam * (1.0 - done[t]) * last
        adv[t] = last
    return adv, adv + val


def ppo_update(
    ac: ActorCriticV2,
    opt: torch.optim.Optimizer,
    batch: dict[str, torch.Tensor],
    epochs: int = 10,
    minibatches: int = 8,
    clip: float = 0.2,
    vf_coef: float = 0.5,
    ent_coef: float = 0.0,
    max_grad: float = 0.5,
    target_kl: float = 0.03,
) -> dict[str, float]:
    n = batch["obs"].shape[0]
    mb = max(1, n // minibatches)
    stats = {"pg": 0.0, "vf": 0.0, "ent": 0.0, "kl": 0.0, "clipfrac": 0.0, "steps": 0}
    for _ in range(epochs):
        perm = torch.randperm(n, device=batch["obs"].device)
        for i in range(minibatches):
            idx = perm[i * mb : (i + 1) * mb]
            d = ac.dist(batch["obs"][idx])
            logp = d.log_prob(batch["act"][idx]).sum(-1)
            log_ratio = logp - batch["logp"][idx]
            ratio = log_ratio.exp()
            adv = batch["adv"][idx]
            adv = (adv - adv.mean()) / (adv.std() + 1e-8)
            pg = -torch.min(ratio * adv, ratio.clamp(1.0 - clip, 1.0 + clip) * adv).mean()
            v = ac.value(batch["obs"][idx])
            vf = 0.5 * (v - batch["ret"][idx]).pow(2).mean()
            ent = d.entropy().sum(-1).mean()
            loss = pg + vf_coef * vf - ent_coef * ent
            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite PPO loss encountered: pg={pg.item()}, vf={vf.item()}")
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(ac.parameters(), max_grad)
            opt.step()
            with torch.no_grad():
                kl = ((ratio - 1.0) - log_ratio).mean()
                stats["pg"] += pg.item()
                stats["vf"] += vf.item()
                stats["ent"] += ent.item()
                stats["kl"] += kl.item()
                stats["clipfrac"] += ((ratio - 1.0).abs() > clip).float().mean().item()
                stats["steps"] += 1
        if stats["kl"] / max(1, stats["steps"]) > target_kl:
            break
    k = max(1, stats.pop("steps"))
    return {key: val / k for key, val in stats.items()}


def load_controller_v2(path: str | Path) -> ActorCriticV2:
    ck = torch.load(path, map_location="cpu", weights_only=True)
    obs_dim = int(next(v for k, v in ck["model"].items() if k.startswith("actor.0.weight")).shape[1])
    hidden = int(next(v for k, v in ck["model"].items() if k.startswith("actor.0.weight")).shape[0])
    ac = ActorCriticV2(obs_dim=obs_dim, act_dim=5, hidden=hidden)
    ac.load_state_dict(ck["model"])
    ac.act_hist = (obs_dim - 14) // 5
    ac.train_args = ck.get("args", {})
    return ac.eval()


@torch.no_grad()
def controller_action_v2(ac: ActorCriticV2, obs: np.ndarray) -> np.ndarray:
    t = torch.as_tensor(obs[None], dtype=torch.float32)
    return np.clip(ac.actor(t)[0].numpy(), -1.0, 1.0)
