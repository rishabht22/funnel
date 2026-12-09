"""Theory-check toy system (PLAN §10.8): point-mass insertion with a movable funnel.

A point mass approaches a hole. Its error at the funnel mouth is a vector in R^d. The funnel
captures the point if the error lies within radius R of the funnel axis, and the design
vector e in [-box, box]^d places that axis (d = 2 is the planar case: lateral offset and
approach angle). Episode success:  || eps - e || <= R.

Policy family (analytic, frozen):
    eps = U (beta_pi + a_pi * s0 + sigma_a * eta)
- U (d x r): a shared orthonormal basis. Every policy's approach errors live in span(U), so
  the error covariance has rank r (the planted rank).
- s0 ~ N(0, I_r): the episode's initial misalignment (reset noise), corrected with gain a_pi.
- eta ~ N(0, I_r): action noise, used only in "sampled" action mode.
- beta_pi: the policy's systematic bias, = sign_pi * m * u_1 + spread * zeta_pi. The conflict
  knob c sets P(sign_pi = -1): c = 0 means everyone is biased the same way, c = 0.5 means half
  left and half right.

Consequences used by the tests and theory checks:
- With paired seeds, the central difference J(e + h v) - J(e - h v) is exactly 0 for every v
  orthogonal to span(U) at any e in span(U) (e.g. e0 = 0), so the sensitivity matrix has
  rank <= r.
- The zero-action policy never reaches the hole (success 0). A uniform-random policy succeeds
  with probability <= vol(ball R) / vol(cube), which is below 2% for the defaults.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from numpy.typing import NDArray
from scipy.stats import chi2, ncx2

from funnel.eval.interfaces import ActionMode, Array, EpisodeOutcomes, Policy
from funnel.eval.seeds import PairedNoise


@dataclass(frozen=True)
class ToyConfig:
    d: int = 5  # design dimension (= error-space dimension)
    r: int = 2  # planted rank of the approach-error covariance
    capture_radius: float = 1.0  # R
    bias_magnitude: float = 0.8  # m
    bias_spread: float = 0.25
    gain_range: tuple[float, float] = (0.35, 0.6)  # a_pi range, divided by sqrt(r)
    action_noise: float = 0.15  # sigma_a, divided by sqrt(r)
    conflict: float = 0.0  # c = P(policy biased the other way along u_1)
    box: float = 1.5  # design box [-box, box]^d
    random_policy_range: float = 3.0  # random policy: eps ~ U[-range, range]^d
    basis_seed: int = 0  # seed of the shared basis U

    def __post_init__(self) -> None:
        if not 1 <= self.r <= self.d:
            raise ValueError("Need 1 <= r <= d.")
        if not 0.0 <= self.conflict <= 1.0:
            raise ValueError("conflict must be in [0, 1].")


def shared_basis(cfg: ToyConfig) -> Array:
    rng = np.random.default_rng([cfg.basis_seed, cfg.d, cfg.r])
    q, _ = np.linalg.qr(rng.normal(size=(cfg.d, cfg.d)))
    return q[:, : cfg.r]


def default_design(cfg: ToyConfig) -> Array:
    return np.zeros(cfg.d)


def cost(e: Array, e0: Array) -> float:
    """C(e, e0): how far the funnel axis moves (Euclidean)."""
    return float(np.linalg.norm(np.asarray(e) - np.asarray(e0)))


def project(e: Array, cfg: ToyConfig, e0: Array | None = None, budget: float | None = None):
    """Project onto the box, then onto the cost ball ||e - e0|| <= budget (both convex)."""
    out = np.clip(np.asarray(e, dtype=float), -cfg.box, cfg.box)
    if budget is not None:
        e0 = default_design(cfg) if e0 is None else e0
        step = out - e0
        norm = np.linalg.norm(step)
        if norm > budget:
            out = e0 + step * (budget / norm)
            out = np.clip(out, -cfg.box, cfg.box)  # still inside the cost ball (convexity)
    return out


@dataclass(frozen=True)
class ToyPolicy:
    """An analytic frozen policy: bias (latent), correction gain and action noise."""

    policy_id: str
    basis: Array
    bias: Array  # latent, shape (r,)
    gain: float
    action_noise: float
    kind: str = "analytic"

    def act(self, obs: Array, rng: PairedNoise, *, deterministic: bool) -> Array:
        """obs: (B, r) initial misalignment. Returns the arrival error eps, shape (B, d)."""
        latent = self.bias + self.gain * obs
        if not deterministic:
            latent = latent + self.action_noise * rng.normal("action", obs.shape[1])
        return latent @ self.basis.T


def exact_success(
    policy: ToyPolicy, designs: Array, cfg: ToyConfig, action_mode: ActionMode = "sampled"
) -> Array:
    """Exact success probability J(pi, e) for each design row (measurement only).

    The latent arrival error is z ~ N(bias, s^2 I_r) with s^2 = gain^2 (+ noise^2 when sampled).
    With c = U^T e and e_perp = e - U c:  ||eps - e||^2 = ||z - c||^2 + ||e_perp||^2, so
    J = P(chi'^2_r(lambda) <= (R^2 - ||e_perp||^2) / s^2) with lambda = ||bias - c||^2 / s^2.
    """
    designs = np.atleast_2d(np.asarray(designs, dtype=float))
    s2 = policy.gain**2 + (policy.action_noise**2 if action_mode == "sampled" else 0.0)
    c = designs @ policy.basis
    perp2 = np.sum((designs - c @ policy.basis.T) ** 2, axis=1)
    room = (cfg.capture_radius**2 - perp2) / s2
    lam = np.sum((policy.bias - c) ** 2, axis=1) / s2
    out = np.where(lam > 0, ncx2.cdf(np.maximum(room, 0), cfg.r, np.maximum(lam, 1e-300)), 0.0)
    out = np.where(lam > 0, out, chi2.cdf(np.maximum(room, 0), cfg.r))
    return np.where(room > 0, out, 0.0)


@dataclass(frozen=True)
class ZeroPolicy:
    """Zero action: the point mass never moves, so it never reaches the hole."""

    d: int
    policy_id: str = "zero"

    def act(self, obs: Array, rng: PairedNoise, *, deterministic: bool) -> Array:
        return np.full((obs.shape[0], self.d), np.inf)


@dataclass(frozen=True)
class RandomPolicy:
    """Uniform-random approach: eps ~ U[-range, range]^d (seeded per episode)."""

    d: int
    half_range: float
    policy_id: str = "random"

    def act(self, obs: Array, rng: PairedNoise, *, deterministic: bool) -> Array:
        return rng.uniform("random_action", self.d, -self.half_range, self.half_range)


@dataclass
class PolicyFamily:
    """The policy distribution P. sample() draws i.i.d. frozen policies."""

    cfg: ToyConfig
    basis: Array = field(init=False)

    def __post_init__(self) -> None:
        self.basis = shared_basis(self.cfg)

    def sample(self, n: int, seed: int, prefix: str = "toy") -> list[ToyPolicy]:
        cfg = self.cfg
        rng = np.random.default_rng(seed)
        scale = 1.0 / np.sqrt(cfg.r)
        out = []
        for i in range(n):
            sign = -1.0 if rng.random() < cfg.conflict else 1.0
            bias = cfg.bias_spread * rng.normal(size=cfg.r)
            bias[0] += sign * cfg.bias_magnitude
            gain = rng.uniform(*cfg.gain_range) * scale
            out.append(
                ToyPolicy(f"{prefix}-{seed}-{i}", self.basis, bias, gain, cfg.action_noise * scale)
            )
        return out


@dataclass(frozen=True)
class ToyBackend:
    """Vectorised NumPy backend with the harness's Backend interface (one-step episodes)."""

    cfg: ToyConfig
    name: str = "toy"

    @property
    def design_dim(self) -> int:
        return self.cfg.d

    def run(
        self,
        policy: Policy,
        designs: Array,
        episode_ids: NDArray[np.int64],
        *,
        base_seed: int,
        action_mode: ActionMode,
    ) -> EpisodeOutcomes:
        designs = np.atleast_2d(np.asarray(designs, dtype=float))
        ids = np.asarray(episode_ids, dtype=np.int64)
        if designs.shape != (len(ids), self.cfg.d):
            raise ValueError("Need one design row (length d) per episode id.")
        rng = PairedNoise(base_seed, ids)
        obs = rng.normal("reset", self.cfg.r)
        eps = policy.act(obs, rng, deterministic=action_mode == "mean")
        with np.errstate(invalid="ignore"):
            success = np.linalg.norm(eps - designs, axis=1) <= self.cfg.capture_radius
        return EpisodeOutcomes(ids, success, success.copy())
