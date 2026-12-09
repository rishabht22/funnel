"""Paired seeds (common random numbers) that depend only on (base seed, episode id).

Random numbers for episode k come from fixed-size blocks: block b of stream s is drawn from
`default_rng([base_seed, stream_key(s), b])`, and episode k uses row k % BLOCK of block
k // BLOCK. So the draw for episode k never depends on the design, the batch size or the
episode's position in the batch.
"""

from __future__ import annotations

import zlib
from functools import lru_cache

import numpy as np
from numpy.typing import NDArray

BLOCK = 4096


def stream_key(stream: str) -> int:
    return zlib.crc32(stream.encode("utf-8"))


@lru_cache(maxsize=256)
def _block(base_seed: int, stream: str, block: int, dim: int, kind: str) -> NDArray[np.float64]:
    rng = np.random.default_rng([base_seed, stream_key(stream), block, dim])
    out = rng.standard_normal((BLOCK, dim)) if kind == "normal" else rng.random((BLOCK, dim))
    out.setflags(write=False)
    return out


def _rows(base_seed: int, stream: str, ids: NDArray[np.int64], dim: int, kind: str):
    ids = np.asarray(ids, dtype=np.int64)
    if ids.ndim != 1 or (ids < 0).any():
        raise ValueError("Episode ids must be a 1-D array of non-negative integers.")
    out = np.empty((len(ids), dim))
    blocks = ids // BLOCK
    for b in np.unique(blocks):
        mask = blocks == b
        out[mask] = _block(base_seed, stream, int(b), dim, kind)[ids[mask] % BLOCK]
    return out


def episode_seed(base_seed: int, episode_id: int, purpose: str) -> int:
    """An integer seed for simulators that take one seed per episode (e.g. reset seeds)."""
    seq = np.random.SeedSequence([base_seed, episode_id, stream_key(purpose)])
    return int(seq.generate_state(1, dtype=np.uint32)[0])


class PairedNoise:
    """Per-episode random numbers for a batch of episode ids under one base seed."""

    def __init__(self, base_seed: int, episode_ids: NDArray[np.int64], prefix: str = ""):
        self.base_seed = int(base_seed)
        self.episode_ids = np.asarray(episode_ids, dtype=np.int64)
        self.prefix = prefix

    def at_step(self, t: int) -> PairedNoise:
        """Independent streams for control step t of the same episodes."""
        return PairedNoise(self.base_seed, self.episode_ids, f"{self.prefix}t{t}/")

    def normal(self, stream: str, dim: int) -> NDArray[np.float64]:
        return _rows(self.base_seed, self.prefix + stream, self.episode_ids, dim, "normal")

    def uniform(self, stream: str, dim: int, low: float = 0.0, high: float = 1.0):
        u = _rows(self.base_seed, self.prefix + stream, self.episode_ids, dim, "u")
        return low + (high - low) * u

    def __len__(self) -> int:
        return len(self.episode_ids)
