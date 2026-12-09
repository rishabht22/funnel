"""Supply inert visual descriptors when state-only PhysX runs without a renderer."""

from collections.abc import Iterator
from contextlib import contextmanager
from unittest.mock import patch

import gymnasium as gym
import sapien
from sapien.wrapper import urdf_loader


class _UnusedVisual:
    """Accept render properties that are never consumed in a physics-only scene."""

    def __init__(self, *args, **kwargs):
        pass


@contextmanager
def headless_visuals() -> Iterator[None]:
    """Keep rendering disabled while constructing the unchanged collision model."""
    # SAPIEN constructs material descriptors during loading even with no RenderSystem.
    # ManiSkill's CPU builders omit the render components when render_backend='none'.
    with (
        patch.object(sapien.render, "RenderMaterial", _UnusedVisual),
        patch.object(sapien.render, "RenderTexture2D", _UnusedVisual),
        patch.object(sapien.pysapien.render, "RenderMaterial", _UnusedVisual),
        patch.object(urdf_loader, "RenderMaterial", _UnusedVisual),
        patch.object(urdf_loader, "RenderTexture2D", _UnusedVisual),
    ):
        yield


class HeadlessReset(gym.Wrapper):
    """Apply the visual shim during resets that can rebuild the scene."""

    def reset(self, *, seed: int | None = None, options: dict | None = None) -> tuple:
        with headless_visuals():
            return self.env.reset(seed=seed, options=options)
