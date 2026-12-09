"""Check that the package and its planned modules import."""

from importlib import import_module

import pytest


@pytest.mark.parametrize(
    "module_name",
    [
        "funnel",
        "funnel.analysis",
        "funnel.envs",
        "funnel.eval",
        "funnel.fixtures",
        "funnel.optim",
        "funnel.optim.baselines",
        "funnel.optim.sseo",
        "funnel.toy",
        "funnel.training",
    ],
)
def test_package_imports(module_name: str) -> None:
    assert import_module(module_name).__name__ == module_name
