"""Automated constructive witness checks across all 25 TinyLab worlds."""
from __future__ import annotations

import pytest

from tinylab.worlds import DISCIPLINE_MAP, FAMILIES, REGISTRY
from tinylab.worlds.controls import get_default_submission


def test_registry_has_25_worlds_across_6_disciplines() -> None:
    assert len(FAMILIES) == 25
    assert set(FAMILIES) == set(REGISTRY.keys())
    assert len(set(DISCIPLINE_MAP.values())) == 6


@pytest.mark.parametrize("world", FAMILIES)
def test_world_constructive_witness(world: str) -> None:
    entry = REGISTRY[world]
    scene = entry["generate"](101, difficulty="moderate")
    v_ora = entry["verify"](scene, scene["oracle_submission"])
    v_def = entry["verify"](scene, get_default_submission(scene))
    v_blk = entry["verify"](scene, {})
    assert v_ora["s4_pass"] is True, f"{world} oracle failed: {v_ora}"
    assert v_def["s4_pass"] is False, f"{world} default unexpectedly passed"
    assert v_blk["s4_pass"] is False, f"{world} blank unexpectedly passed"
