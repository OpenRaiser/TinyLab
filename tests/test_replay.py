"""Deterministic checks for the counterfactual twin-instrument experiment."""
from __future__ import annotations

import json
from pathlib import Path

from tinylab.replay import instruments as W


def test_design_has_27_twin_pairs_across_3_instruments() -> None:
    raw = json.loads((Path(W.__file__).parent / "design.json").read_text(encoding="utf-8"))
    pairs = raw["design"]["pairs"]
    assert len(pairs) == 27
    inst_ids = {pair[0][0] for pair in pairs}
    assert inst_ids == {0, 1, 2}
    for inst_id in (0, 1, 2):
        assert sum(1 for pair in pairs if pair[0][0] == inst_id) == 9
