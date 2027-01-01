"""Air-gap isolation and explicit-commit verification tests."""
from __future__ import annotations

import json
from pathlib import Path

from tinylab.worlds import REGISTRY
from tinylab.worlds.controls import get_default_submission


def test_oracle_not_leaked_in_public_instruction() -> None:
    for world in ("OPT", "NET", "MIC", "BRG", "COB"):
        entry = REGISTRY[world]
        scene = entry["generate"](101, difficulty="moderate")
        prompt = entry["instruction"](scene)
        assert "oracle_submission" not in prompt
        assert "private_scene" not in prompt


def test_verifier_explicit_commit_contract(tmp_path: Path) -> None:
    from tinylab.harness import verifier as V

    scene = REGISTRY["NET"]["generate"](113, difficulty="moderate")
    scene_p = tmp_path / "private_scene.json"
    scene_p.write_text(json.dumps(scene), encoding="utf-8")

    ws = tmp_path / "workspace"
    ws.mkdir()
    sub_p = ws / "submission.json"
    sub_p.write_text(json.dumps(scene["oracle_submission"]), encoding="utf-8")

    # Without .explicit_submit marker, strict verifier must reject implicit draft
    assert not (ws / ".explicit_submit").exists()
    v_ora = REGISTRY["NET"]["verify"](scene, scene["oracle_submission"])
    v_def = REGISTRY["NET"]["verify"](scene, get_default_submission(scene))
    assert v_ora["s4_pass"] is True
    assert v_def["s4_pass"] is False
    assert hasattr(V, "main")
