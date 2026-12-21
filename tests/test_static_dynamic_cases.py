"""The ``static_dynamic_cases`` task set: four tasks on which one member
of the portfolio wins (case A) and four on which a two-stage schedule
wins (case B).

Each row carries two study tags, ``case`` and ``winner``, as extra
columns. They must not reach the factories, so every task keeps the
hash it has in the sweep stores that the selection read.
"""

from __future__ import annotations

from importlib import resources

import bbob_jax
import pytest
from omegaconf import OmegaConf

from l2co_tasks import base_landscape, create_tasks_experimentdata

_NAME = "static_dynamic_cases"
_MEMBERS = {"crfmnes", "mr15ga", "rprop", "lbfgs"}

# Task id in the sweep stores, case and winner of each task
# (vault files/switch-dynamics/20261209-mjt/selection.json).
_EXPECTED = {
    "7c3ddc63567da7d3": ("A", "crfmnes"),
    "709d9917146a0d92": ("A", "mr15ga"),
    "e5f7ff28fab3cd0e": ("A", "rprop"),
    "54a986551dd77419": ("A", "lbfgs"),
    "918faf44268901de": ("B", "lbfgs:0.25 -> crfmnes"),
    "c2149962c402b749": ("B", "crfmnes:0.1 -> lbfgs"),
    "45ff1a67ec5fd9b6": ("B", "mr15ga:0.1 -> rprop"),
    "785dc0ae6202b227": ("B", "lbfgs:0.5 -> mr15ga"),
}


def _config():
    text = (
        resources.files("l2co_tasks.conf.tasks")
        .joinpath(f"{_NAME}.yaml")
        .read_text(encoding="utf-8")
    )
    return OmegaConf.create(text)


def _rows() -> list[dict]:
    parts = OmegaConf.to_container(_config())["parts"]
    return [row for part in parts for row in part["input_data"]]


def _stages(winner: str) -> list[tuple[str, float | None]]:
    """``"a:0.25 -> b"`` as ``[("a", 0.25), ("b", None)]``."""
    out = []
    for stage in winner.split(" -> "):
        member, _, fraction = stage.partition(":")
        out.append((member, float(fraction) if fraction else None))
    return out


def test_winners_are_members_or_two_stage_schedules():
    rows = _rows()
    assert len(rows) == 8
    for row in rows:
        stages = _stages(row["winner"])
        assert {m for m, _ in stages} <= _MEMBERS
        assert stages[-1][1] is None
        assert all(0 < f < 1 for _, f in stages[:-1])
        if row["case"] == "A":
            assert len(stages) == 1
        else:
            assert row["case"] == "B"
            assert len(stages) == 2
            assert stages[0][0] != stages[1][0]


def test_case_a_covers_each_member_once():
    winners = [r["winner"] for r in _rows() if r["case"] == "A"]
    assert sorted(winners) == sorted(_MEMBERS)


def test_case_b_schedules_differ_and_cover_both_directions():
    pairs = [
        tuple(m for m, _ in _stages(r["winner"]))
        for r in _rows()
        if r["case"] == "B"
    ]
    assert len(set(pairs)) == len(pairs) == 4
    population = {"crfmnes", "mr15ga"}
    firsts = {first in population for first, _ in pairs}
    assert firsts == {True, False}


def test_tasks_lie_on_different_base_landscapes():
    bases = [base_landscape(r["fn_name"]) for r in _rows()]
    assert len(set(bases)) == len(bases)


@pytest.mark.requires_f3dasm
@pytest.mark.skipif(
    not hasattr(bbob_jax, "bbob_noisy_registry"),
    reason="installed bbob-jax predates the BBOB-noisy suite",
)
def test_tasks_keep_their_sweep_store_hashes(tmp_path):
    data = create_tasks_experimentdata(config=_config(), project_dir=tmp_path)
    got = {}
    for _, sample in data:
        tags = sample.input_data
        got[sample.output_data["task"].hash] = (tags["case"], tags["winner"])
    assert got == _EXPECTED
