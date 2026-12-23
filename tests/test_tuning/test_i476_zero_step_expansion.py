"""#476: a stored step of 0 is refused, not divided by, when a resume expands.

A resume expands the last round's ``effective`` space before the round's
admission checks its steps, and the expansion divides by the step. LizyML never
records a step of 0; it takes a record that was edited or written by something
else. Here round 2 runs no trial, so no row is read with the edited dimension
and the study's state stays readable (H-0154).
"""

from __future__ import annotations

import contextlib
from pathlib import Path
from typing import Any

import optuna
import pytest

from lizyml import Model
from lizyml.core.exceptions import ErrorCode, LizyMLError
from lizyml.tuning import read_study_lineage
from tests.test_tuning._resume_helpers import frame, space_of
from tests.test_tuning._unreadable_helpers import edit_attr
from tests.test_tuning._waiting_helpers import (
    full_snapshot,
    lineage_of,
    resume,
    round_1,
    study_of,
)

ROUND_2 = "lizyml:round:2"
KINDS = {"learning_rate": "float", "num_leaves": "int"}
#: The width of the edited range above (or on both sides of) the best value.
SPAN = {"learning_rate": 0.04, "num_leaves": 2}


def _study(
    tmp_path: Path, name: str, step: float, *, edge: str | None
) -> tuple[Any, dict[str, Any]]:
    """A study whose round 2 records *name* with *step*, best at *edge*."""
    storage, cfg = round_1(tmp_path, storage=optuna.storages.InMemoryStorage())
    with contextlib.suppress(LizyMLError):  # the round runs no trial
        resume(storage, cfg, n_trials=0)
    kind, span = KINDS[name], SPAN[name]
    best = study_of(storage).best_trial.params[name]

    def edit(record: Any) -> None:
        dim = next(d for d in record["effective"] if d["name"] == name)
        dim.update(
            low=[kind, best if edge == "lower" else best - span],
            high=[kind, best if edge == "upper" else best + span],
            step=[kind, step],
            log=False,
        )

    edit_attr(storage, ROUND_2, edit)
    return storage, cfg


def _estimate(storage: Any, cfg: dict[str, Any]) -> Any:
    return Model(cfg, data=frame()).estimate_tune_memory(
        resume=True, storage=storage, study_name="s", expand_boundary=True
    )


CALLS = {
    "tune": lambda s, c: resume(s, c, n_trials=1, expand_boundary=True),
    "tune_no_trial": lambda s, c: resume(s, c, n_trials=0, expand_boundary=True),
    "estimate": _estimate,
}


@pytest.mark.parametrize("call", CALLS)
@pytest.mark.parametrize("edge", ["lower", "upper"])
@pytest.mark.parametrize(
    ("name", "step"),
    [("learning_rate", 0.0), ("learning_rate", -0.0), ("num_leaves", 0)],
)
def test_an_expanding_resume_refuses_a_zero_step(
    name: str, step: float, edge: str, call: str, tmp_path: Path
) -> None:
    storage, cfg = _study(tmp_path, name, step, edge=edge)
    before = full_snapshot(storage)
    state = read_study_lineage(storage, "s").state

    with pytest.raises(LizyMLError) as info:
        CALLS[call](storage, cfg)

    assert info.value.code is ErrorCode.CONFIG_INVALID
    assert info.value.context["reason"] == "step_not_positive"
    assert info.value.context["dim"] == name
    assert full_snapshot(storage) == before
    assert state == read_study_lineage(storage, "s").state == "failed"


def test_a_space_that_replaces_the_zero_step_still_resumes(tmp_path: Path) -> None:
    """The dimension is declared again, so its stored step is not used."""
    storage, cfg = _study(tmp_path, "learning_rate", 0.0, edge="lower")
    space = space_of(cfg)
    space["learning_rate"] = {**space["learning_rate"], "high": 0.4}

    resume(storage, cfg, n_trials=1, expand_boundary=True, space=space)

    lineage, _ = lineage_of(storage)
    assert lineage.state == "completed"
    effective = {d.name: d for d in lineage.rounds[-1].effective}
    assert effective["learning_rate"].step is None


def test_control_a_positive_step_still_expands(tmp_path: Path) -> None:
    storage, cfg = _study(tmp_path, "num_leaves", 1, edge="upper")
    stored = {d.name: d for d in lineage_of(storage)[0].rounds[-1].effective}

    resume(storage, cfg, n_trials=1, expand_boundary=True)

    effective = {d.name: d for d in lineage_of(storage)[0].rounds[-1].effective}
    assert effective["num_leaves"].high == stored["num_leaves"].high + 2
    assert effective["num_leaves"].step == 1
