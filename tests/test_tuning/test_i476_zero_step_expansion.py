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
from lizyml.core.tuning_codec import encode_scalar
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


@pytest.mark.parametrize("call", CALLS)
@pytest.mark.parametrize(
    ("step", "edge"), [(0.0, "upper"), (-0.0, "lower"), (0.0, None), (-0.1, None)]
)
def test_the_other_dimensions_still_expand_before_the_refusal(
    step: float, edge: str | None, call: str, tmp_path: Path
) -> None:
    """An earlier dimension whose off-grid edge the expansion moves is no refusal.

    The stored ``num_leaves`` has the best value at a ``high`` off its grid; the
    expansion puts it on the grid, so the refusal names the unusable step.
    """
    storage, cfg = _study(tmp_path, "learning_rate", step, edge=edge)
    best = study_of(storage).best_trial.params["num_leaves"]

    def edit(record: Any) -> None:
        dims = {d["name"]: d for d in record["effective"]}
        off_grid = {
            **dims["num_leaves"],
            "low": ["int", best - 1],
            "high": ["int", best],
            "step": ["int", best - 1],
            "log": False,
        }
        record["effective"] = [off_grid, dims["learning_rate"]]

    edit_attr(storage, ROUND_2, edit)
    before = full_snapshot(storage)

    with pytest.raises(LizyMLError) as info:
        CALLS[call](storage, cfg)

    assert info.value.code is ErrorCode.CONFIG_INVALID
    assert info.value.context["reason"] == "step_not_positive"
    assert info.value.context["dim"] == "learning_rate"
    assert full_snapshot(storage) == before


@pytest.mark.parametrize("call", CALLS)
@pytest.mark.parametrize("zero_first", [True, False])
def test_an_expansion_of_the_same_name_leaves_the_zero_step_dimension(
    zero_first: bool, call: str, tmp_path: Path
) -> None:
    """Two stored entries share a name; only the one without a step expands.

    Widened by the other entry's expansion, the zero-step entry would be past
    the largest float and refused for its range instead of its step.
    """
    storage, cfg = _study(tmp_path, "learning_rate", 0.0, edge="upper")
    best = study_of(storage).best_trial.params["learning_rate"]

    def edit(record: Any) -> None:
        dims = {d["name"]: d for d in record["effective"]}
        none = encode_scalar(None)
        free = {**dims["learning_rate"], "min_allowed": none, "max_allowed": none}
        zero = {**free, "low": ["float", -1e308], "high": ["float", best]}
        plain = {
            **free,
            "low": ["float", best],
            "high": ["float", 1.5e308],
            "step": none,
        }
        pair = [zero, plain] if zero_first else [plain, zero]
        record["effective"] = [*pair, dims["num_leaves"]]

    edit_attr(storage, ROUND_2, edit)
    assert read_study_lineage(storage, "s").state == "failed"
    before = full_snapshot(storage)

    with pytest.raises(LizyMLError) as info:
        CALLS[call](storage, cfg)

    assert info.value.code is ErrorCode.CONFIG_INVALID
    assert info.value.context["reason"] == "step_not_positive"
    assert info.value.context["dim"] == "learning_rate"
    assert full_snapshot(storage) == before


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
