"""H-0154 (#457): a stored row whose names or values LizyML cannot read.

Acceptance criteria 1 to 4, 12, 13 and 15, through every reader of a stored
study. ``assert_refused`` also holds criteria 10 (the texts, under three digit
limits) and 11 (nothing changes).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from optuna.distributions import IntDistribution

from lizyml.core.exceptions import ErrorCode, LizyMLError
from tests.test_tuning._resume_helpers import url
from tests.test_tuning._unreadable_helpers import (
    ALL_STATES,
    EDGE,
    LONG,
    OVER_DEFAULT,
    STEPPED,
    add_raw_value,
    add_row,
    assert_refused,
    assert_rows_readable,
    canonical,
    declare,
    edit_attr,
    estimate,
    memory_study,
    reopen,
    restore,
    stepped_study,
)
from tests.test_tuning._waiting_helpers import full_snapshot, resume, round_1

INT = IntDistribution(0, 9)
NAN = float("nan")
INF = float("inf")

NAMES: dict[str, dict[Any, Any]] = {
    "mixed": {7: 1, "unrouted": 2},
    "641_digits": {LONG: 1},
    "4301_digits": {OVER_DEFAULT: 1},
}
OFF_GRID = {"bad": "bad", "none": None, "inf": INF, "nan": NAN}


# ---------------------------------------------------------------------------
# Criteria 1 and 3: names
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("state", ALL_STATES)
@pytest.mark.parametrize("names", NAMES)
def test_a_name_that_is_not_a_str_is_inconsistent(
    names: str, state: str, tmp_path: Path
) -> None:
    storage, cfg = memory_study(tmp_path)
    params = NAMES[names]
    add_row(storage, state, params, dict.fromkeys(params, INT))
    reason = assert_refused(storage, cfg, waiting=state == "WAITING")
    assert "trial 2 " in reason
    assert "unrouted" not in reason  # the names are not written


# ---------------------------------------------------------------------------
# Criteria 2, 3 and 13: values off the recorded grid
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("state", ALL_STATES)
@pytest.mark.parametrize("value", OFF_GRID)
def test_a_value_the_grid_cannot_read_is_inconsistent(
    value: str, state: str, tmp_path: Path
) -> None:
    storage, cfg = stepped_study(tmp_path)
    add_row(storage, state, {"feature_fraction": OFF_GRID[value]})
    reason = assert_refused(storage, cfg, waiting=state == "WAITING")
    assert "trial 2 " in reason and "round 2" in reason
    assert "Error" in reason  # the type of what the reading raised


def test_a_best_row_off_the_grid_of_a_completed_study_is_inconsistent(
    tmp_path: Path,
) -> None:
    """``restore_tuning`` reads the best row of a ``completed`` study."""
    storage, cfg = stepped_study(tmp_path)
    add_row(storage, "COMPLETE", {"feature_fraction": "bad"}, value=-1e9)
    edit_attr(
        storage,
        "lizyml:round:2:end",
        lambda end: end.update(status="completed", best_after=["float", -1e9]),
    )
    assert_refused(storage, cfg)


@pytest.mark.parametrize("state", ["WAITING", "FAIL"])
def test_a_value_off_the_grid_in_sqlite_is_inconsistent(
    state: str, tmp_path: Path
) -> None:
    storage, cfg = round_1(tmp_path, storage=url(tmp_path))
    declare(storage, cfg, STEPPED, "feature_fraction")
    add_row(storage, state, {"feature_fraction": "bad"})
    assert_refused(storage, cfg, waiting=state == "WAITING")


# ---------------------------------------------------------------------------
# Criterion 4: a WAITING row in an open round
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("budget", [0, 3], ids=["no_trial", "trials_left"])
def test_an_open_rounds_waiting_row_off_the_grid_is_inconsistent(
    budget: int, tmp_path: Path
) -> None:
    storage, cfg = stepped_study(tmp_path)
    add_row(storage, "WAITING", {"feature_fraction": "bad"})
    edit_attr(storage, "lizyml:round:2", lambda r: r["budget"].update(n_trials=budget))
    reopen(storage, 2)
    before = canonical(full_snapshot(storage))
    for n_trials in (None, budget):
        with pytest.raises(LizyMLError) as info:
            resume(storage, cfg, n_trials=n_trials)
        assert info.value.code is ErrorCode.CONFIG_INVALID
        assert info.value.context["state"] == "inconsistent"
    # An argument that differs from the record is refused while planning.
    with pytest.raises(LizyMLError) as info:
        resume(storage, cfg, n_trials=budget + 1)
    assert info.value.code is ErrorCode.CONFIG_INVALID
    assert "state" not in info.value.context
    assert "n_trials" in info.value.user_message
    assert canonical(full_snapshot(storage)) == before


# ---------------------------------------------------------------------------
# Criterion 15: an int of more than 640 digits as a value
# ---------------------------------------------------------------------------

DIMS: dict[str, tuple[str, dict[str, Any]]] = {
    "model": ("feature_fraction", {"type": "float", "low": 0.5, "high": 1.0}),
    "smart": (
        "min_data_in_leaf_ratio",
        {"type": "float", "low": 0.01, "high": 0.2, "category": "smart"},
    ),
    "stepped": ("feature_fraction", STEPPED),
    "categorical": (
        "feature_fraction",
        {"type": "categorical", "choices": [0.5, 0.75]},
    ),
}


@pytest.mark.parametrize("state", ["WAITING", "FAIL"])
@pytest.mark.parametrize("value", [LONG, OVER_DEFAULT], ids=["641", "4301"])
@pytest.mark.parametrize("dim", DIMS)
def test_a_value_above_640_digits_is_inconsistent(
    dim: str, value: int, state: str, tmp_path: Path
) -> None:
    name, spec = DIMS[dim]
    storage, cfg = stepped_study(tmp_path, spec, name)
    add_raw_value(storage, state, name, value)
    reason = assert_refused(storage, cfg, waiting=state == "WAITING")
    assert "trial 2 " in reason and name in reason
    assert f"<int of {value.bit_length()} bits>" in reason


@pytest.mark.parametrize("state", ["WAITING", "FAIL"])
@pytest.mark.parametrize("dim", DIMS)
def test_control_a_value_of_640_digits_keeps_the_state(
    dim: str, state: str, tmp_path: Path
) -> None:
    name, spec = DIMS[dim]
    storage, _ = stepped_study(tmp_path, spec, name)
    add_raw_value(storage, state, name, EDGE)
    assert_rows_readable(storage, "failed")


# ---------------------------------------------------------------------------
# Criterion 12: controls
# ---------------------------------------------------------------------------

READABLE = {
    **{("stepped", str(v)): v for v in ("0.6", True, 7.0)},
    **{
        (dim, str(v)): v
        for dim in ("model", "categorical")
        for v in ("bad", None, INF, NAN, "0.6", True, 7.0)
    },
}


@pytest.mark.parametrize("state", ["FAIL", "COMPLETE"])
@pytest.mark.parametrize("case", READABLE, ids="-".join)
def test_control_a_readable_value_keeps_the_state_and_the_resume(
    case: tuple[str, str], state: str, tmp_path: Path
) -> None:
    name, spec = DIMS[case[0]]
    storage, cfg = stepped_study(tmp_path, spec, name)
    add_row(storage, state, {name: READABLE[case]})
    assert_rows_readable(storage, "failed")
    with pytest.raises(LizyMLError) as info:
        restore(storage, cfg)
    assert info.value.code is ErrorCode.TUNING_FAILED
    estimate(storage, cfg)
    resume(storage, cfg, n_trials=1)
    assert_rows_readable(storage, "completed")


def test_control_str_names_outside_the_space_keep_their_reason(
    tmp_path: Path,
) -> None:
    storage, cfg = memory_study(tmp_path)
    add_row(storage, "FAIL", {"unrouted": 1})
    reason = assert_refused(storage, cfg)
    assert reason == "trial parameters with no route: ['unrouted']"
