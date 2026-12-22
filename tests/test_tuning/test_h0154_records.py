"""H-0154 (#457): a stored record or attribute name LizyML cannot read.

Acceptance criteria 5, 6, 8 and 9, through every reader of a stored study.
``assert_refused`` also holds criteria 10 and 11.
"""

from __future__ import annotations

import copy
from collections.abc import Callable
from pathlib import Path
from typing import Any

import optuna
import pytest

from lizyml import Model
from lizyml.config.loader import load_config
from lizyml.core.exceptions import ErrorCode, LizyMLError
from tests.test_tuning._resume_helpers import fast_config, frame, space_of
from tests.test_tuning._unreadable_helpers import (
    DIGIT_LIMITS,
    EDGE,
    LONG,
    OVER_DEFAULT,
    add_row,
    assert_printable,
    assert_refused,
    assert_rows_readable,
    canonical,
    digit_limit,
    edit_attr,
    estimate,
    float_dim,
    memory_study,
    reopen,
    restore,
    stepped_study,
)
from tests.test_tuning._waiting_helpers import (
    full_snapshot,
    lineage_of,
    resume,
    study_of,
)

STUDY = "lizyml:study"
ROUND = "lizyml:round:1"
END = "lizyml:round:1:end"
STATE_OF = {STUDY: "unreadable", ROUND: "inconsistent", END: "inconsistent"}

Edit = Callable[[Any], None]


def _set(*path: Any) -> Callable[[int], Edit]:
    """An edit that puts a value at *path*, which must exist up to its end."""

    def build(value: int) -> Edit:
        def edit(record: Any) -> None:
            for part in path[:-1]:
                record = record[part]
            record[path[-1]] = value

        return edit

    return build


#: (record, where the int goes)
FIELDS: dict[str, tuple[str, Callable[[int], Edit]]] = {
    "study_schema": (STUDY, _set("schema")),
    "study_created_at": (STUDY, _set("created_at")),
    "study_digest": (STUDY, _set("objective", "digest")),
    "study_element": (STUDY, _set("objective", "elements", "data.values")),
    "study_version": (STUDY, _set("versions", "lizyml")),
    "study_fixed": (STUDY, _set("fixed", "seed")),
    "study_origin_space": (STUDY, _set("origin_space", 0, "low", 1)),
    "study_extra_field": (STUDY, _set("extra")),
    "study_key": (STUDY, lambda value: lambda r: r["fixed"].update({value: 1})),
    "round_round": (ROUND, _set("round")),
    "round_start_trial": (ROUND, _set("start_trial")),
    "round_n_trials": (ROUND, _set("budget", "n_trials")),
    "round_threshold": (ROUND, lambda v: _set("boundary_threshold")(["int", v])),
    "round_best_before": (ROUND, lambda v: _set("best_before")(["int", v])),
    "round_dim": (ROUND, _set("effective", 0, "high", 1)),
    "round_extra_field": (ROUND, lambda v: _set("extra")([{"deep": (0, v)}])),
    "end_status": (END, _set("status")),
    "end_best_after": (END, lambda v: _set("best_after")(["int", v])),
    "end_ended_at": (END, _set("ended_at")),
    "end_extra_field": (END, _set("extra")),
}


# ---------------------------------------------------------------------------
# Criterion 5: an int of more than 640 digits
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("value", [LONG, -OVER_DEFAULT], ids=["641", "-4301"])
@pytest.mark.parametrize("field", FIELDS)
def test_an_int_above_640_digits_in_a_record_is_refused(
    field: str, value: int, tmp_path: Path
) -> None:
    key, build = FIELDS[field]
    storage, cfg = memory_study(tmp_path)
    edit_attr(storage, key, build(value))
    reason = assert_refused(storage, cfg, STATE_OF[key])
    assert reason.startswith(f"{key}: ")
    sign = "-" if value < 0 else ""
    assert f"<{sign}int of {value.bit_length()} bits>" in reason


def test_control_a_budget_of_640_digits_keeps_the_state_and_the_resume(
    tmp_path: Path,
) -> None:
    storage, cfg = memory_study(tmp_path)
    edit_attr(storage, ROUND, _set("budget", "n_trials")(EDGE))
    assert_rows_readable(storage, "completed")
    estimate(storage, cfg)
    restore(storage, cfg)
    resume(storage, cfg, n_trials=1)
    assert_rows_readable(storage, "completed")


# ---------------------------------------------------------------------------
# Criterion 6: records whose decoding raises
# ---------------------------------------------------------------------------


def _mixed_keys(dims: Any) -> None:
    float_dim(dims).update({0: 1, "extra": 1})


def _surrogate(record: Any) -> None:
    record["objective"]["elements"]["data.values"] = "\ud800"


def _cyclic_fixed(record: Any) -> None:
    loop: list[Any] = []
    loop.append(loop)
    record["fixed"]["loop"] = loop


RAISING_RECORDS: dict[str, tuple[str, Edit, str]] = {
    "round_mixed_keys": (ROUND, lambda r: _mixed_keys(r["effective"]), "TypeError"),
    "study_mixed_keys": (STUDY, lambda r: _mixed_keys(r["origin_space"]), "TypeError"),
    "surrogate": (STUDY, _surrogate, "UnicodeEncodeError"),
    "cyclic_fixed": (STUDY, _cyclic_fixed, "RecursionError"),
}


@pytest.mark.parametrize("case", RAISING_RECORDS)
def test_a_record_whose_decoding_raises_is_refused(case: str, tmp_path: Path) -> None:
    key, edit, raised = RAISING_RECORDS[case]
    storage, cfg = memory_study(tmp_path)
    edit_attr(storage, key, edit)
    reason = assert_refused(storage, cfg, STATE_OF[key])
    assert reason.startswith(f"{key}: ") and raised in reason


def _timeout(value: int) -> Edit:
    return lambda record: record["budget"].update(timeout=["int", value])


def test_a_timeout_no_float_holds_is_refused(tmp_path: Path) -> None:
    storage, cfg = memory_study(tmp_path)
    edit_attr(storage, ROUND, _timeout(10**400))
    reason = assert_refused(storage, cfg)
    assert reason.startswith(f"{ROUND}: ") and "timeout" in reason


@pytest.mark.parametrize("n_trials", [None, 2])
def test_an_open_rounds_timeout_no_float_holds_is_refused(
    n_trials: int | None, tmp_path: Path
) -> None:
    storage, cfg = memory_study(tmp_path)
    edit_attr(storage, ROUND, _timeout(10**400))
    reopen(storage, 1)
    before = canonical(full_snapshot(storage))
    reason = assert_refused(storage, cfg)
    assert reason.startswith(f"{ROUND}: ") and "timeout" in reason
    for limit in DIGIT_LIMITS:  # the same arguments as the record's
        with digit_limit(limit):
            with pytest.raises(LizyMLError) as info:
                resume(storage, cfg, n_trials=n_trials)
            assert info.value.code is ErrorCode.CONFIG_INVALID
            assert info.value.context["state"] == "inconsistent"
            assert reason in info.value.user_message
            assert_printable(info.value)
    assert canonical(full_snapshot(storage)) == before


def test_a_timeout_no_float_holds_is_not_written(tmp_path: Path) -> None:
    """An assignment on a built config is not validated, so it can hold one."""
    storage = optuna.storages.InMemoryStorage()
    cfg = load_config(fast_config())
    assert cfg.tuning is not None
    cfg.tuning.optuna.params.timeout = 10**400
    with pytest.raises(LizyMLError) as info:
        Model(cfg, data=frame()).tune(storage=storage, study_name="s")
    assert info.value.code is ErrorCode.CONFIG_INVALID
    assert "timeout" in info.value.user_message
    assert storage.get_all_studies() == []


@pytest.mark.parametrize("is_open", [False, True], ids=["closed", "open"])
def test_control_a_timeout_a_float_holds_keeps_the_state(
    is_open: bool, tmp_path: Path
) -> None:
    storage, cfg = memory_study(tmp_path)
    edit_attr(storage, ROUND, _timeout(10**300))
    if is_open:
        reopen(storage, 1)
    assert_rows_readable(storage, "open" if is_open else "completed")
    resume(storage, cfg, n_trials=2 if is_open else 1)
    assert_rows_readable(storage, "completed")


@pytest.mark.parametrize("field", ["boundary_threshold", "best_before"])
def test_control_other_numbers_no_float_holds_keep_the_state(
    field: str, tmp_path: Path
) -> None:
    """Only ``timeout`` is checked against the ``float`` range."""
    storage, cfg = memory_study(tmp_path)
    edit_attr(storage, ROUND, lambda r: r.update({field: ["int", 10**400]}))
    assert_rows_readable(storage, "completed")
    resume(storage, cfg, n_trials=1)


# --- step -------------------------------------------------------------------


def _step(value: float, name: str | None = None) -> Edit:
    return lambda r: float_dim(r["effective"], name).update(step=["float", value])


def _refused_for_its_step(storage: Any, cfg: dict[str, Any]) -> None:
    """The next round's space is refused, not the study's state."""
    with pytest.raises(LizyMLError) as info:
        resume(storage, cfg, n_trials=1)
    assert info.value.code is ErrorCode.CONFIG_INVALID
    assert info.value.context["reason"] == "step_not_positive"


def test_a_zero_step_that_rows_are_read_with_is_inconsistent(tmp_path: Path) -> None:
    storage, cfg = memory_study(tmp_path)
    edit_attr(storage, ROUND, _step(0.0))
    reason = assert_refused(storage, cfg)
    assert "trial 0 " in reason and "round 1" in reason
    assert "ZeroDivisionError" in reason


def test_a_grid_value_past_the_float_range_is_inconsistent(tmp_path: Path) -> None:
    storage, cfg = stepped_study(tmp_path)
    edit_attr(
        storage,
        "lizyml:round:2",
        lambda r: float_dim(r["effective"], "feature_fraction").update(
            low=["float", -1.7e308], high=["float", -1e308], step=["float", -1e308]
        ),
    )
    assert_rows_readable(storage, "failed")  # no row holds the dimension yet
    add_row(storage, "FAIL", {"feature_fraction": -1e308})
    assert "OverflowError" in assert_refused(storage, cfg)


def test_control_a_zero_step_no_row_is_read_with_keeps_the_state(
    tmp_path: Path,
) -> None:
    storage, cfg = stepped_study(tmp_path)
    edit_attr(storage, "lizyml:round:2", _step(0.0, "feature_fraction"))
    assert_rows_readable(storage, "failed")
    _refused_for_its_step(storage, cfg)
    # The study resumes with a `space=` that leaves the dimension out.
    resume(storage, cfg, n_trials=1, space=space_of(cfg))
    assert_rows_readable(storage, "completed")


def test_control_a_negative_step_that_reads_the_rows_keeps_the_state(
    tmp_path: Path,
) -> None:
    storage, cfg = memory_study(tmp_path)
    edit_attr(storage, ROUND, _step(-0.1))
    assert_rows_readable(storage, "completed")
    restore(storage, cfg)
    _refused_for_its_step(storage, cfg)


@pytest.mark.parametrize("step", [0.0, -0.1])
@pytest.mark.parametrize("field", ["space_arg", "declared"])
def test_control_a_step_outside_the_effective_space_keeps_the_state(
    field: str, step: float, tmp_path: Path
) -> None:
    def edit(record: Any) -> None:
        target = record
        if field == "space_arg":
            target = record["declaration"]
            target["source"] = "space_arg"
            target["space_arg"] = copy.deepcopy(record["declared"])
        float_dim(target[field])["step"] = ["float", step]

    storage, cfg = memory_study(tmp_path)
    edit_attr(storage, ROUND, edit)
    assert_rows_readable(storage, "completed")
    estimate(storage, cfg)
    restore(storage, cfg)
    resume(storage, cfg, n_trials=1)
    assert_rows_readable(storage, "completed")


# ---------------------------------------------------------------------------
# Criterion 8: round numbers in key names
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("suffix", ["", ":end"], ids=["round", "end"])
@pytest.mark.parametrize("digits", [641, 5000])
def test_a_round_number_above_640_digits_is_a_malformed_key(
    digits: int, suffix: str, tmp_path: Path
) -> None:
    storage, cfg = memory_study(tmp_path)
    study_of(storage).set_user_attr("lizyml:round:" + "1" * digits + suffix, {})
    reason = assert_refused(storage, cfg, key_digits=True)
    assert reason.startswith("malformed round keys ")


@pytest.mark.parametrize("limit", [4300, 0, 640])
@pytest.mark.parametrize(
    ("suffix", "start"),
    [("", "round numbers [1, "), (":end", "round end without its round: [")],
    ids=["round", "end"],
)
def test_control_a_round_number_of_640_digits_keeps_its_reason(
    suffix: str, start: str, limit: int, tmp_path: Path
) -> None:
    storage, _ = memory_study(tmp_path)
    study_of(storage).set_user_attr("lizyml:round:" + "1" * 640 + suffix, {})
    with digit_limit(limit):
        lineage, _ = lineage_of(storage)
    assert lineage.state == "inconsistent" and lineage.reason is not None
    assert lineage.reason.startswith(start)


# ---------------------------------------------------------------------------
# Criterion 9: attribute names that are not str
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("is_open", [False, True], ids=["closed", "open"])
def test_an_attribute_name_that_is_not_a_str_is_skipped(
    is_open: bool, tmp_path: Path
) -> None:
    storage, cfg = memory_study(tmp_path)
    if is_open:
        reopen(storage, 1)
    study_of(storage).set_user_attr(7, True)  # type: ignore[arg-type]
    assert_rows_readable(storage, "open" if is_open else "completed")
    if not is_open:
        estimate(storage, cfg)
        restore(storage, cfg)
    resume(storage, cfg, n_trials=2 if is_open else 1)
    assert_rows_readable(storage, "completed")
    assert study_of(storage).user_attrs[7] is True
