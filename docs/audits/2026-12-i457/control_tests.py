"""Positive and negative controls of ``firing_plugin`` (one rule per test)."""

from __future__ import annotations

import contextlib
import copy
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import firing_plugin
import optuna
import pytest
from optuna.distributions import CategoricalDistribution, IntDistribution

from lizyml.tuning import lineage as _lineage
from lizyml.tuning import read_study_lineage
from tests.test_tuning._waiting_helpers import add_waiting, round_1, study_of
from tests.test_tuning.test_h0152_waiting_refusals import (
    _declare_stepped_in_a_no_trial_round,
)

HUGE = 10**640
EDGE = 10**640 - 1
INT = IntDistribution(0, 9)


def _study(tmp_path: Path) -> tuple[Any, dict[str, Any]]:
    return round_1(tmp_path, storage=optuna.storages.InMemoryStorage())


@pytest.mark.parametrize("name", [7, "unrouted"], ids=["int", "str"])
def test_name(name: Any, tmp_path: Path) -> None:
    storage, _ = _study(tmp_path)
    add_waiting(storage, params={name: 1}, distributions={name: INT})
    read_study_lineage(storage, "s")


@pytest.mark.parametrize("value", ["bad", "0.6"], ids=["unreadable", "readable"])
def test_value(value: str, tmp_path: Path) -> None:
    storage, cfg = _study(tmp_path)
    _declare_stepped_in_a_no_trial_round(storage, cfg)
    add_waiting(
        storage,
        params={"feature_fraction": value},
        distributions={"feature_fraction": CategoricalDistribution([value])},
    )
    read_study_lineage(storage, "s")


@pytest.mark.parametrize("value", [HUGE, EDGE], ids=["641", "640"])
def test_record(value: int, tmp_path: Path) -> None:
    storage, _ = _study(tmp_path)
    study = study_of(storage)
    record = copy.deepcopy(study.user_attrs["lizyml:round:1"])
    record["budget"]["n_trials"] = value
    study.set_user_attr("lizyml:round:1", record)
    read_study_lineage(storage, "s")


@pytest.mark.parametrize("digits", [641, 640])
def test_round_key(digits: int, tmp_path: Path) -> None:
    storage, _ = _study(tmp_path)
    study_of(storage).set_user_attr("lizyml:round:" + "1" * digits, {})
    read_study_lineage(storage, "s")


def _edit_round(storage: Any, edit: Any) -> None:
    study = study_of(storage)
    record = copy.deepcopy(study.user_attrs["lizyml:round:1"])
    edit(record, next(d for d in record["effective"] if d["kind"] == "float"))
    study.set_user_attr("lizyml:round:1", record)


@pytest.mark.parametrize("step", [0.0, 0.1], ids=["zero", "positive"])
def test_step(step: float, tmp_path: Path) -> None:
    """A zero step makes the rows unreadable, so ``value`` hits."""
    storage, _ = _study(tmp_path)
    _edit_round(storage, lambda r, d: d.update(step=["float", step]))
    read_study_lineage(storage, "s")


@pytest.mark.parametrize("value", [HUGE, EDGE], ids=["641", "640"])
def test_value_int(value: int, tmp_path: Path) -> None:
    storage, cfg = _study(tmp_path)
    _declare_stepped_in_a_no_trial_round(storage, cfg)
    study = study_of(storage)
    trial_id = study._storage.create_new_trial(study._study_id)
    study._storage.set_trial_param(
        trial_id, "feature_fraction", 0, CategoricalDistribution([value])
    )
    read_study_lineage(storage, "s")


def _with_long_budget(record: dict[str, Any], _: Any) -> None:
    record["budget"]["n_trials"] = HUGE


def test_an_unreadable_study_record_ends_the_reading(tmp_path: Path) -> None:
    storage, _ = _study(tmp_path)
    _edit_round(storage, _with_long_budget)
    study_of(storage).set_user_attr("lizyml:study", {})
    read_study_lineage(storage, "s")


def test_a_malformed_key_ends_the_reading(tmp_path: Path) -> None:
    storage, _ = _study(tmp_path)
    _edit_round(storage, _with_long_budget)
    study_of(storage).set_user_attr("lizyml:round:x", {})
    read_study_lineage(storage, "s")


@pytest.mark.parametrize("timeout", [10**400, 10**300], ids=["over", "under"])
def test_timeout(timeout: int, tmp_path: Path) -> None:
    storage, _ = _study(tmp_path)
    _edit_round(storage, lambda r, d: r["budget"].update(timeout=["int", timeout]))
    read_study_lineage(storage, "s")


@pytest.mark.parametrize("extra", [{0: 1, "x": 1}, {"x": 1}], ids=["mixed", "str"])
def test_record_raises(extra: dict[Any, int], tmp_path: Path) -> None:
    storage, _ = _study(tmp_path)
    _edit_round(storage, lambda r, d: d.update(extra))
    with contextlib.suppress(TypeError):
        read_study_lineage(storage, "s")


@pytest.mark.parametrize("name", [7, "seven"], ids=["int", "str"])
def test_attr_name(name: Any, tmp_path: Path) -> None:
    storage, _ = _study(tmp_path)
    study_of(storage).set_user_attr(name, True)
    with contextlib.suppress(AttributeError):
        read_study_lineage(storage, "s")


@pytest.mark.parametrize("backwards", [False, True], ids=["given", "reversed"])
def test_the_lowest_number_decides(backwards: bool, tmp_path: Path) -> None:
    """``"bad"`` in the lower row and a long int in the higher one: ``value``."""
    storage, cfg = _study(tmp_path)
    _declare_stepped_in_a_no_trial_round(storage, cfg)
    study = study_of(storage)
    rows = [
        SimpleNamespace(number=n, params={"feature_fraction": value}, state=None)
        for n, value in ((2, "bad"), (3, HUGE))
    ]
    trials = [*study.trials, *(rows[::-1] if backwards else rows)]
    _lineage.classify_study(study.user_attrs, trials)


@pytest.mark.parametrize("depth", [100_000, 5], ids=["deep", "shallow"])
def test_nesting(depth: int, tmp_path: Path) -> None:
    """The decoder raises ``RecursionError`` on a deep value: ``record_raises``.

    The integer scan keeps its own stack, so depth does not stop it.

    Passed to ``classify_study`` directly, since ``study.user_attrs`` copies.
    """
    storage, _ = _study(tmp_path)
    study = study_of(storage)
    nested: list[Any] = []
    for _i in range(depth):
        nested = [nested]
    attrs = {**study.user_attrs, "lizyml:round:1": {"declaration": nested}}
    with contextlib.suppress(RecursionError):
        _lineage.classify_study(attrs, study.trials)


def test_memory_error_is_not_a_hit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The plugin counts it as ``rule_error``, outside ``hit_calls``."""

    def exhausted(payload: Any) -> Any:
        raise MemoryError

    storage, _ = _study(tmp_path)
    monkeypatch.setattr(firing_plugin, "decode_study", exhausted)
    read_study_lineage(storage, "s")
