"""Positive and negative controls of ``firing_plugin`` (one rule per test)."""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import optuna
import pytest
from optuna.distributions import CategoricalDistribution, IntDistribution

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
def test_decode(value: str, tmp_path: Path) -> None:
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
