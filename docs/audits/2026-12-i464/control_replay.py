"""Controls for ``seed_rule.py`` and ``replay_seed_entries.py``.

    PYTHONPATH=docs/audits/2026-12-i464:. python -m pytest \
        docs/audits/2026-12-i464/control_replay.py -p replay_seed_entries -q

Each test asserts the decision the plugin recorded for its one call, so a
missing callback or a wrong decision fails here.
"""

from __future__ import annotations

import contextlib
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import replay_seed_entries as plugin
from seed_rule import ENTRY_POINTS, TUNE_FAMILY, calibration_seed_ok

from lizyml import Model

SPELLINGS = ("seed", "random_state", "random_seed")
PLACES = ("training", "split", "inner_valid", *SPELLINGS)


def config(place: str, value: Any) -> dict[str, Any]:
    inner = {
        "method": "holdout",
        "random_state": value if place == "inner_valid" else 1,
    }
    split = {"method": "kfold", "random_state": value if place == "split" else 1}
    return {
        "config_version": 1,
        "task": "binary",
        "data": {"target": "y"},
        "split": split,
        "model": {"name": "lgbm"},
        "training": {
            "seed": value if place == "training" else 1,
            "early_stopping": {"enabled": True, "inner_valid": inner},
        },
        "calibration": {
            "method": "isotonic",
            "params": {place: value} if place in SPELLINGS else {},
        },
    }


def recorded(name: str, place: str, value: Any) -> tuple[int, int, int]:
    """(calls, refused, refused by H-0153) that one call to *name* adds."""
    model = Model(config(place, value))
    stored = {"storage": "sqlite://", "study_name": "s"}
    before = (
        plugin.calls[name],
        len(plugin.refused),
        len(plugin.refused_by_h0153),
    )
    with contextlib.suppress(Exception):  # no data: the call always fails
        getattr(model, name)(**(stored if name == "restore_tuning" else {}))
    assert not plugin.unread
    return (
        plugin.calls[name] - before[0],
        len(plugin.refused) - before[1],
        len(plugin.refused_by_h0153) - before[2],
    )


@pytest.mark.parametrize("name", ENTRY_POINTS)
@pytest.mark.parametrize("place", PLACES)
@pytest.mark.parametrize("value", [-1, 2**32])
def test_a_seed_out_of_range_is_counted(name: str, place: str, value: int) -> None:
    assert recorded(name, place, value) == (1, 1, 0)


@pytest.mark.parametrize("name", ENTRY_POINTS)
@pytest.mark.parametrize("place", PLACES)
@pytest.mark.parametrize("value", [0, 2**32 - 1])
def test_a_seed_in_range_is_not(name: str, place: str, value: int) -> None:
    assert recorded(name, place, value) == (1, 0, 0)


@pytest.mark.parametrize("name", ENTRY_POINTS)
def test_a_long_int_belongs_to_h0153_in_the_tune_calls(name: str) -> None:
    expected = (1, 0, 1) if name in TUNE_FAMILY else (1, 1, 0)
    assert recorded(name, "training", 10**640) == expected


CYCLE: dict[str, Any] = {}
CYCLE["again"] = CYCLE


@pytest.mark.parametrize(
    "value", [7, 1.5, 7.0, "7", " 7 ", True, False, -0.5, Path("7"), np.int64(7)]
)
def test_the_calibration_values_that_pass(value: Any) -> None:
    assert calibration_seed_ok(value)


@pytest.mark.parametrize(
    "value",
    [-1, -1.0, "-7", "x", None, float("inf"), float("nan"), 2.0**32, 10**640]
    + ["0" * 640 + "7", Path("0" * 640 + "7"), np.int64(-1), b"7", [7], {}, CYCLE],
    ids=lambda value: type(value).__name__,
)
def test_the_calibration_values_that_do_not(value: Any) -> None:
    assert not calibration_seed_ok(value)
