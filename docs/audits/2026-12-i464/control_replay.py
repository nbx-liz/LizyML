"""Positive control for ``replay_seed_entries.py``: every call here is refused.

    PYTHONPATH=docs/audits/2026-12-i464:. python -m pytest \
        docs/audits/2026-12-i464/control_replay.py -p replay_seed_entries -q -s

Expected: 25 calls, 25 refused, ``unread`` empty. The calls stop at the missing
data, or earlier; only the count of refusals matters.
"""

from __future__ import annotations

import contextlib

import pytest
from replay_seed_entries import ENTRY_POINTS

from lizyml import Model

PLACES = ("training", "split", "inner_valid", "calibration", "alias text")


@pytest.mark.parametrize("name", ENTRY_POINTS)
@pytest.mark.parametrize("place", PLACES)
def test_a_seed_out_of_range_is_counted(name: str, place: str) -> None:
    inner = {
        "method": "holdout",
        "random_state": 2**32 if place == "inner_valid" else 1,
    }
    params: dict[str, object] = {"seed": -1} if place == "calibration" else {}
    if place == "alias text":
        params = {"random_state": "0" * 640 + "7"}
    config = {
        "config_version": 1,
        "task": "binary",
        "data": {"target": "y"},
        "split": {"method": "kfold", "random_state": -1 if place == "split" else 1},
        "model": {"name": "lgbm"},
        "training": {
            "seed": -1 if place == "training" else 1,
            "early_stopping": {"enabled": True, "inner_valid": inner},
        },
        "calibration": {"method": "isotonic", "params": params},
    }
    stored = {"storage": "sqlite://", "study_name": "s"}
    args = stored if name == "restore_tuning" else {}
    with contextlib.suppress(Exception):
        getattr(Model(config), name)(**args)
