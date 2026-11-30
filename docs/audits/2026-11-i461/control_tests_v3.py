"""Controls for firing_plugin_v3 (not collected by tests/).

The plugin records before it calls the original; these calls raise inside the
original (no data), so nothing trains.
"""

from __future__ import annotations

import pytest

from lizyml import Model
from tests.test_tuning._resume_helpers import fast_config


class Hostile(int):
    """An int subclass whose abs hook is unusable."""

    __abs__ = None  # type: ignore[assignment]


def _model(max_depth: int = 3) -> Model:
    c = fast_config("regression", n_trials=1)
    c["model"]["params"]["max_depth"] = max_depth
    return Model(c)


def test_config_hit_through_estimate_tune_memory():
    with pytest.raises(Exception):
        _model(10**640).estimate_tune_memory()


def test_config_640_digits_is_a_miss():
    with pytest.raises(Exception):
        _model(10**639).estimate_tune_memory()


def test_boundary_threshold_hit_through_tune():
    with pytest.raises(Exception):
        _model().tune(boundary_threshold=10**640)


def test_space_choice_hit_through_tune():
    with pytest.raises(Exception):
        _model().tune(space={"max_depth": {"type": "categorical", "choices": [3, 10**640]}})


def test_space_choice_639_digits_is_a_miss():
    with pytest.raises(Exception):
        _model().tune(space={"max_depth": {"type": "categorical", "choices": [3, 10**639]}})


def test_memory_budget_bytes_is_excluded():
    with pytest.raises(Exception):
        _model().tune(memory_budget_bytes=10**640)


def test_hostile_int_subclass_is_a_hit():
    with pytest.raises(Exception):
        _model().tune(space={"max_depth": {"type": "categorical", "choices": [3, Hostile(10**640)]}})


def test_restore_tuning_study_name_hit():
    with pytest.raises(Exception):
        _model().restore_tuning("sqlite:///nonexistent-i461.db", 10**640)


def test_negative_huge_int_in_nested_set_is_a_hit():
    with pytest.raises(Exception):
        _model().tune(space={"max_depth": {"type": "categorical", "choices": [frozenset({-(10**640)})]}})
