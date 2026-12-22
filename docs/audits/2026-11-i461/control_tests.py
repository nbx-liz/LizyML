"""Positive/negative controls for firing_plugin (not collected by tests/)."""

from __future__ import annotations

import pytest

from lizyml.config.loader import load_config
from tests.test_tuning._resume_helpers import fast_config


def _cfg(v: int):
    c = fast_config("regression", n_trials=1)
    c["model"]["params"]["max_depth"] = v
    return c


def test_641_digits_is_a_hit():
    load_config(_cfg(10**640))


def test_640_digits_is_not_a_hit():
    load_config(_cfg(10**639))


def test_641_digit_dict_key_is_a_hit():
    c = fast_config("regression", n_trials=1)
    c["model"]["params"] = {10**640: 1}
    with pytest.raises(Exception):
        load_config(c)
