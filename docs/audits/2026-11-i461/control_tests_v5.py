"""Controls for firing_plugin_v5 (v5: exact types plus raw schema fields; not collected by tests/).

The plugin records before it calls the original; these calls raise inside the
original (no data), so nothing trains.
"""

from __future__ import annotations

from types import MappingProxyType

import pytest

from lizyml import Model
from lizyml.config.schema import LizyMLConfig
from tests.test_tuning._resume_helpers import fast_config


class Hostile(int):
    """An int subclass: by design not entered under the exact rule (a miss)."""

    __abs__ = None  # type: ignore[assignment]


class SubConfig(LizyMLConfig):
    """A LizyMLConfig subclass: root config is config_not_exact."""


def _cfg(max_depth: int = 3) -> dict:
    c = fast_config("regression", n_trials=1)
    c["model"]["params"]["max_depth"] = max_depth
    return c


def _model(max_depth: int = 3) -> Model:
    return Model(_cfg(max_depth))


def _space(choice: int) -> dict:
    return {"max_depth": {"type": "categorical", "choices": [3, choice]}}


def test_config_hit_through_estimate_tune_memory():
    with pytest.raises(Exception):
        _model(10**640).estimate_tune_memory()


def test_config_640_digits_is_a_miss():
    with pytest.raises(Exception):
        _model(10**639).estimate_tune_memory()


def test_boundary_threshold_hit_through_tune():
    with pytest.raises(Exception):
        _model().tune(boundary_threshold=10**640)


def test_exact_dict_space_choice_hit():
    with pytest.raises(Exception):
        _model().tune(space=_space(10**640))


def test_space_choice_639_digits_is_a_miss():
    with pytest.raises(Exception):
        _model().tune(space=_space(10**639))


def test_negative_639_is_a_miss():
    with pytest.raises(Exception):
        _model().tune(space=_space(-(10**639)))


def test_negative_640_is_a_hit():
    with pytest.raises(Exception):
        _model().tune(space=_space(-(10**640)))


def test_memory_budget_bytes_is_excluded():
    with pytest.raises(Exception):
        _model().tune(memory_budget_bytes=10**640)


def test_hostile_int_subclass_is_a_miss():
    with pytest.raises(Exception):
        _model().tune(space=_space(Hostile(10**640)))


def test_mappingproxy_space_is_a_miss_and_opaque():
    with pytest.raises(Exception):
        _model().tune(space=MappingProxyType(_space(10**640)))


def test_bool_is_not_a_hit():
    with pytest.raises(Exception):
        _model().tune(space=_space(True))


def test_nested_frozenset_hit():
    with pytest.raises(Exception):
        _model().tune(space={"max_depth": {"type": "categorical", "choices": [frozenset({-(10**640)})]}})


def test_lizymlconfig_subclass_is_config_not_exact():
    cfg = SubConfig.model_validate(_cfg(10**640))
    with pytest.raises(Exception):
        Model(cfg).tune()


def test_restore_tuning_study_name_hit():
    with pytest.raises(Exception):
        _model().restore_tuning("sqlite:///nonexistent-i461.db", 10**640)


# --- v5 additions ---------------------------------------------------------


class HostileMeta(type):
    def __hash__(cls):  # type: ignore[override]
        raise RuntimeError("hash of the type")

    def __getattribute__(cls, name):  # type: ignore[override]
        raise RuntimeError("getattribute of the type: " + name)


class HostileOpaque(metaclass=HostileMeta):
    pass


class ReprRaises:
    def __repr__(self) -> str:
        raise RuntimeError("repr")

    def __hash__(self) -> int:
        return 1


def test_raw_config_field_set_after_construction_is_a_hit():
    m = _model()
    # model_dump would raise on this value; the raw walk must see it.
    object.__setattr__(m._cfg.training.early_stopping, "inner_valid", 10**640)
    with pytest.raises(Exception):
        m.tune()


def test_hostile_metaclass_object_is_a_miss_without_walk_error():
    with pytest.raises(Exception):
        _model().tune(space={"max_depth": {"type": "categorical", "choices": [3, HostileOpaque()]}})


def test_tuple_key_with_huge_int_is_a_hit():
    with pytest.raises(Exception):
        _model().tune(space={(10**640,): {"type": "categorical", "choices": [3]}})


def test_tuple_key_with_opaque_and_huge_value_is_a_hit():
    with pytest.raises(Exception):
        _model().tune(space={(ReprRaises(),): 10**640})


# --- after the delta check (loop round 4) ---------------------------------


class HostileName(str):
    def __str__(self) -> str:
        raise KeyboardInterrupt("str of the type name")


class RenamedOpaque:
    pass


RenamedOpaque.__name__ = HostileName("RenamedOpaque")


def test_hostile_type_name_does_not_stop_the_walk():
    # The walk pops the last entry first, so it meets the opaque object before
    # the huge value; a raising name lookup would lose the hit.
    with pytest.raises(Exception):
        _model().tune(space={"b": 10**640, "a": RenamedOpaque()})


def test_bytes_key_with_huge_value_is_a_hit():
    with pytest.raises(Exception):
        _model().tune(space={b"key": 10**640})


def test_private_attribute_is_a_miss():
    m = _model()
    # Outside the promise (#465): the walk reads raw fields only.
    m._cfg.training.early_stopping._inner_valid_explicit = 10**640
    with pytest.raises(Exception):
        m.tune()
