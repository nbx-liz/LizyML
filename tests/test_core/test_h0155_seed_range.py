"""H-0155: seed bounds at Model entry points and compatibility of saved fits."""

from __future__ import annotations

import json
import weakref
from pathlib import Path
from typing import Any
from unittest.mock import Mock

import numpy as np
import pandas as pd
import pytest
from pydantic import BaseModel

from lizyml import Model
from lizyml.config import schema
from lizyml.core import _model_memory
from lizyml.core import model as model_module
from lizyml.core.exceptions import ErrorCode, LizyMLError
from lizyml.tuning._value_text import value_text
from tests.test_tuning._resume_helpers import fast_config, frame
from tests.test_tuning.test_h0153_int_digit_bound import digit_limit as digit_limit

MAX_SEED = 2**32 - 1
HUGE = 10**640
TRAINING = "training.seed"
SPLIT = "split.random_state"
INNER = "training.early_stopping.inner_valid.random_state"
CALIBRATION = "calibration.params.seed"
SPELLINGS = ("seed", "random_state", "random_seed")
FIELDS = (
    (TRAINING, "seed"),
    *(
        (SPLIT, method)
        for method in ("kfold", "stratified_kfold", "stratified_group_kfold")
    ),
    (INNER, "holdout"),
    (INNER, "group_holdout"),
    *((CALIBRATION, spelling) for spelling in SPELLINGS),
)
FIELD_CASES = [pytest.param(*case, id="-".join(case)) for case in FIELDS]


def seed_config() -> dict[str, Any]:
    cfg = fast_config("binary", n_trials=1)
    cfg["model"]["params"]["num_threads"] = 2
    cfg["training"]["seed"] = 42
    cfg["training"]["early_stopping"] = {
        "rounds": 2,
        "inner_valid": {"method": "holdout", "random_state": 42},
    }
    cfg["calibration"] = {
        "method": "isotonic",
        "params": {"num_boost_round": 3, "num_threads": 2},
    }
    return cfg


def seed_frame() -> pd.DataFrame:
    data = frame("binary", n=120)
    return data.assign(group=np.arange(len(data)) // 6, time=np.arange(len(data)))


def put_seed(cfg: dict[str, Any], field: str, kind: str, value: Any) -> None:
    if field == TRAINING:
        cfg["training"]["seed"] = value
    elif field == SPLIT:
        cfg["split"].update(method=kind, random_state=value)
        if kind == "stratified_group_kfold":
            cfg["data"]["group_col"] = "group"
    elif field == INNER:
        cfg["training"]["early_stopping"]["inner_valid"] = {
            "method": kind,
            "random_state": value,
        }
        if kind == "group_holdout":
            cfg["data"]["group_col"] = "group"
    else:
        cfg["calibration"]["params"][kind] = value


def assert_seed_error(error: LizyMLError, field: str, value: Any) -> None:
    rendered = value_text(value)
    assert error.code is ErrorCode.CONFIG_INVALID
    assert error.context == {
        "reason": "seed_out_of_range",
        "field": field,
        "min": 0,
        "max": MAX_SEED,
        "value": rendered,
    }
    assert field in error.user_message
    assert f"0 .. {MAX_SEED}" in error.user_message
    assert rendered in error.user_message


@pytest.mark.parametrize("method", ["fit", "estimate_memory"])
@pytest.mark.parametrize("field,kind", FIELD_CASES)
@pytest.mark.parametrize("value", [-1, MAX_SEED + 1])
def test_1_fit_and_estimate_refuse_each_field(
    method: str,
    field: str,
    kind: str,
    value: int,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cfg = seed_config()
    put_seed(cfg, field, kind, value)
    output = tmp_path / "runs"
    model = Model(cfg, output_dir=output)
    run_id = Mock(wraps=model_module.generate_run_id)
    provider_module = model_module if method == "fit" else _model_memory
    provider = Mock(wraps=provider_module.get_provider)
    monkeypatch.setattr(model_module, "generate_run_id", run_id)
    monkeypatch.setattr(provider_module, "get_provider", provider)

    with pytest.raises(LizyMLError) as caught:
        getattr(model, method)(data=seed_frame())
    assert_seed_error(caught.value, field, value)
    run_id.assert_not_called()
    provider.assert_not_called()
    assert not output.exists()


@pytest.mark.parametrize(
    "case,field",
    [
        ("group_kfold", TRAINING),
        ("time_series", TRAINING),
        ("shuffle_off", SPLIT),
        ("early_stopping_off", INNER),
        ("group_holdout", INNER),
    ],
)
@pytest.mark.parametrize("value", [-1, MAX_SEED + 1])
def test_2_fit_refuses_unused_seeds(case: str, field: str, value: int) -> None:
    cfg = seed_config()
    del cfg["calibration"]
    if case == "group_kfold":
        cfg["data"]["group_col"] = "group"
        cfg["split"] = {"method": "group_kfold", "n_splits": 2}
        del cfg["training"]["early_stopping"]["inner_valid"]
    elif case == "time_series":
        cfg["data"]["time_col"] = "time"
        cfg["split"] = {"method": "time_series", "n_splits": 2}
        del cfg["training"]["early_stopping"]["inner_valid"]
    elif case == "shuffle_off":
        cfg["split"]["shuffle"] = False
    elif case == "early_stopping_off":
        cfg["training"]["early_stopping"]["enabled"] = False
    kind = "group_holdout" if case == "group_holdout" else cfg["split"]["method"]
    if case == "early_stopping_off":
        kind = "holdout"
    put_seed(cfg, field, kind, value)
    with pytest.raises(LizyMLError) as caught:
        Model(cfg).fit(data=seed_frame())
    assert_seed_error(caught.value, field, value)


@pytest.mark.parametrize(
    "first,second",
    [
        ((TRAINING, "seed"), (SPLIT, "kfold")),
        ((SPLIT, "kfold"), (INNER, "holdout")),
        ((INNER, "holdout"), (CALIBRATION, "seed")),
        ((CALIBRATION, "random_seed"), (CALIBRATION, "seed")),
        ((CALIBRATION, "seed"), (CALIBRATION, "random_seed")),
    ],
)
def test_3_refuses_the_first_invalid_seed(
    first: tuple[str, str], second: tuple[str, str]
) -> None:
    cfg = seed_config()
    put_seed(cfg, *first, -1)
    put_seed(cfg, *second, MAX_SEED + 1)
    with pytest.raises(LizyMLError) as caught:
        Model(cfg).estimate_memory(data=seed_frame())
    assert_seed_error(caught.value, first[0], -1)


@pytest.mark.parametrize("field,kind", FIELD_CASES)
@pytest.mark.parametrize("value", [0, MAX_SEED])
def test_7_control_bounds_are_inclusive(field: str, kind: str, value: int) -> None:
    cfg = seed_config()
    put_seed(cfg, field, kind, value)
    model = Model(cfg)
    data = seed_frame()
    result = model.fit(data=data)
    assert np.isfinite(result.oof_pred).all()
    assert model.estimate_memory(data=data).estimate_bytes > 0


def test_7_control_null_split_seed_inherits() -> None:
    cfg = seed_config()
    cfg["training"]["seed"] = 7
    cfg["split"]["random_state"] = None
    data = seed_frame()
    inherited = Model(cfg).fit(data=data)
    cfg["split"]["random_state"] = 7
    explicit = Model(cfg).fit(data=data)
    for left, right in zip(inherited.splits.outer, explicit.splits.outer, strict=True):
        np.testing.assert_array_equal(left, right)
    np.testing.assert_array_equal(inherited.oof_pred, explicit.oof_pred)


def test_8_fit_renders_a_huge_integer_safely(digit_limit: int) -> None:
    cfg = seed_config()
    cfg["training"]["seed"] = HUGE
    with pytest.raises(LizyMLError) as caught:
        Model(cfg).fit(data=seed_frame())
    error = caught.value
    assert_seed_error(error, TRAINING, HUGE)
    rendered = f"<int of {HUGE.bit_length()} bits>"
    assert error.context["value"] == rendered
    for text in (str(error), repr(error.context), repr(error)):
        assert rendered in text
        assert "1" + "0" * 640 not in text


@pytest.fixture
def saved_fit(tmp_path: Path, request: pytest.FixtureRequest) -> tuple[Path, Model]:
    cfg = fast_config(n_trials=1)
    cfg["model"]["params"]["num_threads"] = 2
    cfg["data"]["time_col"] = "time"
    cfg["split"] = {"method": "time_series", "n_splits": 2}
    model = Model(cfg)
    model.fit(data=time_frame())
    model._cfg.training.seed = request.param
    path = model.export(tmp_path / "saved")
    return path, model


def time_frame() -> pd.DataFrame:
    data = frame()
    return data.assign(time=np.arange(len(data)))


@pytest.mark.parametrize("saved_fit", [-1, MAX_SEED + 1], indirect=True)
def test_9_control_saved_models_remain_usable(
    saved_fit: tuple[Path, Model], tmp_path: Path
) -> None:
    path, original = saved_fit
    seed = original._cfg.training.seed
    assert (
        json.loads((path / "metadata.json").read_text())["config"]["training"]["seed"]
        == seed
    )
    loaded = Model.load(path)
    assert loaded._cfg.training.seed == seed
    data = time_frame()
    np.testing.assert_array_equal(
        loaded.predict(data).pred, original.predict(data).pred
    )
    assert loaded.evaluate() == original.evaluate()
    again = loaded.export(tmp_path / "again")
    assert (
        json.loads((again / "metadata.json").read_text())["config"]["training"]["seed"]
        == seed
    )
    generated = loaded.export_code(tmp_path / "code")
    assert json.loads((generated / "config.json").read_text())["seed"] == seed


@pytest.mark.parametrize("saved_fit", [-1, MAX_SEED + 1], indirect=True)
def test_9_loaded_models_refuse_a_new_fit(saved_fit: tuple[Path, Model]) -> None:
    path, original = saved_fit
    model = Model.load(path)
    with pytest.raises(LizyMLError) as caught:
        model.fit(data=time_frame())
    assert_seed_error(caught.value, TRAINING, original._cfg.training.seed)


def test_10_seed_fields_match_the_schema() -> None:
    from lizyml.core._seed_range import INT_SEED_FIELDS

    expected = {
        (cls, name)
        for cls in vars(schema).values()
        if isinstance(cls, type)
        and issubclass(cls, BaseModel)
        and cls.__module__ == schema.__name__
        for name in cls.model_fields
        if name in {"seed", "random_state"}
    }
    checked = {(cls, path[-1][0]) for path in INT_SEED_FIELDS for cls in path[-1][1]}
    assert checked == expected


class SeedSubclass(int):
    """A post-validation seed with a type outside the range check."""


class CalibrationMethodTarget:
    """A weak-referenceable target for a mutated calibration method."""


class UncomparableParamKey:
    def __hash__(self) -> int:
        return hash("seed") ^ 1

    def __eq__(self, other: object) -> bool:
        raise RuntimeError("no comparison")


def mutate_calibration(model: Model, change: str) -> None:
    if change == "method":
        target = CalibrationMethodTarget()
        model._cfg.calibration.method = weakref.proxy(target)
        del target
    else:
        model._cfg.calibration.params = {UncomparableParamKey(): 1}


def mutated_model(change: str) -> Model:
    model = Model(seed_config())
    if change == "inner_valid":
        model._cfg.training.early_stopping.inner_valid = 5
    elif change == "config":
        model._cfg = object()
    elif change == "missing_seed":
        del model._cfg.training.seed
    else:
        model._cfg.split.random_state = None
        model._cfg.training.seed = {
            "float": 1.5,
            "bool": True,
            "int_subclass": SeedSubclass(-1),
        }[change]
    return model


@pytest.mark.parametrize(
    "method,change,error,match",
    [
        ("fit", "inner_valid", AttributeError, "ratio"),
        ("estimate_memory", "inner_valid", AttributeError, "method"),
        ("fit", "config", AttributeError, "task"),
        ("estimate_memory", "config", AttributeError, "model"),
        ("fit", "float", ValueError, "cannot be used to seed"),
        ("fit", "int_subclass", ValueError, "Seed must be between"),
        ("fit", "missing_seed", AttributeError, "seed"),
        ("estimate_memory", "bool", None, None),
        ("estimate_memory", "float", None, None),
    ],
)
def test_11_control_mutated_config_preserves_downstream_behavior(
    method: str, change: str, error: type[Exception] | None, match: str | None
) -> None:
    run = getattr(mutated_model(change), method)
    if error is None:
        assert run(data=seed_frame()).estimate_bytes > 0
    else:
        with pytest.raises(error, match=match):
            run(data=seed_frame())


def test_11_control_estimate_preserves_dead_calibration_method_error() -> None:
    model = Model(seed_config())
    mutate_calibration(model, "method")
    with pytest.raises(TypeError, match="unhashable type: 'weakref.ProxyType'"):
        model.estimate_memory(data=seed_frame())


def test_11_control_estimate_preserves_unknown_calibration_key_error() -> None:
    model = Model(seed_config())
    mutate_calibration(model, "params")
    with pytest.raises(LizyMLError, match="Unknown lgbm parameter name") as caught:
        model.estimate_memory(data=seed_frame())
    assert caught.value.code is ErrorCode.CONFIG_INVALID


def test_11_estimate_checks_seed_after_skipping_non_string_key() -> None:
    model = Model(seed_config())
    mutate_calibration(model, "params")
    model._cfg.calibration.params["seed"] = -1
    with pytest.raises(LizyMLError) as caught:
        model.estimate_memory(data=seed_frame())
    assert_seed_error(caught.value, CALIBRATION, -1)
