"""H-0155: admission of seed values by the three tune entry points."""

from __future__ import annotations

from pathlib import Path
from typing import Any
from unittest.mock import Mock

import optuna
import pytest

from lizyml import Model
from lizyml.config.schema import LizyMLConfig
from lizyml.core.exceptions import ErrorCode, LizyMLError
from tests.test_core.test_h0155_seed_range import (
    CALIBRATION,
    FIELD_CASES,
    HUGE,
    INNER,
    MAX_SEED,
    SPLIT,
    TRAINING,
    assert_seed_error,
    mutate_calibration,
    mutated_model,
    put_seed,
    seed_config,
    seed_frame,
)
from tests.test_tuning._resume_helpers import snapshot_model, snapshot_study, url
from tests.test_tuning.test_h0153_int_digit_bound import digit_limit as digit_limit

METHODS = ("tune", "estimate_tune_memory", "restore_tuning")
STUDY_NAME = "seeds"
STATE_FIELDS = [
    (TRAINING, "seed"),
    (SPLIT, "kfold"),
    (INNER, "holdout"),
    (CALIBRATION, "random_seed"),
]


@pytest.fixture(scope="module")
def completed() -> tuple[Any, Any]:
    storage = optuna.storages.InMemoryStorage()
    cfg = seed_config()
    del cfg["calibration"]
    result = Model(cfg).tune(data=seed_frame(), storage=storage, study_name=STUDY_NAME)
    return storage, result


def run_tuning(model: Model, method: str, storage: Any, *, resume: bool = False) -> Any:
    kwargs: dict[str, Any] = {"storage": storage, "study_name": STUDY_NAME}
    if method != "restore_tuning":
        kwargs["resume"] = resume
    return getattr(model, method)(data=seed_frame(), **kwargs)


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("field,kind", FIELD_CASES)
@pytest.mark.parametrize("value", [-1, MAX_SEED + 1])
def test_1_tune_family_refuses_each_field(
    method: str, field: str, kind: str, value: int, completed: tuple[Any, Any]
) -> None:
    cfg = seed_config()
    put_seed(cfg, field, kind, value)
    storage = completed[0] if method == "restore_tuning" else None
    model = Model(cfg)
    with pytest.raises(LizyMLError) as caught:
        if storage is None:
            getattr(model, method)(data=seed_frame())
        else:
            run_tuning(model, method, storage)
    assert_seed_error(caught.value, field, value)


@pytest.fixture
def storage_calls(monkeypatch: pytest.MonkeyPatch) -> list[Mock]:
    calls = []
    for name in ("get_all_study_summaries", "create_study", "load_study"):
        spy = Mock(wraps=getattr(optuna, name))
        monkeypatch.setattr(optuna, name, spy)
        calls.append(spy)
    return calls


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("field,kind", STATE_FIELDS)
def test_4_refusal_precedes_data_and_a_new_storage(
    method: str,
    field: str,
    kind: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    storage_calls: list[Mock],
) -> None:
    cfg = seed_config()
    put_seed(cfg, field, kind, -1)
    model = Model(cfg, output_dir=tmp_path / "runs")
    load_data = Mock(wraps=model._load_data)
    monkeypatch.setattr(model, "_load_data", load_data)
    before = snapshot_model(model)
    with pytest.raises(LizyMLError) as caught:
        run_tuning(
            model, method, url(tmp_path), resume=method == "estimate_tune_memory"
        )
    assert_seed_error(caught.value, field, -1)
    assert snapshot_model(model) == before
    load_data.assert_not_called()
    for spy in storage_calls:
        spy.assert_not_called()
    assert list(tmp_path.iterdir()) == []


def test_4_tune_seed_refusal_precedes_budget_validation() -> None:
    cfg = seed_config()
    cfg["training"]["seed"] = -1
    with pytest.raises(LizyMLError) as caught:
        Model(cfg).tune(data=seed_frame(), memory_budget_bytes=0)
    assert_seed_error(caught.value, TRAINING, -1)


@pytest.mark.parametrize("method", ["fit", *METHODS])
@pytest.mark.parametrize("field,kind", STATE_FIELDS)
def test_4_invalid_seed_leaves_an_existing_fit_and_study_unchanged(
    method: str, field: str, kind: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = seed_config()
    storage = url(tmp_path)
    data = seed_frame()
    output = tmp_path / "runs"
    model = Model(cfg, output_dir=output)
    model.tune(data=data, storage=storage, study_name=STUDY_NAME)
    model.fit(data=data)
    before_model = snapshot_model(model)
    before_study = snapshot_study(storage, STUDY_NAME)
    before_output = sorted(output.iterdir())
    put_seed(cfg, field, kind, -1)
    model._cfg = LizyMLConfig.model_validate(cfg)

    with monkeypatch.context() as patch:
        opens = Mock(wraps=optuna.get_all_study_summaries)
        patch.setattr(optuna, "get_all_study_summaries", opens)
        with pytest.raises(LizyMLError) as caught:
            if method == "fit":
                model.fit(data=data)
            else:
                run_tuning(model, method, storage, resume=True)
        assert_seed_error(caught.value, field, -1)
        opens.assert_not_called()

    assert snapshot_model(model) == before_model
    assert snapshot_study(storage, STUDY_NAME) == before_study
    assert sorted(output.iterdir()) == before_output


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("value", ["x", b"7"])
def test_5_tune_family_refuses_invalid_calibration_values(
    method: str, value: Any, completed: tuple[Any, Any]
) -> None:
    cfg = seed_config()
    cfg["calibration"]["params"] = {"seed": value}
    storage = (
        completed[0]
        if method == "restore_tuning"
        else optuna.storages.InMemoryStorage()
    )
    with pytest.raises(LizyMLError) as caught:
        run_tuning(Model(cfg), method, storage)
    assert_seed_error(caught.value, CALIBRATION, value)


@pytest.mark.parametrize("method", ["tune", "restore_tuning"])
def test_6_refuses_an_invalid_second_spelling_without_opening_storage(
    method: str, tmp_path: Path, storage_calls: list[Mock]
) -> None:
    cfg = seed_config()
    cfg["calibration"]["params"] = {"seed": 7, "random_seed": -1}
    with pytest.raises(LizyMLError) as caught:
        run_tuning(Model(cfg), method, url(tmp_path))
    assert_seed_error(caught.value, CALIBRATION, -1)
    for spy in storage_calls:
        spy.assert_not_called()
    assert list(tmp_path.iterdir()) == []


def test_6_control_restore_leaves_valid_duplicates_to_existing_policy(
    completed: tuple[Any, Any],
) -> None:
    storage, tuned = completed
    cfg = seed_config()
    cfg["calibration"]["params"] = {"seed": 7, "random_seed": 8}
    restored = run_tuning(Model(cfg), "restore_tuning", storage)
    assert restored.best_params == tuned.best_params
    assert restored.best_score == tuned.best_score
    assert restored.trials == tuned.trials


def test_6_control_tune_keeps_the_existing_duplicate_refusal(tmp_path: Path) -> None:
    cfg = seed_config()
    cfg["calibration"]["params"] = {"seed": 7, "random_seed": 8}
    with pytest.raises(LizyMLError) as caught:
        run_tuning(Model(cfg), "tune", url(tmp_path))
    assert caught.value.code is ErrorCode.CONFIG_INVALID
    assert caught.value.context == {
        "conflicts": [
            {
                "surface": "calibration.params",
                "parameter": "seed",
                "spellings": ["random_seed", "seed"],
            }
        ],
    }
    assert (tmp_path / "s.db").is_file()


@pytest.mark.parametrize("method", METHODS)
def test_8_control_long_int_refusal_takes_priority(
    method: str, digit_limit: int, tmp_path: Path
) -> None:
    cfg = seed_config()
    cfg["training"]["seed"] = HUGE
    with pytest.raises(LizyMLError) as caught:
        run_tuning(Model(cfg), method, url(tmp_path))
    error = caught.value
    assert error.code is ErrorCode.CONFIG_INVALID
    bits = f"<int of {HUGE.bit_length()} bits>"
    assert error.context == {
        "surface": f"Model.{method}",
        "root": "config",
        "reason": "int_too_long",
        "path": ["training", "seed"],
        "max_digits": 640,
        "value": bits,
    }
    for text in (str(error), repr(error.context), repr(error)):
        assert bits in text
        assert "1" + "0" * 640 not in text
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("change", ["inner_valid", "config", "float"])
def test_11_control_tune_family_preserves_mutated_config_behavior(
    method: str, change: str, completed: tuple[Any, Any]
) -> None:
    model = mutated_model(change)
    storage = (
        completed[0]
        if method == "restore_tuning"
        else optuna.storages.InMemoryStorage()
    )
    if change == "float":
        if method == "estimate_tune_memory":
            assert run_tuning(model, method, storage).status == "complete"
        else:
            with pytest.raises(TypeError, match="Cannot cast"):
                run_tuning(model, method, storage)
    else:
        match = "ratio" if change == "inner_valid" else "model|tuning"
        with pytest.raises(AttributeError, match=match):
            run_tuning(model, method, storage)


@pytest.mark.parametrize("change", ["method", "params"])
def test_11_control_restore_preserves_missing_tuning_error(change: str) -> None:
    cfg = seed_config()
    del cfg["tuning"]
    model = Model(cfg)
    mutate_calibration(model, change)
    with pytest.raises(LizyMLError, match="No tuning configuration found") as caught:
        model.restore_tuning(
            storage=optuna.storages.InMemoryStorage(), study_name=STUDY_NAME
        )
    assert caught.value.code is ErrorCode.CONFIG_INVALID
