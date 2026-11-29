"""H-0151: a tune refuses training-dimension choices no trial can be built from.

``check_round_space`` now refuses, when the round runs trials, the categorical
choices of ``early_stopping_rounds`` and ``validation_ratio`` that trial
assembly cannot use (``None``; a ``str`` or non-finite ``float`` patience; a
ratio whose ``float()`` raises or falls outside (0, 1)), before any study
write (INV-R4). Acceptance 1, 2 and 4 of H-0151; acceptance 3 lives in the
H-0150 tests whose fixtures it replaces.
"""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any
from unittest.mock import patch

import optuna
import pytest

from lizyml import Model
from lizyml.core import _tune_planning
from lizyml.core._tune_budget import value_text
from lizyml.core.exceptions import ErrorCode, LizyMLError
from tests.test_core.test_h0150_estimate_tune_memory import (
    _cfg,
    _crashing_close,
    _df,
    _Recorder,
    _space,
    train_stub,  # noqa: F401 -- a fixture, used by name
)
from tests.test_tuning._resume_helpers import snapshot_model, snapshot_study

CI = ErrorCode.CONFIG_INVALID
INF = float("inf")
NAN = float("nan")
BIG = 10**400

ESR = "early_stopping_rounds"
VR = "validation_ratio"

#: ``(dimension, choices, the first refused choice, rule)``.
REFUSED: list[tuple[str, list[Any], Any, str]] = [
    (ESR, [None], None, "none"),
    (ESR, [None, 5], None, "none"),
    (ESR, [INF], INF, "not_finite"),
    (ESR, [NAN], NAN, "not_finite"),
    (ESR, [-INF], -INF, "not_finite"),
    (ESR, ["5"], "5", "str"),
    (ESR, ["05"], "05", "str"),
    (VR, [None], None, "none"),
    (VR, [0.0], 0.0, "open_unit_interval"),
    (VR, [1.0], 1.0, "open_unit_interval"),
    (VR, [True], True, "open_unit_interval"),
    (VR, [-0.1], -0.1, "open_unit_interval"),
    (VR, [NAN], NAN, "open_unit_interval"),
    (VR, ["x"], "x", "open_unit_interval"),
    (VR, [BIG], BIG, "open_unit_interval"),
    (VR, [0.5, 0.0], 0.0, "open_unit_interval"),
]
IDS = [f"{r[0]}-{r[1]!r}"[:48] for r in REFUSED]


def _training(name: str, choices: list[Any]) -> dict[str, Any]:
    return {
        name: {
            "type": "categorical",
            "choices": list(choices),
            "category": "training",
        }
    }


def _cfg_with(name: str, choices: list[Any], n_trials: int = 2) -> dict[str, Any]:
    return _cfg(space=_space(**_training(name, choices)), n_trials=n_trials)


def _assert_refused(
    error: LizyMLError, *, surface: str, name: str, value: Any, rule: str
) -> None:
    assert error.code == CI
    ctx = error.context
    assert ctx["reason"] == "training_dimension_value"
    assert ctx["surface"] == surface
    assert ctx["dim"] == name
    assert ctx["value"] == value_text(value)
    assert ctx["rule"] == rule


def _no_study(url: str) -> None:
    assert optuna.get_all_study_summaries(storage=url) == []


def _url(tmp_path: Path) -> str:
    return f"sqlite:///{tmp_path / 'study.db'}"


# --- acceptance 1(a): a new study ---


@pytest.mark.parametrize(("name", "choices", "value", "rule"), REFUSED, ids=IDS)
def test_a_new_study_is_refused_before_any_write(
    name: str,
    choices: list[Any],
    value: Any,
    rule: str,
    tmp_path: Path,
    train_stub: _Recorder,  # noqa: F811
) -> None:
    url = _url(tmp_path)
    model = Model(_cfg_with(name, choices))
    with (
        patch("optuna.create_study", wraps=optuna.create_study) as created,
        pytest.raises(LizyMLError) as caught,
    ):
        model.tune(data=_df("regression"), storage=url, study_name="s")
    created.assert_not_called()
    _assert_refused(
        caught.value, surface="tuning.optuna.space", name=name, value=value, rule=rule
    )
    _no_study(url)
    assert train_stub.calls == []
    assert model._study is None


@pytest.mark.parametrize(("name", "choices", "value", "rule"), REFUSED, ids=IDS)
def test_the_estimate_refuses_the_same_space(
    name: str, choices: list[Any], value: Any, rule: str
) -> None:
    with pytest.raises(LizyMLError) as caught:
        Model(_cfg_with(name, choices)).estimate_tune_memory(data=_df("regression"))
    _assert_refused(
        caught.value, surface="tuning.optuna.space", name=name, value=value, rule=rule
    )


# --- acceptance 1(b): the next round's space= ---


@pytest.mark.parametrize(("name", "choices", "value", "rule"), REFUSED, ids=IDS)
def test_a_space_argument_is_refused_without_a_write(
    name: str,
    choices: list[Any],
    value: Any,
    rule: str,
    tmp_path: Path,
    train_stub: _Recorder,  # noqa: F811
) -> None:
    url = _url(tmp_path)
    df = _df("regression")
    model = Model(_cfg(space=_space(), n_trials=2))
    model.tune(data=df, storage=url, study_name="s", expand_boundary=False)
    before = (snapshot_study(url, "s"), snapshot_model(model))
    calls = len(train_stub.calls)
    with pytest.raises(LizyMLError) as caught:
        model.tune(
            data=df,
            resume=True,
            storage=url,
            study_name="s",
            expand_boundary=False,
            space=_space(**_training(name, choices)),
        )
    _assert_refused(
        caught.value, surface="tune(space=)", name=name, value=value, rule=rule
    )
    assert len(train_stub.calls) == calls
    assert (snapshot_study(url, "s"), snapshot_model(model)) == before


# --- acceptance 1(c), (d): a stored round ---


def _store_unchecked(
    monkeypatch: pytest.MonkeyPatch, cfg: dict[str, Any], url: str, **kw: Any
) -> None:
    """Write a study the way a release before H-0151 did: no training check."""
    with monkeypatch.context() as patched:
        patched.setattr(_tune_planning, "check_round_space", lambda *a, **k: None)
        Model(cfg).tune(data=_df("regression"), storage=url, study_name="s", **kw)


@pytest.mark.parametrize(
    ("name", "choices", "value", "rule"),
    [r for r in REFUSED if r[0] == ESR and r[1] == ["5"]]
    + [r for r in REFUSED if r[1] in ([0.5, 0.0], [None], ["x"])],
    ids=lambda v: repr(v)[:24],
)
def test_an_open_round_is_refused_on_resume(
    name: str,
    choices: list[Any],
    value: Any,
    rule: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    train_stub: _Recorder,  # noqa: F811
) -> None:
    url = _url(tmp_path)
    cfg = _cfg_with(name, choices, n_trials=3)
    with monkeypatch.context() as patched:
        patched.setattr(_tune_planning, "check_round_space", lambda *a, **k: None)
        patched.setattr(
            "lizyml.core._model_tuning.ModelTuningMixin._run_tune_round",
            lambda self, *a, **k: (_ for _ in ()).throw(RuntimeError("died at once")),
        )
        with pytest.raises(RuntimeError):
            Model(cfg).tune(data=_df("regression"), storage=url, study_name="s")
    before = snapshot_study(url, "s")
    model = Model(cfg)
    before_model = snapshot_model(model)
    before_history = model._tuning_history_available
    calls = len(train_stub.calls)
    with pytest.raises(LizyMLError) as caught:
        model.tune(data=_df("regression"), resume=True, storage=url, study_name="s")
    _assert_refused(
        caught.value, surface="tuning.optuna.space", name=name, value=value, rule=rule
    )
    assert len(train_stub.calls) == calls
    assert snapshot_study(url, "s") == before
    assert snapshot_model(model) == before_model
    assert model._tuning_history_available == before_history


def test_a_round_inheriting_a_stored_space_is_refused(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    train_stub: _Recorder,  # noqa: F811
) -> None:
    """A closed round 1 recorded ``early_stopping_rounds: ["5"]`` (trained);
    round 2 inherits it and is refused."""
    url = _url(tmp_path)
    cfg = _cfg_with(ESR, ["5"], n_trials=2)
    _store_unchecked(monkeypatch, cfg, url, expand_boundary=False)
    before = snapshot_study(url, "s")
    model = Model(cfg)
    before_model = snapshot_model(model)
    before_history = model._tuning_history_available
    calls = len(train_stub.calls)
    with pytest.raises(LizyMLError) as caught:
        model.tune(
            data=_df("regression"),
            resume=True,
            storage=url,
            study_name="s",
            expand_boundary=False,
        )
    _assert_refused(
        caught.value,
        surface="tuning.optuna.space",
        name=ESR,
        value="5",
        rule="str",
    )
    assert len(train_stub.calls) == calls
    assert snapshot_study(url, "s") == before
    assert snapshot_model(model) == before_model
    assert model._tuning_history_available == before_history


# --- acceptance 2: what still trains ---

ACCEPTED: list[tuple[str, dict[str, Any]]] = [
    (ESR, {"type": "categorical", "choices": [True]}),
    (ESR, {"type": "categorical", "choices": [0]}),
    (ESR, {"type": "categorical", "choices": [-1]}),
    (ESR, {"type": "categorical", "choices": [5.5]}),
    (ESR, {"type": "int", "low": 0, "high": 5}),
    (VR, {"type": "categorical", "choices": [1e-9]}),
    (VR, {"type": "categorical", "choices": [0.6]}),
    (VR, {"type": "categorical", "choices": ["0.2"]}),
    (VR, {"type": "float", "low": 0.0, "high": 0.3}),
]


@pytest.mark.parametrize(
    ("name", "spec"), ACCEPTED, ids=[f"{n}-{s['type']}" for n, s in ACCEPTED]
)
def test_a_usable_choice_or_range_is_accepted(
    name: str,
    spec: dict[str, Any],
    train_stub: _Recorder,  # noqa: F811
) -> None:
    space = _space(**{name: {**copy.deepcopy(spec), "category": "training"}})
    result = Model(_cfg(space=space, n_trials=2)).tune(data=_df("regression"))
    assert result.trials


def test_the_provider_default_space_is_accepted(
    train_stub: _Recorder,  # noqa: F811
) -> None:
    cfg = _cfg(n_trials=2)
    result = Model(cfg).tune(data=_df("regression"))
    assert result.trials


def test_a_round_that_runs_no_trial_is_not_checked(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    train_stub: _Recorder,  # noqa: F811
) -> None:
    """An open round with every trial done closes as it did, whatever its
    recorded dimensions hold."""
    url = _url(tmp_path)
    cfg = _cfg_with(ESR, ["5"], n_trials=2)
    with monkeypatch.context() as patched:
        patched.setattr(_tune_planning, "check_round_space", lambda *a, **k: None)
        _crashing_close(patched)
        with pytest.raises(RuntimeError):
            Model(cfg).tune(data=_df("regression"), storage=url, study_name="s")
    est = Model(cfg).estimate_tune_memory(
        _df("regression"), resume=True, storage=url, study_name="s"
    )
    assert est.status == "complete" and est.envelope is None
    result = Model(cfg).tune(
        data=_df("regression"), resume=True, storage=url, study_name="s"
    )
    assert result.trials
