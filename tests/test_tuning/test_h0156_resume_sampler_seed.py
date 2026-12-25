"""H-0156: sampler seeds on reattach, and unchanged held-study sequences."""

from __future__ import annotations

import math
import shutil
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import optuna
import pytest
from optuna.trial import TrialState

from lizyml import Model
from lizyml.core.exceptions import ErrorCode, LizyMLError
from lizyml.tuning import FloatDim, Tuner, tuner
from tests.test_tuning._resume_helpers import (
    ProcessDeath,
    die_in_objective,
    fast_config,
    frame,
    load,
    url,
)

SPACE = {
    "learning_rate": {"type": "float", "low": 0.01, "high": 0.3, "log": True},
    "feature_fraction": {"type": "float", "low": 0.5, "high": 1.0},
}
WIDER = {
    "learning_rate": {"type": "float", "low": 0.001, "high": 1.0, "log": True},
    "feature_fraction": {"type": "float", "low": 0.2, "high": 1.0},
}
DIMS = [FloatDim("a", 0.0, 1.0), FloatDim("b", 0.0, 1.0)]


def fresh(n: int) -> Model:
    cfg = fast_config(n_trials=n)
    cfg["tuning"]["optuna"]["space"] = SPACE
    return Model(cfg, data=frame())


@pytest.fixture
def at(tmp_path: Path) -> dict[str, str]:
    return {"storage": url(tmp_path), "study_name": "s"}


@pytest.fixture
def seeds(monkeypatch: pytest.MonkeyPatch) -> list[int]:
    """Record the seed of the sampler actually used at optimize time."""
    used: list[int] = []
    make = tuner.make_tpe_sampler
    optimize = optuna.Study.optimize

    def record_sampler(seed: int) -> Any:
        sampler = make(seed)
        sampler.recorded_seed = seed
        return sampler

    def record_optimize(study: Any, *args: Any, **kwargs: Any) -> Any:
        used.append(study.sampler.recorded_seed)
        return optimize(study, *args, **kwargs)

    monkeypatch.setattr(tuner, "make_tpe_sampler", record_sampler)
    monkeypatch.setattr(optuna.Study, "optimize", record_optimize)
    return used


def die(model: Model, call: int, **kwargs: Any) -> None:
    with pytest.MonkeyPatch.context() as mp:
        die_in_objective(mp, model, at_call=call)
        with pytest.raises(ProcessDeath):
            model.tune(**kwargs)


def trials(at: dict[str, str]) -> list[Any]:
    return load(at["storage"], at["study_name"]).trials


def repeats(points: list[Any]) -> int:
    return len(points) - len(set(points))


def assert_no_repeats(at: dict[str, str], count: int) -> None:
    rows = trials(at)
    assert len(rows) == count
    assert all(len(t.params) == 2 for t in rows)
    assert repeats([tuple(sorted(t.params.items())) for t in rows]) == 0


def objective(trial: Any) -> float:
    return trial.suggest_float("a", 0, 1) + trial.suggest_float("b", 0, 1)


def direct(at: dict[str, str], seed: int = 42, n: int = 1) -> Any:
    return Tuner(DIMS, n_trials=n, seed=seed, **at).tune(objective)[1]


def stored(at: dict[str, str], *states: TrialState) -> None:
    study = optuna.create_study(**at)
    dist = optuna.distributions.FloatDistribution(0.0, 1.0)
    for state in states:
        study.add_trial(
            optuna.trial.create_trial(
                state=state,
                value=0.5 if state == TrialState.COMPLETE else None,
                params={"a": 0.5, "b": 0.5},
                distributions={"a": dist, "b": dist},
            )
        )


@pytest.mark.parametrize("route", ["reattach", "restore"])
def test_model_loaded_seed_is_kept_in_next_round(
    at: dict[str, str], seeds: list[int], route: str
) -> None:
    fresh(3).tune(**at)
    model = fresh(3)
    if route == "reattach":
        model.tune(resume=True, **at)
    else:
        model.restore_tuning(**at)
        model.tune(resume=True)
    model.tune(resume=True)
    assert seeds == [0, 3, 3]


def test_tuner_counts_every_state_except_waiting(
    at: dict[str, str], seeds: list[int]
) -> None:
    stored(
        at,
        TrialState.COMPLETE,
        TrialState.PRUNED,
        TrialState.FAIL,
        TrialState.RUNNING,
        TrialState.WAITING,
    )
    direct(at, n=2)
    assert seeds == [46]


def test_tuner_seed_wraps(at: dict[str, str], seeds: list[int]) -> None:
    stored(at, TrialState.COMPLETE)
    direct(at, seed=2**32 - 1)
    assert seeds == [0]


@pytest.mark.parametrize(
    ("seed", "expected"),
    [
        pytest.param(np.int32(42), 43, id="int32"),
        pytest.param(np.uint32(42), 43, id="uint32"),
        pytest.param(np.uint8(42), 43, id="uint8"),
        pytest.param(np.int64(42), 43, id="int64"),
        pytest.param(np.uint64(42), 43, id="uint64"),
        pytest.param(np.uint8(255), 256, id="uint8-max"),
        pytest.param(np.uint32(2**32 - 1), 0, id="uint32-max"),
        pytest.param(True, 2, id="bool"),
    ],
)
def test_tuner_offsets_integer_seeds_as_python_int(
    at: dict[str, str], seeds: list[int], seed: Any, expected: int
) -> None:
    stored(at, TrialState.COMPLETE)
    direct(at, seed=seed)
    assert seeds == [expected]
    assert type(seeds[0]) is int


@pytest.mark.parametrize(
    "seed",
    [
        pytest.param(None, id="none"),
        pytest.param([1, 2], id="list"),
        pytest.param(np.array([1, 2]), id="array"),
        pytest.param(np.array(42), id="scalar-array"),
    ],
)
def test_tuner_keeps_sampler_for_non_integer_seeds(
    at: dict[str, str], seeds: list[int], monkeypatch: pytest.MonkeyPatch, seed: Any
) -> None:
    stored(at, TrialState.COMPLETE)
    calls: list[Any] = []
    make = tuner.make_tpe_sampler

    def record_call(seed: Any) -> Any:
        calls.append(seed)
        return make(seed)

    monkeypatch.setattr(tuner, "make_tpe_sampler", record_call)
    direct(at, seed=seed)
    assert len(calls) == 1
    assert calls[0] is seed
    assert seeds[0] is seed


@pytest.mark.parametrize(
    ("seed", "error"),
    [
        pytest.param(42.0, TypeError, id="float"),
        pytest.param("42", TypeError, id="string"),
        pytest.param(-1, ValueError, id="negative"),
        pytest.param(2**32, ValueError, id="too-large"),
    ],
)
def test_control_tuner_rejects_invalid_seeds(
    at: dict[str, str], seed: Any, error: type[Exception]
) -> None:
    stored(at, TrialState.COMPLETE)
    with pytest.raises(error):
        direct(at, seed=seed)


def test_tuner_keeps_loaded_sampler_when_study_is_passed(
    at: dict[str, str], seeds: list[int]
) -> None:
    direct(at)
    study = direct(at)
    Tuner(DIMS, n_trials=1).tune(objective, study=study)
    assert seeds == [42, 43, 43]


@pytest.mark.parametrize("same_model", [False, True])
def test_interrupted_at_trial_four(at: dict[str, str], same_model: bool) -> None:
    model = fresh(12)
    die(model, 5, **at)
    assert trials(at)[4].state == TrialState.RUNNING
    resumed = model if same_model else fresh(12)
    resumed.tune(resume=True, **at)
    assert_no_repeats(at, 12)


def test_twice_interrupted(at: dict[str, str]) -> None:
    die(fresh(12), 5, **at)
    die(fresh(12), 5, resume=True, **at)
    assert trials(at)[9].state == TrialState.RUNNING
    fresh(12).tune(resume=True, **at)
    assert_no_repeats(at, 12)


def test_new_model_each_round(at: dict[str, str]) -> None:
    for _ in range(3):
        fresh(3).tune(resume=True, **at)
    assert_no_repeats(at, 9)


def test_interrupted_in_first_waiting_trial(at: dict[str, str]) -> None:
    fresh(2).tune(**at)
    study = load(at["storage"], at["study_name"])
    study.enqueue_trial({})
    study.enqueue_trial({})
    die(fresh(2), 1, resume=True, **at)
    assert [t.state for t in trials(at)[2:]] == [TrialState.RUNNING, TrialState.WAITING]
    fresh(2).tune(resume=True, **at)
    assert_no_repeats(at, 4)


def test_restore_each_round(at: dict[str, str]) -> None:
    fresh(3).tune(**at)
    for _ in range(2):
        model = fresh(3)
        model.restore_tuning(**at)
        model.tune(resume=True)
    assert_no_repeats(at, 9)


def scaled(trial: Any) -> tuple[float, ...]:
    positions = []
    for name, dim in sorted(trial.distributions.items()):
        value, low, high = trial.params[name], dim.low, dim.high
        if dim.log:
            value, low, high = math.log(value), math.log(low), math.log(high)
        positions.append(round((value - low) / (high - low), 9))
    return tuple(positions)


def test_wider_space_changes_relative_positions(at: dict[str, str]) -> None:
    fresh(3).tune(**at)
    fresh(3).tune(resume=True, space=WIDER, **at)
    rows = trials(at)
    assert len(rows) == 6
    assert repeats([scaled(t) for t in rows]) == 0


def test_tuner_three_attachments(at: dict[str, str]) -> None:
    for _ in range(3):
        direct(at, n=3)
    assert_no_repeats(at, 9)


def test_control_empty_model_study(at: dict[str, str], seeds: list[int]) -> None:
    stored(at)
    fresh(3).tune(resume=True, **at)
    assert seeds == [0]


def test_control_waiting_only_tuner_study(at: dict[str, str], seeds: list[int]) -> None:
    stored(at, TrialState.WAITING)
    direct(at, n=2)
    assert seeds == [42]


@pytest.mark.parametrize("rounds", [1, 3])
def test_control_new_and_held_sequences(
    at: dict[str, str], tmp_path: Path, rounds: int
) -> None:
    n = 12 if rounds == 1 else 3
    model = fresh(n)
    model.tune(**at)
    for _ in range(rounds - 1):
        model.tune(resume=True)
    rows = trials(at)
    assert len(rows) == n * rounds
    # Independently draw with the original sampler options and the same scores,
    # since TPE uses the scores of the first ten trials for later suggestions.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", optuna.exceptions.ExperimentalWarning)
        sampler = optuna.samplers.TPESampler(
            seed=0, multivariate=True, constant_liar=True
        )
    reference = optuna.create_study(storage=url(tmp_path, "ref.db"), sampler=sampler)

    def score(trial: Any) -> float:
        trial.suggest_float("learning_rate", 0.01, 0.3, log=True)
        trial.suggest_float("feature_fraction", 0.5, 1.0)
        return rows[trial.number].value

    reference.optimize(score, n_trials=len(rows))
    assert [t.params for t in rows] == [t.params for t in reference.trials]


def test_control_copied_interrupted_model_study(
    at: dict[str, str], tmp_path: Path
) -> None:
    die(fresh(12), 5, **at)
    shutil.copyfile(tmp_path / "s.db", tmp_path / "copy.db")
    copied = {**at, "storage": url(tmp_path, "copy.db")}
    fresh(12).tune(resume=True, **at)
    fresh(12).tune(resume=True, **copied)
    first, second = trials(at), trials(copied)
    assert len(first) == len(second) == 12
    assert [t.params for t in first] == [t.params for t in second]


def test_copied_tuner_study_seed(
    at: dict[str, str], tmp_path: Path, seeds: list[int]
) -> None:
    stored(at, TrialState.COMPLETE)
    shutil.copyfile(tmp_path / "s.db", tmp_path / "copy.db")
    direct(at)
    direct({**at, "storage": url(tmp_path, "copy.db")})
    assert seeds == [43, 43]


def test_changed_configured_seeds_can_repeat_sampler_seed(
    at: dict[str, str], seeds: list[int]
) -> None:
    for seed in (42, 41, 40):
        direct(at, seed=seed)
    assert seeds == [42, 42, 42]


@pytest.fixture
def trial_reads(monkeypatch: pytest.MonkeyPatch) -> list[object]:
    reads: list[object] = []
    original = optuna.Study.trials.fget
    assert original is not None

    def read(study: Any) -> Any:
        reads.append(study)
        return original(study)

    monkeypatch.setattr(optuna.Study, "trials", property(read))
    return reads


def test_control_model_stored_refusal_before_trials(
    at: dict[str, str], trial_reads: list[object]
) -> None:
    stored(at, TrialState.COMPLETE)
    trial_reads.clear()
    with pytest.raises(LizyMLError, match="already exists") as caught:
        fresh(3).tune(resume=False, **at)
    assert caught.value.code is ErrorCode.CONFIG_INVALID
    assert len(trial_reads) == 0


def test_control_tuner_direction_refusal_before_trials(
    at: dict[str, str], trial_reads: list[object]
) -> None:
    optuna.create_study(direction="maximize", **at)
    trial_reads.clear()
    with pytest.raises(LizyMLError, match="direction disagrees") as caught:
        direct(at)
    assert caught.value.code is ErrorCode.CONFIG_INVALID
    assert len(trial_reads) == 0


def test_control_tuner_dim_refusal_before_storage(
    at: dict[str, str], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def unexpected_storage(*args: Any, **kwargs: Any) -> Any:
        pytest.fail("dimension refusal contacted storage")

    for name in ("create_study", "load_study", "get_all_study_summaries"):
        monkeypatch.setattr(optuna, name, unexpected_storage)
    dims = [FloatDim("a", 0.01, 1.0, log=True, step=0.01)]
    with pytest.raises(LizyMLError, match="log=True") as caught:
        Tuner(dims, n_trials=1, **at).tune(objective)
    assert caught.value.code is ErrorCode.CONFIG_INVALID
    assert caught.value.context["reason"] == "log_with_step"
    assert not (tmp_path / "s.db").exists()
