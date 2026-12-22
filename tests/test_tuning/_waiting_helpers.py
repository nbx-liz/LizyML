"""Shared helpers for the H-0152 tests (WAITING trials after a closed round).

* :func:`round_1` -- a stored study after one closed round (two trials).
* :func:`resume` -- reattach a new Model and run one more round.
* :func:`lineage_of` / :func:`starts` / :func:`owner` / :func:`finished_in`
  -- what the stored records say about round membership.
* :func:`full_snapshot` -- everything a refusal promises not to change, read
  through the public ``BaseStorage`` API: every trial's state, params,
  distributions, system and user attributes, values and times, and the
  study's user and system attributes. ``snapshot_study`` compares neither
  the trials' system attributes nor the study's non-LizyML attributes.
* :func:`without_claim` -- plan new rounds as the code before H-0152 did
  (start at ``len(trials)``), to build the studies that code left behind.
* :func:`clock_runs_out` -- Optuna's time limit expires before the first
  trial of the next ``optimize``.
"""

from __future__ import annotations

import datetime as _dt
import types
from collections.abc import Callable
from pathlib import Path
from typing import Any

import optuna
import pytest
from optuna.distributions import FloatDistribution, IntDistribution
from optuna.storages import BaseStorage
from optuna.trial import TrialState, create_trial

from lizyml import Model
from lizyml.core import _model_tuning, _tuning_plan
from lizyml.core._tune_waiting import as_run
from lizyml.tuning import tuner as tuner_module
from lizyml.tuning.lineage import (
    Lineage,
    classify_study,
    round_of,
    trials_of_round,
)
from tests.test_tuning._resume_helpers import fast_config, frame, url

#: Fixed values inside ``fast_config``'s space (num_leaves 4..8, lr 0.05..0.3).
GOOD: dict[str, Any] = {"num_leaves": 5, "learning_rate": 0.1}
#: The distributions of ``fast_config``'s space, for ``create_trial``.
DISTRIBUTIONS = {
    "num_leaves": IntDistribution(4, 8),
    "learning_rate": FloatDistribution(0.05, 0.3, log=True),
}


def round_1(
    tmp_path: Path,
    *,
    n_trials: int = 2,
    cfg: dict[str, Any] | None = None,
    storage: Any = None,
) -> tuple[Any, dict[str, Any]]:
    """A study named ``s`` whose round 1 ran *n_trials* trials and closed."""
    target = storage if storage is not None else url(tmp_path)
    config = cfg if cfg is not None else fast_config(n_trials=n_trials)
    Model(config, data=frame()).tune(storage=target, study_name="s")
    return target, config


def resume(
    storage: Any, cfg: dict[str, Any], n_trials: int | None = 1, **kw: Any
) -> Any:
    """``tune(resume=True)`` from a new Model reattached by storage."""
    return Model(cfg, data=frame()).tune(
        resume=True, storage=storage, study_name="s", n_trials=n_trials, **kw
    )


def study_of(storage: Any) -> Any:
    """The stored study ``s``, loaded through Optuna's public API."""
    return optuna.load_study(study_name="s", storage=storage)


def lineage_of(
    storage: Any, *, without_waiting: bool = False
) -> tuple[Lineage, list[Any]]:
    """The study's lineage and its trials, read from the storage.

    ``without_waiting``: the lineage ``tune`` plans from, which does not read
    a WAITING row's ``params`` (``as_run``).
    """
    study = study_of(storage)
    trials = list(study.trials)
    read = as_run(trials) if without_waiting else trials
    return classify_study(study.user_attrs, read), trials


def starts(lineage: Lineage) -> list[int]:
    """Every round's recorded ``start_trial``."""
    return [record.start_trial for record in lineage.rounds]


def owner(lineage: Lineage, number: int) -> int:
    """The round trial *number* belongs to."""
    return round_of(lineage.rounds, number)


def finished_in(lineage: Lineage, trials: list[Any], k: int) -> int:
    """Round *k*'s trials that are not WAITING."""
    return sum(
        1
        for t in trials_of_round(lineage, k, trials)
        if t.state is not TrialState.WAITING
    )


def add_waiting(storage: Any, **kwargs: Any) -> None:
    """Add a WAITING row through ``study.add_trial`` (``create_trial`` kwargs)."""
    study_of(storage).add_trial(create_trial(state=TrialState.WAITING, **kwargs))


def add_finished(storage: Any, state: TrialState = TrialState.COMPLETE) -> None:
    """Add a finished row (COMPLETE with value 1.0, or FAIL) inside the space."""
    value = 1.0 if state is TrialState.COMPLETE else None
    study_of(storage).add_trial(
        create_trial(
            state=state,
            value=value,
            params=dict(GOOD),
            distributions=dict(DISTRIBUTIONS),
        )
    )


def _storage_object(storage: Any) -> BaseStorage:
    if isinstance(storage, BaseStorage):
        return storage
    return optuna.storages.RDBStorage(storage)


def full_snapshot(storage: Any) -> Any:
    """Every trial's fields and every study attribute (public storage API)."""
    st = _storage_object(storage)
    sid = st.get_study_id_from_name("s")
    trials = [
        (
            t.number,
            t.state.name,
            t.params,
            t.distributions,
            t.system_attrs,
            t.user_attrs,
            t.values,
            t.datetime_start,
            t.datetime_complete,
        )
        for t in st.get_all_trials(sid, deepcopy=True)
    ]
    return trials, st.get_study_user_attrs(sid), st.get_study_system_attrs(sid)


def count_writes(monkeypatch: pytest.MonkeyPatch) -> dict[str, list[Any]]:
    """Record every ``lizyml:`` attribute write and every RUNNING-to-FAIL write."""
    seen: dict[str, list[Any]] = {"attrs": [], "fail_running": []}
    real_write = tuner_module.write_study_attr
    real_fail = tuner_module.fail_running_trials

    def write(study: Any, key: str, value: Any) -> None:
        seen["attrs"].append(key)
        real_write(study, key, value)

    def fail(study: Any, numbers: Any) -> None:
        seen["fail_running"].append(tuple(numbers))
        real_fail(study, numbers)

    monkeypatch.setattr(tuner_module, "write_study_attr", write)
    monkeypatch.setattr(tuner_module, "fail_running_trials", fail)
    return seen


def without_claim(monkeypatch: pytest.MonkeyPatch) -> None:
    """Plan and admit rounds as before H-0152: new rounds start at
    ``len(trials)`` and no WAITING row is refused.

    ``raising=False`` so the same setup also runs on the code before H-0152;
    every caller asserts the starts the old code wrote, so a renamed function
    cannot make the setup a silent no-op.
    """
    monkeypatch.setattr(
        _tuning_plan, "claim_waiting_trials", lambda *a, **k: (), raising=False
    )
    monkeypatch.setattr(
        _model_tuning, "refuse_waiting_trials", lambda *a, **k: None, raising=False
    )


def clock_runs_out(monkeypatch: pytest.MonkeyPatch) -> dict[str, int]:
    """Each ``datetime.now()`` inside Optuna's optimize loop is one hour later.

    With any ``timeout`` the loop stops before its first trial: the time
    limit expires before the first trial starts. Returns the call count, so a
    caller can assert the clock was read.
    """
    from optuna.study import _optimize

    calls = {"n": 0}
    real = _dt.datetime

    class _Clock:
        @staticmethod
        def now() -> _dt.datetime:
            calls["n"] += 1
            return real(2000, 1, 1) + _dt.timedelta(hours=calls["n"])

    monkeypatch.setattr(_optimize, "datetime", types.SimpleNamespace(datetime=_Clock))
    return calls


def steer_scores(
    monkeypatch: pytest.MonkeyPatch, is_best: Callable[[dict[str, Any]], bool]
) -> None:
    """Score 0 for the trial whose raw params *is_best* likes, else 1.

    The real objective still runs, suggest path and training included; only
    its score is replaced (the regression metric is minimised).
    """
    real_build = Model._build_tune_objective

    def build(self: Model, **kwargs: Any) -> Callable[[Any], float]:
        objective = real_build(self, **kwargs)

        def steered(trial: Any) -> float:
            objective(trial)
            return 0.0 if is_best(trial.params) else 1.0

        return steered

    monkeypatch.setattr(Model, "_build_tune_objective", build)
