"""Repeated trials through Model.tune, Model.restore_tuning and Tuner.tune on SQLite.

Trains 3-tree models on 80 rows, 2 folds; two continuous dimensions. The seed
is 0 for Model (the test config) and 42 for Tuner (its default).
"""

from __future__ import annotations

import logging
import math
import shutil
import sys
import tempfile
import warnings
from pathlib import Path
from typing import Any

import candidate
import optuna
import pytest

from lizyml import Model
from lizyml.tuning import FloatDim, Tuner
from tests.test_tuning._resume_helpers import (
    ProcessDeath,
    die_in_objective,
    fast_config,
    frame,
    load,
    url,
)

warnings.simplefilter("ignore")
logging.disable(logging.CRITICAL)
optuna.logging.set_verbosity(optuna.logging.ERROR)
SPACE = {
    "learning_rate": {"type": "float", "low": 0.01, "high": 0.3, "log": True},
    "feature_fraction": {"type": "float", "low": 0.5, "high": 1.0},
}


WIDER = {
    "learning_rate": {"type": "float", "low": 0.001, "high": 1.0, "log": True},
    "feature_fraction": {"type": "float", "low": 0.2, "high": 1.0},
}


def fresh(n: int) -> Model:
    cfg = fast_config(n_trials=n)
    cfg["tuning"]["optuna"]["space"] = SPACE
    return Model(cfg, data=frame())


def die(model: Model, call: int, **kw: Any) -> None:
    with pytest.MonkeyPatch.context() as mp:
        die_in_objective(mp, model, at_call=call)
        with pytest.raises(ProcessDeath):
            model.tune(**kw)


def params(at: dict[str, str]) -> list[dict[str, Any]]:
    return [t.params for t in load(at["storage"], "s").trials]


def show(label: str, at: dict[str, str]) -> None:
    trials = load(at["storage"], "s").trials
    keys = [tuple(sorted(t.params.items())) for t in trials]
    states = "".join(t.state.name[0] for t in trials)
    print(f"  {label:42s} {states:13s} repeats {len(keys) - len(set(keys))}")


def scaled(trial: Any) -> tuple[float, ...]:
    """The params as positions inside the trial's own ranges."""
    out = []
    for name, d in sorted(trial.distributions.items()):
        value, low, high = trial.params[name], d.low, d.high
        if d.log:
            value, low, high = math.log(value), math.log(low), math.log(high)
        out.append(round((value - low) / (high - low), 9))
    return tuple(out)


def scenarios(root: Path) -> tuple[list[Any], list[Any]]:
    def at(i: int) -> dict[str, str]:
        return {"storage": url(root, f"{i}.db"), "study_name": "s"}

    fresh(12).tune(**at(0))
    show("uninterrupted", at(0))

    model = fresh(3)
    model.tune(**at(1))
    for _ in range(2):
        model.tune(resume=True)
    show("3 rounds of 3, one Model", at(1))

    die(fresh(12), 5, **at(2))
    shutil.copy(root / "2.db", root / "3.db")
    fresh(12).tune(resume=True, **at(2))
    show("die in trial 4, resume", at(2))
    fresh(12).tune(resume=True, **at(3))
    print("  that stored state continued again: same trials", params(at(2)) == params(at(3)))

    model = fresh(12)
    die(model, 5, **at(4))
    model.tune(resume=True, **at(4))
    show("die in trial 4, resume in the same Model", at(4))

    die(fresh(12), 5, **at(5))
    die(fresh(12), 5, resume=True, **at(5))
    fresh(12).tune(resume=True, **at(5))
    show("die in trial 4 and in trial 9", at(5))

    for _ in range(3):
        fresh(3).tune(resume=True, **at(6))
    show("3 rounds of 3, new Model each", at(6))

    fresh(3).tune(**at(7))
    for _ in range(2):
        model = fresh(3)
        model.restore_tuning(**at(7))
        model.tune(resume=True)
    show("3 rounds of 3, restore_tuning each", at(7))

    fresh(2).tune(**at(8))
    study = load(at(8)["storage"], "s")
    study.enqueue_trial({})
    study.enqueue_trial({})
    die(fresh(2), 1, resume=True, **at(8))
    fresh(2).tune(resume=True, **at(8))
    show("2 WAITING trials, die in the first", at(8))

    fresh(3).tune(**at(10))
    fresh(3).tune(resume=True, space=WIDER, **at(10))
    show("round 2 in a new Model, wider space=", at(10))
    points = [scaled(t) for t in load(at(10)["storage"], "s").trials]
    print("    the same points inside the ranges:", len(points) - len(set(points)))

    dims = [FloatDim("a", 0.0, 1.0), FloatDim("b", 0.0, 1.0)]
    for _ in range(3):
        Tuner(dims, n_trials=3, **at(9)).tune(
            lambda t: t.suggest_float("a", 0, 1) + t.suggest_float("b", 0, 1)
        )
    show("Tuner.tune 3 times, 3 trials each", at(9))
    return params(at(0)), params(at(1))


def main() -> None:
    print(f"optuna {optuna.__version__} python {sys.version.split()[0]}")
    held = []
    for rule in candidate.RULES:
        candidate.install(rule)
        print(rule)
        with tempfile.TemporaryDirectory() as root:
            held.append(scenarios(Path(root)))
    print("first two scenarios give the same trials under every rule:",
          all(h == held[0] for h in held))


if __name__ == "__main__":
    main()
