"""The seed of the sampler that draws, at each public entry point, on SQLite.

``Study.optimize`` is watched, so a seed is the one of the sampler a call ran with.
The test config of the Model cases has seed 0. Each line is asserted against the expected seeds; "repeats" as in probe_model.py.
"""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path
from typing import Any

import candidate
import optuna
from optuna.trial import TrialState
from probe_model import fresh

from lizyml.core.exceptions import LizyMLError
from lizyml.tuning import FloatDim, Tuner, tuner
from tests.test_tuning._resume_helpers import url

TOP = 2**32 - 1
DIST = optuna.distributions.FloatDistribution(0.0, 1.0)
used: list[int] = []
reads = {"trials": 0}

_make = tuner.make_tpe_sampler
_optimize = optuna.Study.optimize
_trials = optuna.Study.trials


def make(seed: int) -> Any:
    sampler = _make(seed)
    sampler.probe_seed = seed
    return sampler


def optimize(self: Any, *args: Any, **kw: Any) -> Any:
    used.append(self.sampler.probe_seed)
    return _optimize(self, *args, **kw)


def trials(self: Any) -> Any:
    reads["trials"] += 1
    return _trials.fget(self)


tuner.make_tpe_sampler = make
optuna.Study.optimize = optimize
optuna.Study.trials = property(trials)


def check(label: str, rule: str, current: list[int], started: list[int]) -> None:
    got = list(used)
    used.clear()
    assert got == (current if rule == "current" else started), (label, rule, got)
    print(f"  {label:52s} {got}")


def direct(at: dict[str, str], seed: int, n_trials: int = 1) -> Any:
    dims = [FloatDim("a", 0.0, 1.0)]
    return Tuner(dims, n_trials=n_trials, seed=seed, **at).tune(
        lambda t: t.suggest_float("a", 0.0, 1.0)
    )[1]


def stored(at: dict[str, str], *states: TrialState) -> None:
    study = optuna.create_study(**at)
    for state in states:
        study.add_trial(
            optuna.trial.create_trial(
                state=state,
                value=0.5 if state == TrialState.COMPLETE else None,
                params={"a": 0.5},
                distributions={"a": DIST},
            )
        )


def scenarios(root: Path, rule: str) -> None:
    def at(name: str) -> dict[str, str]:
        return {"storage": url(root, f"{name}.db"), "study_name": "s"}

    fresh(3).tune(**at("a"))
    model = fresh(3)
    model.tune(resume=True, **at("a"))
    model.tune(resume=True)
    label = "Model.tune: new, loaded with 3 trials, then held"
    check(label, rule, [0, 0, 0], [0, 3, 3])

    fresh(3).tune(**at("b"))
    model = fresh(3)
    model.restore_tuning(**at("b"))
    model.tune(resume=True)
    model.tune(resume=True)
    label = "Model.restore_tuning with 3 trials, then 2 rounds"
    check(label, rule, [0, 0, 0], [0, 3, 3])

    stored(at("c"))
    fresh(3).tune(resume=True, **at("c"))
    check("Model.tune: loaded with no trial", rule, [0], [0])

    states = ("COMPLETE", "PRUNED", "FAIL", "RUNNING", "WAITING")
    stored(at("d"), *(TrialState[s] for s in states))
    direct(at("d"), 42, n_trials=2)  # the first one runs the WAITING trial
    check("Tuner.tune: loaded with one trial of each state", rule, [42], [46])
    stored(at("e"), TrialState.WAITING)
    direct(at("e"), 42, n_trials=2)
    check("Tuner.tune: loaded with one WAITING trial", rule, [42], [42])
    stored(at("f"), TrialState.COMPLETE)
    direct(at("f"), TOP)
    check("Tuner.tune: seed 2**32 - 1, one COMPLETE trial", rule, [TOP], [0])

    direct(at("g"), 42)
    study = direct(at("g"), 42)
    Tuner([FloatDim("a", 0.0, 1.0)], n_trials=1).tune(
        lambda t: t.suggest_float("a", 0.0, 1.0), study=study
    )
    check("Tuner.tune: new, loaded, then study=", rule, [42] * 3, [42, 43, 43])

    for seed in (42, 41, 40):
        study = direct(at("h"), seed)
    points = [t.params["a"] for t in study.trials]
    repeats = 3 - len(set(points))
    assert repeats == (0 if rule == "current" else 2), (rule, points)
    label = f"Tuner.tune: seeds 42, 41, 40; repeats {repeats}"
    check(label, rule, [42, 41, 40], [42, 42, 42])

    code = "not refused"
    before = reads["trials"]
    try:
        fresh(3).tune(**at("a"))
    except LizyMLError as exc:
        code = exc.code.name
    read = reads["trials"] - before
    assert (code, read) == ("CONFIG_INVALID", 0), (rule, code, read)
    print(f"  resume=False on a stored study: {code}, reads of the trials: {read}")


def main() -> None:
    print(f"optuna {optuna.__version__} python {sys.version.split()[0]}")
    for rule in ("current", "started"):
        candidate.install(rule)
        print(f"{rule}: sampler seed of each optimize call")
        with tempfile.TemporaryDirectory() as root:
            scenarios(Path(root), rule)


if __name__ == "__main__":
    main()
