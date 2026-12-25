"""The sampler alone, without training: five dimensions, a synthetic objective.

"restarts" counts trials whose three float draws, scaled to the trial's own range,
equal those of an earlier trial, so a repeat behind a widened range is seen too.
"exact" counts trials whose params equal those of an earlier trial.

The replay rows are the rejected alternative: advance ``make_tpe_sampler(seed)`` by
asking for every stored trial again on an in-memory copy.
"""

from __future__ import annotations

import math
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import optuna
from candidate import derived_seed

from lizyml.tuning import tuner

optuna.logging.set_verbosity(optuna.logging.ERROR)
NARROW = {"a": (1e-3, 1e-1, True), "b": (0.0, 1.0, False), "c": (0.5, 1.0, False)}
WIDE = {"a": (1e-4, 1.0, True), "b": (-1.0, 2.0, False), "c": (0.1, 1.0, False)}
FAIL = optuna.trial.TrialState.FAIL


class Refused(Exception):
    """A trial that fails. Its own type, so an error of Optuna is not caught."""


def objective(space: dict[str, Any], fail_below: int = 0) -> Any:
    def run(trial: Any) -> float:
        score = 0.0
        for name, (low, high, log) in space.items():
            value = trial.suggest_float(name, low, high, log=log)
            score += ((math.log(value) + 4) / 4 if log else value - 0.7) ** 2
        score += (trial.suggest_int("n", 10, 200) - 90) ** 2 / 1e4
        score += 0.1 * (trial.suggest_categorical("k", ["x", "y", "z"]) != "y")
        if trial.number < fail_below:
            raise Refused
        return score

    return run


def replayed(study: Any, seed: int, *, reset: bool) -> Any:
    sampler = tuner.make_tpe_sampler(seed)
    copy = optuna.create_study(direction="minimize", sampler=sampler)
    for old in study.trials:
        trial = copy.ask()
        for name, dist in old.distributions.items():
            trial._suggest(name, dist)
        # The copy's history holds the stored params, not the ones drawn again.
        for name, dist in old.distributions.items():
            copy._storage.set_trial_param(
                trial._trial_id, name, dist.to_internal_repr(old.params[name]), dist
            )
        if old.state.name == "COMPLETE":
            copy.tell(trial, old.value)
        else:
            copy.tell(trial, state=FAIL)
    if reset:  # the sampler caches the search space of the study it last saw
        sampler._search_space = type(sampler._search_space)(include_pruned=True)
    return sampler


def run(
    seed: int,
    rule: str,
    stops: list[int],
    total: int,
    *,
    widen: bool = False,
    fail_below: int = 0,
    sqlite: bool = False,
) -> list[Any]:
    """Reload the study after each stop; ``rule="held"`` keeps the first sampler."""
    with tempfile.TemporaryDirectory() as root:
        storage: Any = optuna.storages.InMemoryStorage()
        if sqlite:
            storage = f"sqlite:///{Path(root) / 's.db'}"
        study = tuner.create_study("minimize", seed, storage=storage, study_name="s")
        for i, until in enumerate([*stops, total]):
            if i and rule != "held":
                study = tuner.load_stored_study(storage, "s", seed)
                if rule.startswith("replay"):
                    study.sampler = replayed(study, seed, reset="reset" in rule)
                elif rule != "current":
                    study.sampler = tuner.make_tpe_sampler(
                        derived_seed(seed, study.trials, rule)
                    )
            space = WIDE if widen and i else NARROW
            study.optimize(
                objective(space, fail_below),
                n_trials=until - len(study.trials),
                catch=(Refused,),
            )
        return list(study.trials)


def scaled(trial: Any) -> tuple[float, ...]:
    out = []
    for name in ("a", "b", "c"):
        d, v = trial.distributions[name], trial.params[name]
        lo, hi = (math.log(d.low), math.log(d.high)) if d.log else (d.low, d.high)
        out.append(round(((math.log(v) if d.log else v) - lo) / (hi - lo), 9))
    return tuple(out)


def repeats(trials: list[Any], key: Any) -> int:
    return len(trials) - len({key(t) for t in trials})


SCENARIOS: dict[str, dict[str, Any]] = {
    "no stop": {"stops": [], "total": 20},
    **{
        f"stop after {k}": {"stops": [k], "total": 20}
        for k in (0, 1, 4, 5, 8, 9, 10, 13)
    },
    "stop after 4 and 8": {"stops": [4, 8], "total": 20},
    "first 12 fail, stop after 12": {"stops": [12], "total": 24, "fail_below": 12},
    "stop after 5, then a wider range": {"stops": [5], "total": 20, "widen": True},
}


def main() -> None:
    seeds = range(10)
    print(f"optuna {optuna.__version__} python {sys.version.split()[0]}, 10 seeds")
    print("restarts / exact, min-max over the seeds")
    for name, kw in SCENARIOS.items():
        cells = []
        for rule in ("current", "started"):
            runs = [run(seed, rule, **kw) for seed in seeds]
            r = [repeats(t, scaled) for t in runs]
            e = [repeats(t, lambda t: tuple(sorted(t.params.items()))) for t in runs]
            cells.append(f"{rule} {min(r)}-{max(r)} / {min(e)}-{max(e)}")
        print(f"  {name:34s} " + " | ".join(cells))

    print("stop after 4, the same trials as with no reload (3 seeds)")
    for rule in ("started", "replay", "replay+reset"):
        for sqlite in (False, True):
            try:
                same = sum(
                    [t.params for t in run(s, rule, [4], 20, sqlite=sqlite)]
                    == [t.params for t in run(s, "held", [4], 20, sqlite=sqlite)]
                    for s in range(3)
                )
                text = f"{same}/3"
            except Exception as exc:
                text = f"{type(exc).__name__}: {exc}"
            print(f"  {rule:14s} {'SQLite' if sqlite else 'memory'} {text}")

    study = tuner.create_study("minimize", 0)
    study.optimize(objective(NARROW), n_trials=300)
    start = time.perf_counter()
    replayed(study, 0, reset=True)
    print(f"replay of 300 trials: {time.perf_counter() - start:.1f} s")


if __name__ == "__main__":
    main()
