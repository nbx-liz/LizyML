"""Positive controls for the revised #432 predicate (measurement only).

Usage (cwd = repo root):
    env PYTHONPATH=$PWD:$PWD/docs/audits/2026-11-i432 .venv/bin/python \
        docs/audits/2026-11-i432/positive_controls.py > docs/audits/2026-11-i432/positive_controls.out

Each case builds a fresh SQLite study, then runs ``Model._plan_tune`` (phases
A to D, which write nothing) and ``predicate.evaluate`` on its result.
"""

from __future__ import annotations

import copy
import os
import sys
import warnings
from typing import Any

sys.path.insert(0, os.getcwd())

import optuna  # noqa: E402
import predicate  # noqa: E402
from optuna.distributions import FloatDistribution, IntDistribution  # noqa: E402
from optuna.trial import TrialState, create_trial  # noqa: E402

from lizyml import Model  # noqa: E402
from tests.test_tuning._resume_helpers import fast_config, frame, space_of  # noqa: E402

optuna.logging.set_verbosity(optuna.logging.ERROR)
warnings.simplefilter("ignore")
DIR = "/tmp/claude-1000/-home-rem-repos-LizyML/8a6bdac2-e5b9-4be2-a2c4-1b26b17d088f/scratchpad/i432-audit"
os.makedirs(DIR, exist_ok=True)
GOOD = {"num_leaves": 5, "learning_rate": 0.1}


def url_for(case: str) -> str:
    p = os.path.join(DIR, f"{case}.db")
    if os.path.exists(p):
        os.remove(p)
    return f"sqlite:///{p}"


def study_of(url: str) -> Any:
    return optuna.load_study(study_name="s", storage=url)


def round1(case: str, n: int = 2) -> tuple[str, dict[str, Any]]:
    url = url_for(case)
    cfg = fast_config(n_trials=n)
    Model(cfg, data=frame()).tune(storage=url, study_name="s")
    return url, cfg


def resume(url: str, cfg: dict[str, Any], n: int = 1, **kw: Any) -> None:
    try:
        Model(cfg, data=frame()).tune(
            resume=True, storage=url, study_name="s", n_trials=n, **kw
        )
    except Exception as e:  # noqa: BLE001 -- printed; the probe goes on
        print(f"    (resume raised {type(e).__name__})")


def verdict(url: str, cfg: dict[str, Any], n: int = 1, **kw: Any) -> dict[str, Any]:
    m = Model(cfg, data=frame())
    ctx = m._plan_tune(
        None,
        resume=True,
        n_trials=n,
        expand_boundary=None,
        boundary_threshold=0.05,
        storage=url,
        study_name="s",
        space=kw.get("space"),
    )
    return predicate.evaluate(ctx.plan, ctx.lineage, list(ctx.target.study.trials))


def report(name: str, expect: str, fn: Any) -> None:
    print(f"== {name}  (expect: {expect})")
    try:
        r = fn()
    except Exception as e:  # noqa: BLE001
        print(f"    CANNOT EVALUATE: {type(e).__name__}: {str(e)[:300]}")
        return
    got = r["refusal"] or "no refusal"
    print(
        f"    kind={r['kind']} L={r['L']} S={r['S']} today_start={r['today_start_trial']}"
        f" waiting={r['waiting']} claimed={r['claimed']} runs_optimize={r['runs_optimize']}"
    )
    print(f"    verdict={got} {r.get('why', '')}")


def c_q1a() -> dict[str, Any]:
    url, cfg = round1("q1a")
    study_of(url).enqueue_trial(GOOD)
    return verdict(url, cfg)


def c_q4_initial() -> dict[str, Any]:
    url, cfg = round1("q4i")
    s = study_of(url)
    for lr in (0.07, 0.08, 0.09):
        s.enqueue_trial({"num_leaves": 5, "learning_rate": lr})
    return verdict(url, cfg)


def c_q4_final() -> dict[str, Any]:
    url, cfg = round1("q4f")
    s = study_of(url)
    for lr in (0.07, 0.08, 0.09):
        s.enqueue_trial({"num_leaves": 5, "learning_rate": lr})
    resume(url, cfg)
    resume(url, cfg)
    return verdict(url, cfg)


def c_interrupted_o() -> dict[str, Any]:
    url, cfg = round1("io")
    study_of(url).enqueue_trial(GOOD)
    real = Model._run_tune_round

    def boom(self: Any, *a: Any, **k: Any) -> None:
        raise KeyboardInterrupt

    Model._run_tune_round = boom  # type: ignore[method-assign]
    try:
        try:
            Model(cfg, data=frame()).tune(
                resume=True, storage=url, study_name="s", n_trials=1
            )
        except KeyboardInterrupt:
            pass
    finally:
        Model._run_tune_round = real  # type: ignore[method-assign]
    return verdict(url, cfg)


def c_waiting_then_complete() -> dict[str, Any]:
    url, cfg = round1("wc")
    s = study_of(url)
    s.enqueue_trial(GOOD)
    s.add_trial(
        create_trial(
            value=1.0,
            params={"num_leaves": 5, "learning_rate": 0.1},
            distributions={
                "num_leaves": IntDistribution(4, 8),
                "learning_rate": FloatDistribution(0.05, 0.3, log=True),
            },
        )
    )
    return verdict(url, cfg)


def c_template() -> dict[str, Any]:
    url, cfg = round1("tpl")
    study_of(url).add_trial(
        create_trial(
            state=TrialState.WAITING,
            params={"num_leaves": 5},
            distributions={"num_leaves": IntDistribution(4, 8)},
        )
    )
    return verdict(url, cfg)


def fixed_case(case: str, fixed: dict[str, Any], **kw: Any) -> Any:
    def run() -> dict[str, Any]:
        url, cfg = round1(case)
        study_of(url).enqueue_trial(fixed, skip_if_exists=False)
        return verdict(url, cfg, **kw)

    return run


def c_cat_true() -> dict[str, Any]:
    url, cfg = round1("cat")
    sp = space_of(cfg)
    sp["max_depth"] = {"type": "categorical", "choices": [3]}
    study_of(url).enqueue_trial({**GOOD, "max_depth": True}, skip_if_exists=False)
    return verdict(url, cfg, space=sp)


def c_cat_ok() -> dict[str, Any]:
    url, cfg = round1("catok")
    sp = space_of(cfg)
    sp["max_depth"] = {"type": "categorical", "choices": [3]}
    study_of(url).enqueue_trial({**GOOD, "max_depth": 3}, skip_if_exists=False)
    return verdict(url, cfg, space=sp)


def c_malformed() -> dict[str, Any]:
    url, cfg = round1("mal")
    s = study_of(url)
    s.enqueue_trial(GOOD)
    t = s.trials[-1]
    s._storage.set_trial_system_attr(t._trial_id, "fixed_params", [1, 2])
    return verdict(url, cfg)


def c_zero_budget() -> dict[str, Any]:
    url, cfg = round1("zb")
    study_of(url).enqueue_trial(GOOD)
    return verdict(url, cfg, n=0)


def c_after_zero_budget() -> dict[str, Any]:
    url, cfg = round1("azb")
    study_of(url).enqueue_trial(GOOD)
    resume(url, cfg, n=0)
    return verdict(url, cfg)


def c_precedence() -> dict[str, Any]:
    url, cfg = round1("prec")
    s = study_of(url)
    s.enqueue_trial(GOOD)
    s.add_trial(
        create_trial(
            value=1.0,
            params={"num_leaves": 5, "learning_rate": 0.1},
            distributions={
                "num_leaves": IntDistribution(4, 8),
                "learning_rate": FloatDistribution(0.05, 0.3, log=True),
            },
        )
    )
    s.enqueue_trial({**GOOD, "num_leaves": 50}, skip_if_exists=False)
    return verdict(url, cfg)


def cat_case(case: str, choice: Any, value: Any) -> Any:
    def run() -> dict[str, Any]:
        url, cfg = round1(case)
        sp = space_of(cfg)
        sp["max_depth"] = {"type": "categorical", "choices": [choice]}
        study_of(url).enqueue_trial(
            {**GOOD, "max_depth": value}, skip_if_exists=False
        )
        return verdict(url, cfg, space=sp)

    return run


def in_memory(case: str, fixed: Any) -> Any:
    """Replace #2's fixed_params on an in-memory copy of the planned trials.

    The SQLite storage JSON-encodes system attributes, so a non-str key comes
    back as a str and ``json.dumps`` refuses an int above Python's digit limit.
    Both are reachable through an in-memory storage; the predicate is judged on
    the copied FrozenTrial.
    """

    def run() -> dict[str, Any]:
        url, cfg = round1(case)
        study_of(url).enqueue_trial(GOOD)
        m = Model(cfg, data=frame())
        ctx = m._plan_tune(
            None,
            resume=True,
            n_trials=1,
            expand_boundary=None,
            boundary_threshold=0.05,
            storage=url,
            study_name="s",
            space=None,
        )
        trials = [copy.deepcopy(t) for t in ctx.target.study.trials]
        trials[2]._system_attrs = {**trials[2]._system_attrs, "fixed_params": fixed}
        return predicate.evaluate(ctx.plan, ctx.lineage, trials)

    return run


def c_null_fixed() -> dict[str, Any]:
    url, cfg = round1("nullf")
    s = study_of(url)
    s.enqueue_trial(GOOD)
    t = s.trials[-1]
    s._storage.set_trial_system_attr(t._trial_id, "fixed_params", None)
    return verdict(url, cfg)


CASES = [
    ("q1a one trailing WAITING", "claimed, S=2, no refusal", c_q1a),
    ("q4 initial (#2-#4 WAITING)", "S=2, no refusal", c_q4_initial),
    ("q4 final damaged (starts [0,5,5], #4 WAITING)", "(b)", c_q4_final),
    ("interrupted O (round 2 start 3, #2 WAITING)", "(b) on resume", c_interrupted_o),
    ("WAITING then COMPLETE via add_trial", "(b)", c_waiting_then_complete),
    ("WAITING template with params/distributions", "(a)", c_template),
    ("fixed num_leaves=50 out of range", "(a)", fixed_case("fo", {**GOOD, "num_leaves": 50})),
    ("fixed learning_rate=0.9 out of range", "(a)", fixed_case("fl", {**GOOD, "learning_rate": 0.9})),
    ("fixed unknown name zzz", "(a)", fixed_case("fu", {**GOOD, "zzz": 1})),
    ("categorical True vs choices [3]", "(a)", c_cat_true),
    ("categorical 3 vs choices [3] (negative control)", "no refusal", c_cat_ok),
    ("fixed_params malformed (list)", "(a)", c_malformed),
    ("zero-budget new round with trailing WAITING", "no claim, S=3, no refusal", c_zero_budget),
    ("optimizing resume after a zero-budget round", "(b)", c_after_zero_budget),
    ("precedence: WAITING below S plus an (a) row in the trailing block", "(b)", c_precedence),
    ("fixed learning_rate=10**400", "(a)", fixed_case("big", {**GOOD, "learning_rate": 10**400})),
    ("fixed_params explicit null", "(a)", c_null_fixed),
    ("categorical True vs choices [1]", "(a)", cat_case("cat1", 1, True)),
    ("categorical 3.0 vs choices [3]", "(a)", cat_case("cat30", 3, 3.0)),
    ("categorical NaN vs choices [NaN] (negative control)", "no refusal", cat_case("catnan", float("nan"), float("nan"))),
    ("fixed num_leaves=5.0 (float on an int dimension)", "(a)", fixed_case("fint", {**GOOD, "num_leaves": 5.0})),
    ("fixed learning_rate=True (bool on a numeric dimension)", "(a)", fixed_case("fbool", {**GOOD, "learning_rate": True})),
    ("fixed learning_rate=0 (zero on a log dimension)", "(a)", fixed_case("flog0", {**GOOD, "learning_rate": 0})),
    ("fixed_params with a non-str key (in memory)", "(a)", in_memory("nsk", {1: 5, "learning_rate": 0.1})),
    ("fixed learning_rate=10**5000 (in memory, above the digit limit)", "(a), no exception", in_memory("huge", {**GOOD, "learning_rate": 10**5000})),
]

if __name__ == "__main__":
    for name, expect, fn in CASES:
        report(name, expect, fn)
