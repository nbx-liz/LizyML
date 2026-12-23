"""#464 / H-0155: what each entry point does with a seed outside 0 .. 2**32 - 1.

    PYTHONPATH=. python docs/audits/2026-12-i464/probe_seeds.py > probe_seeds.txt

Synthetic data only. Prints one line per (surface, seed): ``ok`` with a digest
of the OOF predictions, the ``LizyMLError`` code, or ``BARE`` with the type of
the exception and the last lizyml frame it passed.
"""

from __future__ import annotations

import hashlib
import logging
import tempfile
import warnings
from collections.abc import Callable
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import optuna
import pandas as pd

from lizyml import Model
from lizyml.core.exceptions import LizyMLError

SEEDS = {
    "-1": -1,
    "0": 0,
    "2**31-1": 2**31 - 1,
    "2**31": 2**31,
    "2**32-1": 2**32 - 1,
    "2**32": 2**32,
    "10**639": 10**639,
}
N = 120
KFOLD = {"method": "kfold", "n_splits": 2}
STRATIFIED = {"method": "stratified_kfold", "n_splits": 2}


def _frames() -> tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(0)
    base = pd.DataFrame(rng.normal(size=(N, 4)), columns=list("abcd"))
    base["g"] = np.repeat(np.arange(N // 6), 6)
    base["t"] = pd.date_range("2024-01-01", periods=N)
    signal = base["a"] + rng.normal(size=N)
    return base.assign(y=signal), base.assign(y=(signal > 0).astype(int))


REG, BIN = _frames()


def cfg(
    task: str,
    split: dict[str, Any],
    *,
    seed: int = 42,
    inner: dict[str, Any] | None = None,
    calibration: dict[str, Any] | None = None,
    tuning: bool = False,
) -> dict[str, Any]:
    params = {
        "n_estimators": 5,
        "bagging_fraction": 0.5,
        "bagging_freq": 1,
        "feature_fraction": 0.5,
    }
    data: dict[str, Any] = {"target": "y"}
    exclude = {"g", "t"}
    if "group" in split["method"]:
        data["group_col"] = "g"
        exclude -= {"g"}
    if split["method"] == "time_series":
        data["time_col"] = "t"
        exclude -= {"t"}
    stopping: dict[str, Any] = {"enabled": True, "rounds": 3}
    if inner is not None:
        stopping["inner_valid"] = inner
    out: dict[str, Any] = {
        "config_version": 1,
        "task": task,
        "data": data,
        "features": {"exclude": sorted(exclude)},
        "split": split,
        "model": {"name": "lgbm", "params": params, "min_data_in_leaf_ratio": 0.02},
        "training": {"seed": seed, "early_stopping": stopping},
    }
    if calibration is not None:
        out["calibration"] = calibration
    if tuning:
        space = {"learning_rate": {"type": "float", "low": 0.05, "high": 0.1}}
        out["tuning"] = {"optuna": {"params": {"n_trials": 1}, "space": space}}
    return out


def isotonic(**params: Any) -> dict[str, Any]:
    return {"method": "isotonic", "n_splits": 2, "params": params}


def fit(config: dict[str, Any]) -> str:
    model = Model(config)
    result = model.fit(data=REG if config["task"] == "regression" else BIN)
    return hashlib.sha256(result.oof_pred.tobytes()).hexdigest()[:8]


def tune(config: dict[str, Any], **kw: Any) -> str:
    Model(config).tune(data=REG if config["task"] == "regression" else BIN, **kw)
    return "tuned"


def stored(seed: int, call: str) -> str:
    kw = {"storage": f"sqlite:///{tempfile.mkdtemp()}/s.db", "study_name": "s"}
    tune(cfg("regression", KFOLD, tuning=True), **kw)
    model = Model(cfg("regression", KFOLD, seed=seed, tuning=True))
    if call == "resume":
        model.tune(data=REG, resume=True, n_trials=1, **kw)
    else:
        model.restore_tuning(data=REG, **kw)
    return "done"


def outcome(call: Callable[[], Any]) -> str:
    try:
        return f"ok {call()}"
    except LizyMLError as exc:
        return f"{exc.code.name} {exc.context.get('reason') or ''}".rstrip()
    except Exception as exc:  # noqa: BLE001 - the outcome measured
        where, tb = "", exc.__traceback__
        while tb:
            file = Path(tb.tb_frame.f_code.co_filename)
            if "lizyml" in file.parts:
                where = f"{file.name}:{tb.tb_lineno}"
            tb = tb.tb_next
        return f"BARE {type(exc).__name__} at {where}"


GROUPS = {"method": "group_kfold", "n_splits": 2}
STRATIFIED_GROUPS = {"method": "stratified_group_kfold", "n_splits": 2}
TIME = {"method": "time_series", "n_splits": 2}
HOLDOUT = {"method": "holdout"}

SURFACES: dict[str, Callable[[int], Any]] = {
    "training.seed | fit, kfold": lambda s: fit(cfg("regression", KFOLD, seed=s)),
    "training.seed | fit, stratified_kfold": lambda s: fit(
        cfg("binary", STRATIFIED, seed=s)
    ),
    "training.seed | fit, stratified_group_kfold": lambda s: fit(
        cfg("binary", STRATIFIED_GROUPS, seed=s)
    ),
    "training.seed | fit, group_kfold": lambda s: fit(
        cfg("regression", GROUPS, seed=s)
    ),
    "training.seed | fit, time_series": lambda s: fit(cfg("regression", TIME, seed=s)),
    "training.seed | fit, kfold with split.random_state=1": lambda s: fit(
        cfg("regression", {**KFOLD, "random_state": 1}, seed=s)
    ),
    "training.seed | tune": lambda s: tune(
        cfg("regression", KFOLD, seed=s, tuning=True)
    ),
    "training.seed | tune(resume=True), stored seed 42": lambda s: stored(s, "resume"),
    "training.seed | restore_tuning, stored seed 42": lambda s: stored(s, "restore"),
    "training.seed | estimate_memory": lambda s: (
        Model(cfg("regression", KFOLD, seed=s)).estimate_memory(data=REG).num_leaves
    ),
    "training.seed | estimate_tune_memory": lambda s: (
        Model(cfg("regression", KFOLD, seed=s, tuning=True))
        .estimate_tune_memory(data=REG)
        .status
    ),
    "split.random_state | fit, kfold": lambda s: fit(
        cfg("regression", {**KFOLD, "random_state": s})
    ),
    "split.random_state | fit, kfold shuffle=false (unused)": lambda s: fit(
        cfg("regression", {**KFOLD, "shuffle": False, "random_state": s})
    ),
    "split.random_state | fit, stratified_kfold": lambda s: fit(
        cfg("binary", {**STRATIFIED, "random_state": s})
    ),
    "split.random_state | fit, stratified_group_kfold": lambda s: fit(
        cfg("binary", {**STRATIFIED_GROUPS, "random_state": s})
    ),
    "split.random_state | fit, stratified_group_kfold shuffle=false (unused)": (
        lambda s: fit(
            cfg(
                "binary",
                {**STRATIFIED_GROUPS, "shuffle": False, "random_state": s},
            )
        )
    ),
    "split.random_state | tune, kfold": lambda s: tune(
        cfg("regression", {**KFOLD, "random_state": s}, tuning=True)
    ),
    "inner_valid.random_state | fit, holdout": lambda s: fit(
        cfg("regression", KFOLD, inner={**HOLDOUT, "random_state": s})
    ),
    "inner_valid.random_state | fit, holdout stratify": lambda s: fit(
        cfg("binary", KFOLD, inner={**HOLDOUT, "stratify": True, "random_state": s})
    ),
    "inner_valid.random_state | fit, group_holdout (unused)": lambda s: fit(
        cfg("regression", GROUPS, inner={"method": "group_holdout", "random_state": s})
    ),
    "calibration.params.seed | fit, isotonic": lambda s: fit(
        cfg("binary", KFOLD, calibration=isotonic(seed=s))
    ),
    "calibration.params.seed | tune, isotonic": lambda s: tune(
        cfg("binary", KFOLD, calibration=isotonic(seed=s), tuning=True)
    ),
}


def lightgbm_model(seed: int) -> str:
    params = {
        "objective": "regression",
        "verbose": -1,
        "bagging_fraction": 0.5,
        "bagging_freq": 1,
        "feature_fraction": 0.5,
        "num_threads": 1,
        "seed": seed,
    }
    x, y = REG[list("abcd")], REG["y"]
    text = lgb.train(params, lgb.Dataset(x, y), 5).model_to_string()
    trees, found, _ = text.partition("\nparameters:")
    assert found
    return hashlib.sha256(trees.encode()).hexdigest()


def main() -> None:
    warnings.simplefilter("ignore")
    logging.disable(logging.CRITICAL)
    optuna.logging.set_verbosity(optuna.logging.CRITICAL)
    for name, run in SURFACES.items():
        print(f"== {name}")
        for label, seed in SEEDS.items():
            print(f"{label:8} {outcome(lambda run=run, seed=seed: run(seed))}")

    print("== calibration.params.seed, other spellings and types | fit, isotonic")
    values = (1.5, -1.0, "7", "-7", "x", True, None)
    for name in ("seed", "random_state"):
        for value in values:
            config = cfg("binary", KFOLD, calibration=isotonic(**{name: value}))
            print(f"{name}={value!r}: {outcome(lambda c=config: fit(c))}")

    print("== what a failing call leaves")
    out = Path(tempfile.mkdtemp())
    config = cfg("regression", KFOLD, seed=-1)
    got = outcome(lambda: Model(config, output_dir=out).fit(data=REG))
    print(f"fit, training.seed=-1: {got}; run directories: {len(list(out.iterdir()))}")
    url = f"sqlite:///{tempfile.mkdtemp()}/s.db"
    config = cfg("regression", {**KFOLD, "random_state": -1}, tuning=True)
    got = outcome(lambda: tune(config, storage=url, study_name="s"))
    study = optuna.load_study(study_name="s", storage=url)
    states = [t.state.name for t in study.trials]
    print(f"tune, split.random_state=-1: {got}; stored trials: {states}")

    print("== a saved model with such a seed")
    for seed in (-1, 2**32):
        model = Model(cfg("regression", TIME, seed=seed))
        model.fit(data=REG)
        path = Path(tempfile.mkdtemp()) / "m"
        model.export(path)
        print(f"seed {seed}: {outcome(lambda p=path: type(Model.load(p)).__name__)}")

    print("== LightGBM alone: SHA-256 of the model text, without its parameters")
    pairs = (7, 2**31 + 7, 123, 2**31 + 123, 2**31 - 1, 2**32 - 1, -1)
    for seed in pairs:
        print(seed, lightgbm_model(seed))


if __name__ == "__main__":
    main()
