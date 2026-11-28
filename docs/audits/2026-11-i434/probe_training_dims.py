"""Probe (#434): what happens today for training-dimension values at tune.

Usage (repo root, via heavy.sh): python probe_training_dims.py <out.json>
"""

from __future__ import annotations

import json
import logging
import math
import sys
import warnings
from typing import Any

import lightgbm
import optuna

from lizyml import Model
from lizyml.core.exceptions import LizyMLError
from tests._helpers import make_regression_df
from tests.test_tuning._resume_helpers import SPACE, fast_config, frame

optuna.logging.set_verbosity(optuna.logging.CRITICAL)
warnings.filterwarnings("ignore")

N_TRIALS = 4


class _Collect(logging.Handler):
    def __init__(self) -> None:
        super().__init__(logging.WARNING)
        self.records: list[str] = []

    def emit(self, record: logging.LogRecord) -> None:
        msg = record.getMessage()
        if "trial.failed" in msg:
            self.records.append(msg[:220])


def jv(v: Any) -> Any:
    if isinstance(v, float) and (math.isnan(v) or math.isinf(v)):
        return repr(v)
    return v


def short(e: BaseException) -> str:
    return f"{type(e).__name__}: {str(e)[:160]}"


def build(name: str, entry: dict, variant: str) -> tuple[dict, Any]:
    cfg = fast_config("regression", n_trials=N_TRIALS)
    df = frame("regression")
    if variant == "group":
        cfg["split"] = {"method": "group_kfold", "n_splits": 2}
        cfg["data"]["group_col"] = "g"
        df = make_regression_df(n=80)
        df["g"] = [i // 8 for i in range(80)]
    elif variant == "time":
        cfg["split"] = {"method": "time_series", "n_splits": 2}
        cfg["data"]["time_col"] = "t"
        df = make_regression_df(n=80)
        df["t"] = list(range(80))
    cfg["tuning"]["optuna"]["space"] = {**SPACE, name: entry}
    return cfg, df


def run(entry: dict, name: str, variant: str = "default") -> dict:
    cfg, df = build(name, entry, variant)
    out: dict[str, Any] = {}
    try:
        model = Model(cfg)
    except Exception as e:  # noqa: BLE001 - recorded
        return {"classification": "config_refused", "error": short(e)}
    if variant != "default" and name == "validation_ratio":
        try:
            from lizyml.core._model_factories import make_inner_valid_factory

            r = entry["choices"][0]
            out["inner_valid_class"] = type(
                make_inner_valid_factory(model._cfg)(r)
            ).__name__
        except Exception as e:  # noqa: BLE001
            out["inner_valid_class"] = "unavailable: " + short(e)
    handler = _Collect()
    root = logging.getLogger()
    root.addHandler(handler)
    try:
        model.tune(df)
        out["tune_raised"] = None
        out["classification"] = "trains"  # refined below
    except LizyMLError as e:
        out["tune_raised"] = {
            "type": type(e).__name__,
            "code": str(getattr(e, "code", "")),
            "message": str(e)[:200],
            "first_error": str((getattr(e, "context", {}) or {}).get("first_error"))[:200],
        }
        out["classification"] = "aborts"
    except Exception as e:  # noqa: BLE001
        out["tune_raised"] = {"type": type(e).__name__, "message": str(e)[:200]}
        out["classification"] = "aborts"
    finally:
        root.removeHandler(handler)
    study = getattr(model, "_study", None)
    if study is None:
        # A raised tune does not leave model._study set; classify by message.
        raised = out.get("tune_raised") or {}
        msg = raised.get("message", "")
        if "CONFIG_INVALID" in msg or "CONFIG_INVALID" in raised.get("code", ""):
            out["classification"] = "admission_refused"
            out["admitted"] = False
        elif "no completed trial" in msg:
            out["classification"] = "round_failed"
            out["admitted"] = True
        elif raised:
            out["admitted"] = True  # failed during trials, not at admission
        return out
    out["admitted"] = True
    states: dict[str, int] = {}
    for t in study.trials:
        states[t.state.name] = states.get(t.state.name, 0) + 1
    out["states"] = states
    out["drawn"] = sorted({repr(jv(t.params.get(name))) for t in study.trials})
    if handler.records:
        out["first_fail"] = handler.records[0]
    if out["classification"] == "aborts":
        msg = out["tune_raised"].get("message", "")
        if states.get("COMPLETE", 0) == 0 and "no completed" in msg:
            out["classification"] = "round_failed"
    elif states.get("FAIL", 0):
        out["classification"] = "trial_fail"
    return out


ES_CHOICES = [None, True, False, 0, -1, 1, 5, 5.0, 5.5, 0.5, "5", float("nan"), float("inf")]
VR_CHOICES = [None, True, 0, 0.0, 1, 1.0, 1e-9, 0.05, 0.5, 0.6, 0.99, -0.1, "0.2", float("nan"), float("inf")]

ES_RANGES = {
    "int 0..5": {"type": "int", "low": 0, "high": 5},
    "int -3..5": {"type": "int", "low": -3, "high": 5},
    "int 1..5": {"type": "int", "low": 1, "high": 5},
    "float 0.5..5.0": {"type": "float", "low": 0.5, "high": 5.0},
    "float 1.0..5.0": {"type": "float", "low": 1.0, "high": 5.0},
    "int log 1..100": {"type": "int", "low": 1, "high": 100, "log": True},
}
VR_RANGES = {
    "float 0.0..0.3": {"type": "float", "low": 0.0, "high": 0.3},
    "float 0.1..1.0": {"type": "float", "low": 0.1, "high": 1.0},
    "float 0.1..0.3": {"type": "float", "low": 0.1, "high": 0.3},
    "float log 0.01..0.5": {"type": "float", "low": 0.01, "high": 0.5, "log": True},
    "float 0.0..0.3 step 0.1": {"type": "float", "low": 0.0, "high": 0.3, "step": 0.1},
}


def main(path: str) -> None:
    result: dict[str, Any] = {
        "versions": {
            "lightgbm": lightgbm.__version__,
            "optuna": optuna.__version__,
            "python": sys.version.split()[0],
        },
        "n_trials": N_TRIALS,
        "choices": {},
        "ranges": {},
        "inner_valid": {},
    }
    for name, vals in (("early_stopping_rounds", ES_CHOICES), ("validation_ratio", VR_CHOICES)):
        for v in vals:
            key = f"{name}={v!r}"
            entry = {"type": "categorical", "choices": [v], "category": "training"}
            result["choices"][key] = run(entry, name)
            print(key, result["choices"][key]["classification"], flush=True)
    for name, rs in (("early_stopping_rounds", ES_RANGES), ("validation_ratio", VR_RANGES)):
        for label, spec in rs.items():
            key = f"{name} {label}"
            result["ranges"][key] = run({**spec, "category": "training"}, name)
            print(key, result["ranges"][key]["classification"], flush=True)
    for variant in ("default", "group", "time"):
        for v in (0.0, 1.0, 0.6, 0.99, 0.05):
            key = f"{variant}:validation_ratio={v!r}"
            entry = {"type": "categorical", "choices": [v], "category": "training"}
            result["inner_valid"][key] = run(entry, "validation_ratio", variant)
            print(key, result["inner_valid"][key]["classification"], flush=True)
    with open(path, "w") as f:
        json.dump(result, f, indent=1, default=repr)


if __name__ == "__main__":
    main(sys.argv[1])
