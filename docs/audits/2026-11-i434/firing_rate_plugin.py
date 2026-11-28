"""Replay plugin: record training dims seen by check_round_space and the H-0151 verdict."""
from __future__ import annotations

import json
import math
import os
from pathlib import Path
from typing import Any

import lizyml.core._tune_planning as _tp

_ORIG = _tp.check_round_space
_CALLS = 0
_RECORDS: list[dict[str, Any]] = []
_CURRENT: list[str] = [""]
OUT = Path(__file__).resolve().parent / "firing_rate.json"


def verdict(name: str, kind: str, dim: Any) -> tuple[bool, str]:
    if name == "early_stopping_rounds":
        if kind == "categorical":
            for v in dim.choices:
                try:
                    int(v)
                except Exception as e:  # noqa: BLE001
                    return True, f"int({v!r}) raises {type(e).__name__}"
        return False, ""
    if name == "validation_ratio":
        if kind == "categorical":
            for v in dim.choices:
                try:
                    f = float(v)
                except Exception as e:  # noqa: BLE001
                    return True, f"float({v!r}) raises {type(e).__name__}"
                if not (0 < f < 1):  # nan fails this too
                    return True, f"{v!r} not in (0,1)"
            return False, ""
        if not (0 < dim.low and dim.high < 1):
            return True, f"range [{dim.low}, {dim.high}] not inside (0,1)"
    return False, ""


def _wrapped(cfg, plan, provider, base_model_params, base_smart_params):
    global _CALLS
    _CALLS += 1
    for dim in plan.effective:
        if getattr(dim, "category", "model") != "training":
            continue
        kind = type(dim).__name__.replace("Dim", "").lower()
        rec = {"test": _CURRENT[0], "name": dim.name, "kind": kind}
        if kind == "categorical":
            rec["values"] = [repr(v) for v in dim.choices]
        else:
            rec["values"] = [dim.low, dim.high]
        try:
            refused, why = verdict(dim.name, kind, dim)
        except Exception as e:  # noqa: BLE001
            refused, why = True, f"predicate error {e!r}"
        rec["refused"] = refused
        rec["reason"] = why
        _RECORDS.append(rec)
    return _ORIG(cfg, plan, provider, base_model_params, base_smart_params)


def pytest_configure(config):
    _tp.check_round_space = _wrapped


def pytest_runtest_setup(item):
    _CURRENT[0] = item.nodeid


def pytest_sessionfinish(session, exitstatus):
    def key(r):
        return (r["test"], r["name"], r["kind"], json.dumps(r["values"]))

    distinct = {key(r): r for r in _RECORDS}
    refused_raw = [r for r in _RECORDS if r["refused"]]
    refused_distinct = [r for k, r in distinct.items() if r["refused"]]
    by_file: dict[str, int] = {}
    for r in refused_distinct:
        f = r["test"].split("::")[0]
        by_file[f] = by_file.get(f, 0) + 1
    data = {
        "total_calls": _CALLS,
        "training_dims_raw": len(_RECORDS),
        "training_dims_distinct": len(distinct),
        "refused_raw": len(refused_raw),
        "refused_distinct": len(refused_distinct),
        "refused_distinct_by_file": by_file,
        "refused_records": refused_distinct,
    }
    OUT.write_text(json.dumps(data, indent=1, default=str))
