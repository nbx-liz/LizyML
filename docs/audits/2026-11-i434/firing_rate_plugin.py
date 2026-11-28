"""Replay plugin: record training dims seen by check_round_space and the H-0151 verdict.

Predicate v3 (H-0151 after review round 1): only ``category: training``
dimensions named ``early_stopping_rounds`` or ``validation_ratio``, only
categorical choices, and only when the round runs trials. Numeric ranges are
never refused. Each refusal records its branch:

- ``none``: the choice is ``None``;
- ``str``: an ``early_stopping_rounds`` choice that is a ``str`` (refused by
  type, because ``int(str)`` depends on Python's integer-string limit);
- ``nonfinite``: an ``early_stopping_rounds`` float choice that is NaN or inf;
- ``overflow``: a ``validation_ratio`` choice whose ``float()`` overflows;
- ``not_a_number``: a ``validation_ratio`` choice whose ``float()`` raises
  ``ValueError`` (a non-numeric ``str``);
- ``out_of_interval``: a ``validation_ratio`` choice outside (0, 1).

Earlier predicates' results are kept: v1 (choices and ranges, ``str``
converted) in ``firing_rate.v1.json``, v2 (every ``str`` refused) in
``firing_rate.v2.json``.

Run (from the repository root):
    env PYTHONPATH=docs/audits/2026-11-i434 .venv/bin/python -m pytest -q -m "" \
        -p firing_rate_plugin tests/...
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import lizyml.core._tune_planning as _tp

_ORIG = _tp.check_round_space
_CALLS = 0
_RECORDS: list[dict[str, Any]] = []
_CURRENT: list[str] = [""]
OUT = Path(__file__).resolve().parent / "firing_rate.json"
NAMES = ("early_stopping_rounds", "validation_ratio")


def branch(name: str, v: Any) -> str | None:
    """The refusal branch for one categorical choice, or None when accepted."""
    if v is None:
        return "none"
    if name == "early_stopping_rounds":
        if type(v) is str:
            return "str"
        if type(v) is float and not math.isfinite(v):
            return "nonfinite"
        return None
    try:
        f = float(v)
    except OverflowError:
        return "overflow"
    except ValueError:
        return "not_a_number"
    if not (0.0 < f < 1.0):  # NaN fails this too
        return "out_of_interval"
    return None


def _wrapped(cfg, plan, provider, base_model_params, base_smart_params):
    global _CALLS
    _CALLS += 1
    runs = bool(plan.runs_optimize)
    for dim in plan.effective:
        if getattr(dim, "category", "model") != "training" or dim.name not in NAMES:
            continue
        kind = type(dim).__name__.replace("Dim", "").lower()
        rec: dict[str, Any] = {
            "test": _CURRENT[0],
            "name": dim.name,
            "kind": kind,
            "runs_optimize": runs,
        }
        branches: list[str] = []
        if kind == "categorical":
            rec["values"] = [repr(v) for v in dim.choices]
            branches = [b for v in dim.choices if (b := branch(dim.name, v))]
        else:
            rec["values"] = [dim.low, dim.high]
        rec["branches"] = sorted(set(branches))
        rec["refused"] = bool(branches) and runs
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
    refused_distinct = [r for r in distinct.values() if r["refused"]]
    by_branch: dict[str, int] = {}
    for r in refused_distinct:
        for b in r["branches"]:
            by_branch[b] = by_branch.get(b, 0) + 1
    data = {
        "predicate": "v3",
        "total_calls": _CALLS,
        "training_dims_raw": len(_RECORDS),
        "training_dims_distinct": len(distinct),
        "categorical_distinct": sum(
            1 for r in distinct.values() if r["kind"] == "categorical"
        ),
        "not_running_distinct": sum(
            1 for r in distinct.values() if not r["runs_optimize"]
        ),
        "refused_raw": sum(1 for r in _RECORDS if r["refused"]),
        "refused_distinct": len(refused_distinct),
        "refused_distinct_by_branch": by_branch,
        "refused_records": refused_distinct,
    }
    OUT.write_text(json.dumps(data, indent=1, default=str))
