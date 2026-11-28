"""Replay plugin for the #432 Proposal: WAITING rows at the start of a new round.

Wraps ``lizyml.core._tuning_plan._plan_after_closed`` (the closed-round and
H-0128 replacement path), calls it through unchanged, and records for each
call how many WAITING rows the study holds and whether the proposed pre-write
refusal would fire. The refusal predicate: a WAITING row's
``system_attrs["fixed_params"]`` has a name that is not in the planned round's
effective space, or a value outside that dimension (numeric: a non-bool int
or float inside [low, high]; categorical: one of the choices by type identity
and equality).

Run from the repository root:
    env PYTHONPATH=<this dir> .venv/bin/python -m pytest -q -m "" -p firing_plugin ...
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import lizyml.core._tuning_plan as _plan

_ORIG = _plan._plan_after_closed
_CALLS: list[dict[str, Any]] = []
_CURRENT: list[str] = [""]
OUT = Path(__file__).resolve().parent / "firing_rate.json"


def _outside(dim: Any, value: Any) -> bool:
    kind = type(dim).__name__
    if kind == "CategoricalDim":
        return not any(type(c) is type(value) and c == value for c in dim.choices)
    if type(value) is bool or type(value) not in (int, float):
        return True
    if type(value) is float and not math.isfinite(value):
        return True
    return not (dim.low <= value <= dim.high)


def _wrapped(*args: Any, **kwargs: Any) -> Any:
    plan = _ORIG(*args, **kwargs)
    trials = kwargs["trials"]
    waiting = [t for t in trials if t.state.name == "WAITING"]
    dims = {d.name: d for d in plan.effective}
    refused = []
    for t in waiting:
        fixed = dict(t.system_attrs.get("fixed_params", {}) or {})
        bad = sorted(
            n for n, v in fixed.items() if n not in dims or _outside(dims[n], v)
        )
        if bad:
            refused.append({"number": t.number, "names": bad})
    _CALLS.append(
        {
            "test": _CURRENT[0],
            "n_trials": len(trials),
            "waiting": [t.number for t in waiting],
            "start_trial": plan.start_trial,
            "refused": refused,
        }
    )
    return plan


def pytest_configure(config):
    _plan._plan_after_closed = _wrapped


def pytest_runtest_setup(item):
    _CURRENT[0] = item.nodeid


def pytest_sessionfinish(session, exitstatus):
    with_waiting = [c for c in _CALLS if c["waiting"]]
    data = {
        "calls": len(_CALLS),
        "calls_with_waiting": len(with_waiting),
        "calls_refused": sum(1 for c in _CALLS if c["refused"]),
        "records_with_waiting": with_waiting,
    }
    OUT.write_text(json.dumps(data, indent=1, default=str))
