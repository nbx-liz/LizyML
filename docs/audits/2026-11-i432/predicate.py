"""The revised #432 admission predicate as a pure function (measurement only)."""

from __future__ import annotations

import math
from typing import Any


def _same(c: Any, v: Any) -> bool:
    if type(c) is not type(v):
        return False
    if isinstance(v, float) and math.isnan(v) and math.isnan(c):
        return True
    return bool(c == v)


def outside_dim(dim: Any, value: Any) -> bool:
    name = type(dim).__name__
    if name == "CategoricalDim":
        return not any(_same(c, value) for c in dim.choices)
    if name == "IntDim":
        return type(value) is not int or not (dim.low <= value <= dim.high)
    if type(value) is int:
        # compared as an int, never converted: 10**400 is out of range, not an error
        return not (dim.low <= value <= dim.high)
    if type(value) is not float or not math.isfinite(value):
        return True
    return not (dim.low <= value <= dim.high)


def evaluate(plan: Any, lineage: Any, trials: list[Any]) -> dict[str, Any]:
    """kind, L, S, WAITING numbers and the refusal that would fire."""
    ordered = sorted(trials, key=lambda t: t.number)
    waiting = [t.number for t in ordered if t.state.name == "WAITING"]
    last = lineage.rounds[-1] if lineage is not None and lineage.rounds else None
    L = last.start_trial if last is not None else 0
    claimed: list[Any] = []
    if plan.kind == "open":
        kind = "open"
        S = plan.start_trial
    else:
        kind = "new" if plan.kind == "next" else "first"
        block: list[Any] = []
        for t in reversed(ordered):
            if t.state.name != "WAITING":
                break
            block.append(t)
        block.reverse()
        # a round that runs no trial claims nothing (H-0152 round 2 ruling)
        claimed = [t for t in block if t.number >= L] if plan.runs_optimize else []
        S = min(t.number for t in claimed) if claimed else len(ordered)
    rec: dict[str, Any] = {
        "kind": kind,
        "plan_kind": plan.kind,
        "replaces_round": plan.replaces_round,
        "runs_optimize": plan.runs_optimize,
        "n_trials": len(ordered),
        "waiting": waiting,
        "L": L,
        "S": S,
        "today_start_trial": plan.start_trial,
        "claimed": [t.number for t in claimed],
        "refusal": None,
    }
    if not plan.runs_optimize:
        return rec
    if any(n < S for n in waiting):
        rec["refusal"] = "b_unattributable"
        return rec
    if kind != "open":
        dims = {d.name: d for d in plan.effective}
        for t in claimed:
            if t.params or t.distributions:
                rec["refusal"] = "a_outside"
                rec["why"] = f"#{t.number} has params/distributions"
                return rec
            if "fixed_params" not in t.system_attrs:
                continue
            fixed = t.system_attrs["fixed_params"]
            if not isinstance(fixed, dict) or not all(
                isinstance(k, str) for k in fixed
            ):
                rec["refusal"] = "a_outside"
                rec["why"] = f"#{t.number} malformed fixed_params"
                return rec
            for n, v in fixed.items():
                if n not in dims or outside_dim(dims[n], v):
                    rec["refusal"] = "a_outside"
                    rec["why"] = f"#{t.number} {n} ({type(v).__name__})"  # never render the value
                    return rec
    return rec
