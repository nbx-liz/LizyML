"""Replay plugin v2 for the #432 Proposal: the admission population.

v1 (``firing_rate.v1.json``) measured planner calls: it wrapped
``_plan_after_closed``, which both ``Model.tune`` and ``estimate_tune_memory``
reach. v2 measures the population the revised predicate applies to: calls of
``Model.tune`` that reach ``_plan_tune``'s result (``estimate_tune_memory``
excluded by a flag set around ``tune``). A planning exception is counted as
"planning raised", not dropped. The predicate is ``predicate.py``.

Run from the repository root:
    env PYTHONPATH=docs/audits/2026-11-i432 .venv/bin/python -m pytest -q -m "" -p firing_plugin ...
"""

from __future__ import annotations

import collections
import json
from pathlib import Path
from typing import Any

import predicate
from lizyml.core._model_tuning import ModelTuningMixin
from lizyml.core._tune_planning import TunePlanningMixin

OUT = Path(__file__).resolve().parent / "firing_rate.json"
_CALLS: list[dict[str, Any]] = []
_CURRENT = [""]
_IN_TUNE = [0]
_ORIG_TUNE = ModelTuningMixin.tune
_ORIG_PLAN = TunePlanningMixin._plan_tune


def _tune(self: Any, *a: Any, **k: Any) -> Any:
    _IN_TUNE[0] += 1
    try:
        return _ORIG_TUNE(self, *a, **k)
    finally:
        _IN_TUNE[0] -= 1


def _plan(self: Any, *a: Any, **k: Any) -> Any:
    if not _IN_TUNE[0]:
        return _ORIG_PLAN(self, *a, **k)
    try:
        ctx = _ORIG_PLAN(self, *a, **k)
    except BaseException as e:  # noqa: BLE001 -- counted, then re-raised
        _CALLS.append({"test": _CURRENT[0], "planning_raised": type(e).__name__})
        raise
    try:
        trials = list(ctx.target.study.trials) if ctx.target.study is not None else []
        rec = predicate.evaluate(ctx.plan, ctx.lineage, trials)
    except Exception as e:  # noqa: BLE001 -- measurement fault is recorded
        rec = {"measure_error": f"{type(e).__name__}: {e}"}
    rec["test"] = _CURRENT[0]
    _CALLS.append(rec)
    return ctx


def pytest_configure(config: Any) -> None:
    ModelTuningMixin.tune = _tune  # type: ignore[method-assign]
    TunePlanningMixin._plan_tune = _plan  # type: ignore[method-assign]


def pytest_runtest_setup(item: Any) -> None:
    _CURRENT[0] = item.nodeid


def pytest_sessionfinish(session: Any, exitstatus: Any) -> None:
    raised = [c for c in _CALLS if "planning_raised" in c]
    errs = [c for c in _CALLS if "measure_error" in c]
    reached = [c for c in _CALLS if "kind" in c]
    data = {
        "plan_tune_entries_in_model_tune": len(_CALLS),
        "planning_raised": len(raised),
        "measure_errors": errs,
        "reached_predicate": len(reached),
        "by_kind": dict(collections.Counter(c["kind"] for c in reached)),
        "by_kind_runs_optimize": dict(
            collections.Counter(
                f"{c['kind']}/runs_optimize={c['runs_optimize']}" for c in reached
            )
        ),
        "calls_with_waiting": sum(1 for c in reached if c["waiting"]),
        "refusals_by_reason": dict(
            collections.Counter(c["refusal"] for c in reached if c["refusal"])
        ),
        "records_with_waiting": [c for c in reached if c["waiting"]],
    }
    OUT.write_text(json.dumps(data, indent=1, default=str))
