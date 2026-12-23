"""Pytest plugin: how often the H-0155 seed check would refuse a call (#464).

Applies the complete condition of H-0155 to every call a test run makes into
the five entry points, and counts the calls it would refuse. ``sys.monitoring``
reads the frames, so no wrapper frame is added and no warning's ``stacklevel``
moves. Needs Python 3.12. ``run_replay.sh`` runs the suite in three shards.

A call is refused at most once. ``unread`` counts the calls whose config could
not be judged; the counts are the complete condition only while it is empty.
"""

from __future__ import annotations

import collections
import json
import os
import sys
import zlib
from pathlib import Path
from typing import Any

MAX_SEED = 2**32 - 1
MAX_TEXT = 640
ENTRY_POINTS = (
    "fit",
    "tune",
    "estimate_memory",
    "estimate_tune_memory",
    "restore_tuning",
)
SHARD, SHARDS = (int(n) for n in os.environ.get("SEED_REPLAY_SHARD", "0/1").split("/"))
calls: collections.Counter[str] = collections.Counter()
judged: collections.Counter[str] = collections.Counter()
skipped: collections.Counter[str] = collections.Counter()
unread: collections.Counter[str] = collections.Counter()
refused: list[str] = []
_targets: dict[Any, str] = {}


def _field_bad(name: str, value: Any) -> bool:
    if value is None:
        return False
    if type(value) is not int:
        skipped[f"{name}: {type(value).__name__}"] += 1
        return False
    judged[name] += 1
    return not 0 <= value <= MAX_SEED


def _calibration_bad(value: Any) -> bool:
    judged["calibration.params.seed"] += 1
    if isinstance(value, str) and len(value) > MAX_TEXT:
        return True
    try:
        return not 0 <= int(value) <= MAX_SEED
    except (TypeError, ValueError, OverflowError):
        return True


def _first_bad(cfg: Any) -> str | None:
    from lizyml.estimators.lgbm.param_names import LGBM_CANONICAL_NAME

    inner = cfg.training.early_stopping.inner_valid
    for name, holder, attr in (
        ("training.seed", cfg.training, "seed"),
        ("split.random_state", cfg.split, "random_state"),
        ("inner_valid.random_state", inner, "random_state"),
    ):
        if hasattr(holder, attr) and _field_bad(name, getattr(holder, attr)):
            return name
    if cfg.calibration is not None and cfg.calibration.method == "isotonic":
        for key, value in (cfg.calibration.params or {}).items():
            if LGBM_CANONICAL_NAME.get(key, key) == "seed" and _calibration_bad(value):
                return "calibration.params.seed"
    return None


def _on_start(code: Any, _offset: int) -> None:
    where = _targets[code]
    calls[where] += 1
    try:
        name = _first_bad(sys._getframe(1).f_locals["self"]._cfg)
    except Exception as exc:  # counted, never raised into a test
        unread[f"{where}: {type(exc).__name__}: {exc}"] += 1
        return
    if name is not None:
        refused.append(f"{where} {name} {os.environ.get('PYTEST_CURRENT_TEST', '?')}")


def pytest_configure(config: Any) -> None:
    from lizyml import Model

    for name in ENTRY_POINTS:
        _targets[getattr(Model, name).__code__] = name
    mon = sys.monitoring
    mon.use_tool_id(mon.PROFILER_ID, "seed-replay")
    mon.register_callback(mon.PROFILER_ID, mon.events.PY_START, _on_start)
    for code in _targets:
        mon.set_local_events(mon.PROFILER_ID, code, mon.events.PY_START)


def pytest_collection_modifyitems(items: list[Any]) -> None:
    """Keep this shard's test files; a file is never split."""
    items[:] = [
        item
        for item in items
        if zlib.crc32(item.nodeid.split("::")[0].encode()) % SHARDS == SHARD
    ]


def pytest_unconfigure(config: Any) -> None:
    result = {
        "calls": dict(calls),
        "entry_calls": sum(calls.values()),
        "refused": refused,
        "seed_values_judged": dict(judged),
        "skipped_types": dict(skipped),
        "unread": dict(unread),
    }
    text = json.dumps(result, indent=2, sort_keys=True)
    out = os.environ.get("SEED_REPLAY_OUT")
    if out:
        Path(out).write_text(text + "\n", encoding="utf-8")
    else:
        print(text)
