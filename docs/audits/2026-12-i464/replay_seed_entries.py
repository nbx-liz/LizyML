"""Pytest plugin: how often the H-0155 seed check would refuse a call (#464).

Applies ``seed_rule.py`` to every call a test run makes into the five entry
points. ``sys.monitoring`` reads the frames, so no wrapper frame is added and no
warning's ``stacklevel`` moves. Needs Python 3.12. ``run_replay.sh`` runs the
suite in three shards.

A call with a seed out of the rule is counted once, by its first such seed: under
``refused``, or under ``overlap_with_h0153`` when it is a tune call that the
shipped check of H-0153, run here on the same config and arguments, refuses
first. A call that only H-0153 refuses is in neither.
"""

from __future__ import annotations

import collections
import json
import os
import sys
import zlib
from pathlib import Path
from typing import Any

from seed_rule import ENTRY_POINTS, TUNE_FAMILY, seeds
from seed_rule import refused as is_refused

SHARD, SHARDS = (int(n) for n in os.environ.get("SEED_REPLAY_SHARD", "0/1").split("/"))
#: What H-0153 leaves out of its roots; ``self`` is not an argument.
EXCLUDED = ("self", "data", "memory_budget_bytes")
calls: collections.Counter[str] = collections.Counter()
judged: collections.Counter[str] = collections.Counter()
no_config: collections.Counter[str] = collections.Counter()
unread: collections.Counter[str] = collections.Counter()
refused: list[str] = []
overlap_with_h0153: list[str] = []
_targets: dict[Any, str] = {}


def _h0153_refuses(where: str, arguments: dict[str, Any]) -> bool:
    """Run the shipped entry check of H-0153 on what the call was given."""
    from lizyml.core._tune_budget import refuse_long_ints
    from lizyml.core.exceptions import LizyMLError

    roots = {name: value for name, value in arguments.items() if name not in EXCLUDED}
    try:
        refuse_long_ints(f"Model.{where}", arguments["self"]._cfg, roots)
    except LizyMLError:
        return True
    return False


def _judge(where: str, arguments: dict[str, Any]) -> None:
    cfg = arguments["self"]._cfg
    found = seeds(cfg)
    if not found:
        no_config[f"{where}: {type(cfg).__name__}"] += 1
    judged.update(name for name, _ in found)
    bad = [name for name, value in found if is_refused(name, value)]
    if not bad:
        return
    line = f"{where} {bad[0]} {os.environ.get('PYTEST_CURRENT_TEST', '?')}"
    earlier = where in TUNE_FAMILY and _h0153_refuses(where, arguments)
    (overlap_with_h0153 if earlier else refused).append(line)


def _on_start(code: Any, _offset: int) -> None:
    where = _targets[code]
    calls[where] += 1
    try:
        _judge(where, dict(sys._getframe(1).f_locals))
    except Exception as exc:  # counted, never raised into a test
        unread[f"{where}: {type(exc).__name__}: {exc}"] += 1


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
        "overlap_with_h0153": overlap_with_h0153,
        "seed_values_judged": dict(judged),
        "calls_without_a_config": dict(no_config),
        "unread": dict(unread),
    }
    text = json.dumps(result, indent=2, sort_keys=True)
    out = os.environ.get("SEED_REPLAY_OUT")
    if out:
        Path(out).write_text(text + "\n", encoding="utf-8")
    else:
        print(text)
