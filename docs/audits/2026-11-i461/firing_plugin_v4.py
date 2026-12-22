"""Replay plugin v4 (#461): exact built-in types only.

Guard sites: entry of ``Model.tune``, ``Model.estimate_tune_memory`` and
``Model.restore_tuning``. Roots per call: every bound argument except ``self``,
``data`` and ``memory_budget_bytes`` (walked as passed), plus
``self._cfg.model_dump()`` as root ``config`` only when
``type(self._cfg) is LizyMLConfig`` (otherwise ``config_not_exact`` is
recorded and nothing is walked).

The walk dispatches on ``type(x) is ...`` only: ``bool`` is never a hit;
``int`` is a hit iff ``abs >= 10**640``; ``dict`` (items, key then value),
``list``, ``tuple``, ``set`` and ``frozenset`` are entered through their own
``__iter__``; everything else, every subclass included, is not entered. Met
objects whose type is not in the scalar-or-container set are counted by type
name as ``opaque`` (not a hit). A walk that raises is a ``walk_error``. The
original is always called unchanged.

Run (from the repository root):
    env PYTHONPATH=docs/audits/2026-11-i461 .venv/bin/python -m pytest -q -m "" \
        -p firing_plugin_v4 tests/
"""

from __future__ import annotations

import functools
import inspect
import json
import os
from pathlib import Path
from typing import Any

from lizyml.config.schema import LizyMLConfig
from lizyml.core.model import Model

BOUND = 10**640
SKIP = frozenset({"self", "data", "memory_budget_bytes"})
KNOWN = frozenset(
    {int, bool, str, float, type(None), dict, list, tuple, set, frozenset}
)
OUT = Path(
    os.environ.get("FIRING_OUT", Path(__file__).resolve().parent / "firing_v4.json")
)
_CURRENT = [""]
# (nodeid, method, root, outcome, opaque type names)
_RECORDS: list[tuple[str, str, str, str, tuple[str, ...]]] = []
_ARG_NAMES: dict[str, set[str]] = {}


def walk(root: Any) -> tuple[bool, list[str]]:
    """(hit, opaque type names met) under the exact-type rule."""
    opaque: list[str] = []
    stack = [root]
    seen: set[int] = set()
    while stack:
        x = stack.pop()
        t = type(x)
        if t is bool:
            continue
        if t is int:
            if int.__ge__(int.__abs__(x), BOUND):
                return True, opaque
        elif t is dict:
            if id(x) in seen:
                continue
            seen.add(id(x))
            for k, v in dict.items(x):
                stack.append(v)
                stack.append(k)
        elif t is list:
            if id(x) in seen:
                continue
            seen.add(id(x))
            stack.extend(list.__iter__(x))
        elif t is tuple:
            if id(x) in seen:
                continue
            seen.add(id(x))
            stack.extend(tuple.__iter__(x))
        elif t is frozenset:
            if id(x) in seen:
                continue
            seen.add(id(x))
            stack.extend(frozenset.__iter__(x))
        elif t is set:
            if id(x) in seen:
                continue
            seen.add(id(x))
            stack.extend(set.__iter__(x))
        elif t not in KNOWN:
            opaque.append(t.__name__)
    return False, opaque


def _check(method: str, root: str, value: Any) -> None:
    try:
        hit, opaque = walk(value)
        outcome = "hit" if hit else "miss"
    except Exception as e:  # noqa: BLE001 - recorded, never swallowed silently
        outcome, opaque = f"walk_error:{type(e).__name__}", []
    _RECORDS.append((_CURRENT[0], method, root, outcome, tuple(opaque)))


def _wrap(method: str, fn: Any) -> Any:
    sig = inspect.signature(fn)

    @functools.wraps(fn)
    def inner(*args: Any, **kwargs: Any) -> Any:
        try:
            bound = sig.bind(*args, **kwargs)
        except TypeError:
            return fn(*args, **kwargs)  # the original raises its own TypeError
        _RECORDS.append((_CURRENT[0], method, "<call>", "call", ()))
        for name, value in bound.arguments.items():
            if name in SKIP:
                continue
            _ARG_NAMES.setdefault(method, set()).add(name)
            _check(method, name, value)
        try:
            cfg = bound.arguments["self"]._cfg
            if type(cfg) is not LizyMLConfig:
                _RECORDS.append(
                    (_CURRENT[0], method, "config", "config_not_exact", (type(cfg).__name__,))
                )
            else:
                _check(method, "config", cfg.model_dump())
        except Exception as e:  # noqa: BLE001
            _RECORDS.append(
                (_CURRENT[0], method, "config", f"walk_error:{type(e).__name__}", ())
            )
        return fn(*args, **kwargs)

    return inner


def pytest_configure(config: Any) -> None:
    Model.tune = _wrap("Model.tune", Model.tune)
    Model.estimate_tune_memory = _wrap(
        "Model.estimate_tune_memory", Model.estimate_tune_memory
    )
    Model.restore_tuning = _wrap("Model.restore_tuning", Model.restore_tuning)


def pytest_runtest_setup(item: Any) -> None:
    _CURRENT[0] = item.nodeid


def pytest_sessionfinish(session: Any, exitstatus: Any) -> None:
    methods: dict[str, dict[str, Any]] = {}
    for test, method, root, outcome, opaque in _RECORDS:
        m = methods.setdefault(
            method,
            {
                "calls": 0,
                "tests": set(),
                "roots": {},
                "walk_errors": {},
                "hit_tests": set(),
                "opaque": {},
                "config_not_exact": {},
            },
        )
        if outcome == "call":
            m["calls"] += 1
            m["tests"].add(test)
            continue
        if outcome == "config_not_exact":
            n = opaque[0]
            m["config_not_exact"][n] = m["config_not_exact"].get(n, 0) + 1
            continue
        r = m["roots"].setdefault(root, {"checked": 0, "hits": 0})
        for name in opaque:
            key = f"{root}:{name}"
            m["opaque"][key] = m["opaque"].get(key, 0) + 1
        if outcome.startswith("walk_error:"):
            key = f"{root}:{outcome.split(':', 1)[1]}"
            m["walk_errors"][key] = m["walk_errors"].get(key, 0) + 1
            continue
        r["checked"] += 1
        if outcome == "hit":
            r["hits"] += 1
            m["hit_tests"].add(test)
    out_methods = {
        name: {
            "calls": m["calls"],
            "distinct_tests": len(m["tests"]),
            "roots": dict(sorted(m["roots"].items())),
            "opaque_by_root_and_type": dict(sorted(m["opaque"].items())),
            "config_not_exact_by_type": m["config_not_exact"],
            "walk_errors": m["walk_errors"],
            "distinct_hit_tests": len(m["hit_tests"]),
            "hit_tests": sorted(m["hit_tests"]),
        }
        for name, m in sorted(methods.items())
    }
    data = {
        "rule": "exact types only",
        "bound": "10**640",
        "argument_names_seen": {k: sorted(v) for k, v in sorted(_ARG_NAMES.items())},
        "methods": out_methods,
        "all_hit_tests": sorted({t for m in out_methods.values() for t in m["hit_tests"]}),
    }
    OUT.write_text(json.dumps(data, indent=1))
