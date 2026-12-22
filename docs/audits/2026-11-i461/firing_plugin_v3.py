"""Replay plugin v3 (#461): the proposed predicate at the proposed guard sites.

Guard sites: entry of ``Model.tune``, ``Model.estimate_tune_memory`` and
``Model.restore_tuning``. Roots per call: every bound argument except ``self``,
``data`` and ``memory_budget_bytes``, plus ``self._cfg.model_dump()`` as root
``config``. The walk is exactly the one proposed: type-exact dispatch through
``issubclass`` and the base-class slots, an iterative stack, a visited set by
id for containers, no ``isinstance`` and no ``model_dump`` inside it. A walk
that raises is recorded as ``walk_error`` (never as a miss). The original is
always called unchanged.

Also wraps ``lizyml.config.loader._read_raw`` to count path-source
``load_config`` calls and how many of them raise ``ValueError``.

Run (from the repository root):
    env PYTHONPATH=docs/audits/2026-11-i461 .venv/bin/python -m pytest -q -m "" \
        -p firing_plugin_v3 tests/
"""

from __future__ import annotations

import functools
import inspect
import json
import os
from pathlib import Path
from typing import Any

import lizyml.config.loader as _loader
from lizyml.core.model import Model

BOUND = 10**640
SKIP = frozenset({"self", "data", "memory_budget_bytes"})
OUT = Path(
    os.environ.get("FIRING_OUT", Path(__file__).resolve().parent / "firing_v3.json")
)
_CURRENT = [""]
# (nodeid, method, root, outcome) with outcome in hit / miss / walk_error:<Type>
_RECORDS: list[tuple[str, str, str, str]] = []
_PATH_CALLS: list[tuple[str, bool]] = []  # (nodeid, raised ValueError)
_ARG_NAMES: dict[str, set[str]] = {}


def walk(root: Any) -> bool:
    """True iff an int with abs >= BOUND is reachable; the proposed walk."""
    stack = [root]
    seen: set[int] = set()
    while stack:
        x = stack.pop()
        t = type(x)
        if issubclass(t, int):
            if int.__ge__(int.__abs__(x), BOUND):
                return True
        elif issubclass(t, dict):
            if id(x) in seen:
                continue
            seen.add(id(x))
            for k, v in dict.items(x):
                stack.append(v)
                stack.append(k)
        elif issubclass(t, list):
            if id(x) in seen:
                continue
            seen.add(id(x))
            stack.extend(list.__iter__(x))
        elif issubclass(t, tuple):
            if id(x) in seen:
                continue
            seen.add(id(x))
            stack.extend(tuple.__iter__(x))
        elif issubclass(t, frozenset):
            if id(x) in seen:
                continue
            seen.add(id(x))
            stack.extend(frozenset.__iter__(x))
        elif issubclass(t, set):
            if id(x) in seen:
                continue
            seen.add(id(x))
            stack.extend(set.__iter__(x))
    return False


def _check(method: str, root: str, value: Any) -> None:
    try:
        outcome = "hit" if walk(value) else "miss"
    except Exception as e:  # noqa: BLE001 - recorded, never swallowed silently
        outcome = f"walk_error:{type(e).__name__}"
    _RECORDS.append((_CURRENT[0], method, root, outcome))


def _wrap(method: str, fn: Any) -> Any:
    sig = inspect.signature(fn)

    @functools.wraps(fn)
    def inner(*args: Any, **kwargs: Any) -> Any:
        try:
            bound = sig.bind(*args, **kwargs)
        except TypeError:
            return fn(*args, **kwargs)  # the original raises its own TypeError
        _RECORDS.append((_CURRENT[0], method, "<call>", "call"))
        for name, value in bound.arguments.items():
            if name in SKIP:
                continue
            _ARG_NAMES.setdefault(method, set()).add(name)
            _check(method, name, value)
        try:
            cfg_dump = bound.arguments["self"]._cfg.model_dump()
        except Exception as e:  # noqa: BLE001
            _RECORDS.append((_CURRENT[0], method, "config", f"walk_error:{type(e).__name__}"))
        else:
            _check(method, "config", cfg_dump)
        return fn(*args, **kwargs)

    return inner


def _wrap_read_raw(fn: Any) -> Any:
    @functools.wraps(fn)
    def outer(source: Any) -> Any:
        if issubclass(type(source), dict):
            return fn(source)
        try:
            result = fn(source)
        except ValueError:
            _PATH_CALLS.append((_CURRENT[0], True))
            raise
        _PATH_CALLS.append((_CURRENT[0], False))
        return result

    return outer


def pytest_configure(config: Any) -> None:
    _loader._read_raw = _wrap_read_raw(_loader._read_raw)
    Model.tune = _wrap("Model.tune", Model.tune)
    Model.estimate_tune_memory = _wrap(
        "Model.estimate_tune_memory", Model.estimate_tune_memory
    )
    Model.restore_tuning = _wrap("Model.restore_tuning", Model.restore_tuning)


def pytest_runtest_setup(item: Any) -> None:
    _CURRENT[0] = item.nodeid


def pytest_sessionfinish(session: Any, exitstatus: Any) -> None:
    methods: dict[str, dict[str, Any]] = {}
    for test, method, root, outcome in _RECORDS:
        m = methods.setdefault(
            method,
            {"calls": 0, "tests": set(), "roots": {}, "walk_errors": {}, "hit_tests": set()},
        )
        if outcome == "call":
            m["calls"] += 1
            m["tests"].add(test)
            continue
        r = m["roots"].setdefault(root, {"checked": 0, "hits": 0})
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
            "walk_errors": m["walk_errors"],
            "distinct_hit_tests": len(m["hit_tests"]),
            "hit_tests": sorted(m["hit_tests"]),
        }
        for name, m in sorted(methods.items())
    }
    path_tests = {t for t, _ in _PATH_CALLS}
    data = {
        "bound": "10**640",
        "argument_names_seen": {k: sorted(v) for k, v in sorted(_ARG_NAMES.items())},
        "methods": out_methods,
        "all_hit_tests": sorted({t for m in out_methods.values() for t in m["hit_tests"]}),
        "load_config_path_source": {
            "calls": len(_PATH_CALLS),
            "distinct_tests": len(path_tests),
            "value_error_calls": sum(1 for _, raised in _PATH_CALLS if raised),
            "value_error_tests": sorted({t for t, raised in _PATH_CALLS if raised}),
        },
    }
    OUT.write_text(json.dumps(data, indent=1))
