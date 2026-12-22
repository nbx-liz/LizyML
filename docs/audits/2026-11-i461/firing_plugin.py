"""Replay plugin (#461), v2: per-argument hits.

Predicate: ``isinstance(x, int) and abs(x) >= 10**640`` anywhere in a walked
value (dict keys and values, list, tuple, set, frozenset, LizyMLConfig via
``model_dump``; cycles guarded by id). Wrapped entry points record, per bound
argument name, whether the predicate fired; the original is always called
unchanged. ``self._cfg`` is recorded as its own argument name for Model.tune,
estimate_tune_memory and restore_tuning. Output: ``firing_v2.json`` (the v1
result stays in ``firing.json``).

Run (from the repository root):
    env PYTHONPATH=docs/audits/2026-11-i461 .venv/bin/python -m pytest -q -m "" \
        -p firing_plugin tests/
"""

from __future__ import annotations

import functools
import inspect
import json
import os
import sys
from pathlib import Path
from typing import Any

import lizyml.config.loader as _loader
import lizyml.core.model as _model
import lizyml.tuning.search_space as _ss
from lizyml.config.schema import LizyMLConfig
from lizyml.core.model import Model
from lizyml.tuning.tuner import Tuner

LIMIT = 10**640
OUT = Path(
    os.environ.get("FIRING_OUT", Path(__file__).resolve().parent / "firing_v2.json")
)
_CURRENT = [""]
# (nodeid, entry point, argument name, hit)
_RECORDS: list[tuple[str, str, str, bool]] = []
_ORIG_PARSE = _ss.parse_space
_PATCHED_MODULES: set[str] = set()


def _is_hit(x: Any) -> bool:
    return isinstance(x, int) and int.__ge__(int.__abs__(x), LIMIT)


def walk(x: Any, seen: set[int] | None = None) -> bool:
    seen = set() if seen is None else seen
    if _is_hit(x):
        return True
    if isinstance(x, LizyMLConfig):
        try:
            x = x.model_dump()
        except Exception:  # noqa: BLE001 - instrument must not change behavior
            return False
    if isinstance(x, (dict, list, tuple, set, frozenset)):
        if id(x) in seen:
            return False
        seen.add(id(x))
        if isinstance(x, dict):
            return any(walk(k, seen) or walk(v, seen) for k, v in x.items())
        return any(walk(e, seen) for e in x)
    return False


def _record(entry: str, name: str, value: Any) -> None:
    try:
        hit = walk(value)
    except Exception:  # noqa: BLE001
        hit = False
    _RECORDS.append((_CURRENT[0], entry, name, hit))


def _wrap(entry: str, fn: Any, *, has_self: bool = False, cfg: bool = False) -> Any:
    sig = inspect.signature(fn)

    @functools.wraps(fn)
    def inner(*args: Any, **kwargs: Any) -> Any:
        try:
            bound = sig.bind(*args, **kwargs)
            for name, value in bound.arguments.items():
                if has_self and name == "self":
                    continue
                if sig.parameters[name].kind is inspect.Parameter.VAR_KEYWORD:
                    for k, v in value.items():
                        _record(entry, k, v)
                elif sig.parameters[name].kind is inspect.Parameter.VAR_POSITIONAL:
                    _record(entry, name, list(value))
                else:
                    _record(entry, name, value)
            if cfg and args:
                _record(entry, "self._cfg", getattr(args[0], "_cfg", None))
        except Exception:  # noqa: BLE001
            pass
        return fn(*args, **kwargs)

    return inner


def _parse_space_wrapper(space: Any, *args: Any, **kwargs: Any) -> Any:
    _record("parse_space", "space", space)
    return _ORIG_PARSE(space, *args, **kwargs)


functools.update_wrapper(_parse_space_wrapper, _ORIG_PARSE)


def _patch_parse_space_everywhere() -> None:
    """Replace the original function in every loaded module that holds it."""
    for mname, mod in list(sys.modules.items()):
        if mod is None or not mname.startswith("lizyml"):
            continue
        try:
            items = list(vars(mod).items())
        except TypeError:
            continue
        for attr, val in items:
            if val is _ORIG_PARSE:
                setattr(mod, attr, _parse_space_wrapper)
                _PATCHED_MODULES.add(f"{mname}.{attr}")


def pytest_configure(config: Any) -> None:
    wrapped = _wrap("load_config", _loader.load_config)
    _loader.load_config = wrapped
    _model.load_config = wrapped  # Model.__init__ uses this module attribute
    Model.__init__ = _wrap("Model.__init__", Model.__init__, has_self=True)
    Model.tune = _wrap("Model.tune", Model.tune, has_self=True, cfg=True)
    Model.estimate_tune_memory = _wrap(
        "Model.estimate_tune_memory",
        Model.estimate_tune_memory,
        has_self=True,
        cfg=True,
    )
    Model.restore_tuning = _wrap(
        "Model.restore_tuning", Model.restore_tuning, has_self=True, cfg=True
    )
    Model.fit = _wrap("Model.fit", Model.fit, has_self=True)
    Tuner.tune = _wrap("Tuner.tune", Tuner.tune, has_self=True)
    _ss.parse_space = _parse_space_wrapper
    _patch_parse_space_everywhere()


def pytest_collection_finish(session: Any) -> None:
    _patch_parse_space_everywhere()  # modules imported during collection


def pytest_runtest_setup(item: Any) -> None:
    _CURRENT[0] = item.nodeid


def pytest_sessionfinish(session: Any, exitstatus: Any) -> None:
    table: dict[str, dict[str, dict[str, Any]]] = {}
    for test, entry, arg, hit in _RECORDS:
        e = table.setdefault(entry, {}).setdefault(
            arg, {"calls": 0, "tests": set(), "hits": 0, "hit_tests": set()}
        )
        e["calls"] += 1
        e["tests"].add(test)
        if hit:
            e["hits"] += 1
            e["hit_tests"].add(test)
    data = {
        "predicate": "int and abs(x) >= 10**640",
        "parse_space_patched": sorted(_PATCHED_MODULES),
        "entries": {
            entry: {
                arg: {
                    "calls": v["calls"],
                    "distinct_tests": len(v["tests"]),
                    "hits": v["hits"],
                    "distinct_hit_tests": len(v["hit_tests"]),
                    "hit_tests": sorted(v["hit_tests"]),
                }
                for arg, v in sorted(args.items())
            }
            for entry, args in sorted(table.items())
        },
        "all_hit_tests": sorted({t for t, _, _, h in _RECORDS if h}),
    }
    OUT.write_text(json.dumps(data, indent=1))
