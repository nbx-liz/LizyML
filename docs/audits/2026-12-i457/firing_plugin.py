"""Replay plugin (#457): how often the H-0154 rules would fire.

Wraps ``classify_study`` in every module that holds it, evaluates the proposed
rules on the same arguments, records the result, and returns the original
outcome unchanged. Nothing is refused by the plugin.

Rules (H-0154 policies 1 and 2), tried in the order of
``classify_study``; the first one that refuses ends the reading:

* ``record_int``: an exact ``int`` above 640 digits in the study record, a
  round record or a round end;
* ``record_raises``: a decoder raises anything but its own refusal;
* ``record_timeout``: a round timeout that ``float()`` cannot take;
* ``round_key``: a round number of more than 640 digits in a key name;
* ``attr_name``: an attribute name that is not a ``str``;
* ``name``: a trial parameter name that is not a ``str``;
* ``value_int``: a trial value that is an exact ``int`` above 640 digits;
* ``value``: ``recorded_trial_params`` raises on a row of a study whose state
  is ``open``, ``completed`` or ``failed``.

``state`` is what the original returned (``raised:<type>`` when it raised).
A hit whose state is neither ``unreadable`` nor ``inconsistent`` is a study
whose reported state the rules change.
"""

from __future__ import annotations

import collections
import json
import os
import re
from pathlib import Path
from typing import Any

import lizyml  # noqa: F401 - import order: the package first
from lizyml.core import _model_tuning, _tune_planning, _tuning_restore
from lizyml.core.magnitude import INT_DIGIT_LIMIT, _find_long_int
from lizyml.core.tuning_codec import LineageCodecError
from lizyml.tuning import lineage as _lineage
from lizyml.tuning import study_lineage as _study_lineage
from lizyml.tuning.lineage_records import (
    decode_round,
    decode_round_end,
    decode_study,
)
from lizyml.tuning.rounds import recorded_trial_params

KEY = re.compile(r"lizyml:round:([1-9][0-9]*)(:end)?")
OUT = Path(os.environ["FIRING_OUT"])
_ORIGINAL = _lineage.classify_study
_COUNTS: collections.Counter[str] = collections.Counter()
_TESTS: dict[str, set[str]] = collections.defaultdict(set)
_CURRENT = [""]


BOUND = 10**INT_DIGIT_LIMIT


class _NoParams:
    """A row without its parameters: only the round starts are judged."""

    def __init__(self, trial: Any) -> None:
        self.number = trial.number
        self.params: dict[str, Any] = {}


def _record(decoder: Any, payload: Any) -> tuple[Any, str | None]:
    """The decoded record, or ``None`` and the rule that refuses it.

    ``(None, None)`` is a refusal the decoder already makes.
    """
    try:
        if _find_long_int(payload, (), set()) is not None:
            return None, "record_int"
        record = decoder(payload)
    except LineageCodecError:
        return None, None
    except MemoryError:  # policy 1 lets it through
        raise
    except Exception:  # noqa: BLE001 - this is the rule being measured
        return None, "record_raises"
    try:
        float(getattr(record, "timeout", None) or 0)
    except OverflowError:
        return None, "record_timeout"
    return record, None


def _rules(user_attrs: Any, trials: Any) -> set[str]:
    if _lineage.STUDY_KEY not in user_attrs:
        return set()
    study, rule = _record(decode_study, user_attrs[_lineage.STUDY_KEY])
    if study is None:
        return {rule} if rule else set()
    hits: set[str] = set()
    named = {k: v for k, v in user_attrs.items() if isinstance(k, str)}
    if len(named) != len(user_attrs):
        hits.add("attr_name")  # skipped, not refused: the reading goes on
    for key in named:
        match = KEY.fullmatch(key)
        if match is not None and len(match.group(1)) > INT_DIGIT_LIMIT:
            return {*hits, "round_key"}
    keys = _lineage._collect_round_keys(named)
    if keys.empty or _lineage._structure_problem(keys, len(trials)) is not None:
        return hits
    rounds = []
    routes: dict[str, Any] = {}
    for k in sorted(keys.rounds):
        record, rule = _record(decode_round, keys.rounds[k])
        if record is not None and record.round != k:
            return hits
        if record is not None and k in keys.ends:
            end, rule = _record(decode_round_end, keys.ends[k])
            record = record if end is not None else None
        if record is None:
            return {*hits, rule} if rule else hits
        rounds.append(record)
    try:
        for record in rounds:
            routes = _lineage.merge_routes(routes, record.routes_added)
    except _lineage.RouteConflict:
        return hits
    starts_only = [_NoParams(t) for t in trials]
    if _lineage._trial_problem(tuple(rounds), routes, starts_only) is not None:
        return hits
    if any(not isinstance(n, str) for t in trials for n in t.params):
        return {*hits, "name"}
    if _lineage._trial_problem(tuple(rounds), routes, trials) is not None:
        return hits
    lineage = _ORIGINAL(named, trials)
    assert lineage.state in ("open", "completed", "failed"), lineage.state
    for t in sorted(trials, key=lambda t: t.number):
        if any(type(v) is int and abs(v) >= BOUND for v in t.params.values()):
            return {*hits, "value_int"}
        _COUNTS["rows_read"] += 1
        try:
            recorded_trial_params(lineage, t)
        except MemoryError:
            raise
        except Exception:  # noqa: BLE001 - this is the rule being measured
            return {*hits, "value"}
    return hits


def _wrapped(user_attrs: Any, trials: Any) -> Any:
    trials = list(trials)
    _COUNTS["calls"] += 1
    _COUNTS["trials"] += len(trials)
    try:
        hits = _rules(user_attrs, trials)
    except Exception as exc:  # noqa: BLE001 - counted, so it cannot pass as a miss
        hits = {f"rule_error:{type(exc).__name__}"}
    state = "raised"
    try:
        result = _ORIGINAL(user_attrs, trials)
        state = result.state
        return result
    except Exception as exc:
        state = f"raised:{type(exc).__name__}"
        raise
    finally:
        if any(not rule.startswith("rule_error") for rule in hits):
            _COUNTS["hit_calls"] += 1
        for rule in hits:
            _COUNTS[f"{rule}|{state}"] += 1
            _TESTS[f"{rule}|{state}"].add(_CURRENT[0])


def pytest_configure(config: Any) -> None:
    for module in (
        _lineage,
        _study_lineage,
        _model_tuning,
        _tune_planning,
        _tuning_restore,
    ):
        assert module.classify_study is _ORIGINAL, module
        module.classify_study = _wrapped


def pytest_runtest_setup(item: Any) -> None:
    _CURRENT[0] = item.nodeid


def pytest_sessionfinish(session: Any, exitstatus: Any) -> None:
    OUT.write_text(
        json.dumps(
            {
                "counts": dict(sorted(_COUNTS.items())),
                "tests": {k: sorted(v) for k, v in sorted(_TESTS.items())},
            },
            indent=1,
        )
        + "\n"
    )
