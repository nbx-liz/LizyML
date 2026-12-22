"""Replay plugin (#457): how often the H-0154 rules would fire.

Wraps ``classify_study`` in every module that holds it, evaluates the proposed
rules on the same arguments, records the result, and returns the original
outcome unchanged. Nothing is refused by the plugin.

Rules (H-0154 policies 1 and 2):

* ``record``: an exact ``int`` above 640 digits in ``lizyml:study`` or in a
  round record or round end;
* ``round_key``: a round number of more than 640 digits in a key name;
* ``name``: a trial parameter name that is not a ``str``;
* ``value_digits``: a trial value that is an exact ``int`` above 640 digits;
* ``decode``: a value that ``grid_value`` cannot read with the stepped
  dimension of the trial's own round.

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
from lizyml.core.types.search_dim import CategoricalDim
from lizyml.tuning import lineage as _lineage
from lizyml.tuning import study_lineage as _study_lineage
from lizyml.tuning._step_grid import grid_value

BOUND = 10**INT_DIGIT_LIMIT
KEY = re.compile(r"lizyml:round:([1-9][0-9]*)(:end)?")
OUT = Path(os.environ["FIRING_OUT"])
_ORIGINAL = _lineage.classify_study
_COUNTS: collections.Counter[str] = collections.Counter()
_TESTS: dict[str, set[str]] = collections.defaultdict(set)
_CURRENT = [""]


def _rules(user_attrs: Any, trials: Any) -> set[str]:
    hits: set[str] = set()
    for key, payload in user_attrs.items():
        match = KEY.fullmatch(key)
        if match is not None and len(match.group(1)) > INT_DIGIT_LIMIT:
            hits.add("round_key")
        elif (
            key == _lineage.STUDY_KEY or match is not None
        ) and _find_long_int(payload, (), set()) is not None:
            hits.add("record")
    named = True
    for t in trials:
        for name, value in t.params.items():
            if not isinstance(name, str):
                hits.add("name")
                named = False
            if type(value) is int and abs(value) >= BOUND:
                hits.add("value_digits")
    if hits & {"round_key", "record"} or not named:
        return hits
    try:
        lineage = _ORIGINAL(user_attrs, trials)
    except Exception:  # noqa: BLE001 - recorded by the caller as raised:<type>
        return hits
    if not lineage.rounds:
        return hits
    dims = {r.round: {d.name: d for d in r.effective} for r in lineage.rounds}
    for t in trials:
        own = dims[_lineage.round_of(lineage.rounds, t.number)]
        for name, value in t.params.items():
            dim = own[name]
            if isinstance(dim, CategoricalDim) or dim.step is None:
                continue
            _COUNTS["decoded_values"] += 1
            try:
                grid_value(dim, value)
            except (TypeError, ValueError, OverflowError):
                hits.add("decode")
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
        if hits:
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
