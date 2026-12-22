"""Replay plugin (#457): how often the H-0154 rules would fire.

Wraps ``classify_study`` in every module that holds it, evaluates the proposed
rules on the same arguments, records the result, and returns the original
outcome unchanged. Nothing is refused by the plugin.

Rules (H-0154 policies 1 and 2), tried where ``classify_study`` gets to them:

* ``record_int``: an exact ``int`` above 640 digits in the study record, a
  round record or a round end;
* ``record_raises``: a decoder raises anything but its own refusal;
* ``record_step``: a dimension with ``step <= 0``;
* ``record_timeout``: a round timeout that ``float()`` cannot take;
* ``round_key``: a round number of more than 640 digits in a key name;
* ``attr_name``: an attribute name that is not a ``str``;
* ``name``: a trial parameter name that is not a ``str``;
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
from lizyml.core.types.search_dim import CategoricalDim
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


def _record_hits(decoder: Any, payload: Any) -> set[str]:
    if _find_long_int(payload, (), set()) is not None:
        return {"record_int"}
    try:
        record = decoder(payload)
    except LineageCodecError:
        return set()
    except Exception:  # noqa: BLE001 - this is the rule being measured
        return {"record_raises"}
    hits: set[str] = set()
    for field in ("origin_space", "space_arg", "declared", "effective"):
        for dim in getattr(record, field, None) or ():
            if isinstance(dim, CategoricalDim) or dim.step is None:
                continue
            _COUNTS["stepped_dims"] += 1
            if dim.step <= 0:
                hits.add("record_step")
    try:
        float(getattr(record, "timeout", None) or 0)
    except OverflowError:
        hits.add("record_timeout")
    return hits


def _rules(user_attrs: Any, trials: Any) -> set[str]:
    if _lineage.STUDY_KEY not in user_attrs:
        return set()
    hits = _record_hits(decode_study, user_attrs[_lineage.STUDY_KEY])
    if any(not isinstance(key, str) for key in user_attrs):
        hits.add("attr_name")
    rounds = 0
    for key, payload in user_attrs.items():
        match = KEY.fullmatch(key) if isinstance(key, str) else None
        if match is None:
            continue
        rounds += 1
        if len(match.group(1)) > INT_DIGIT_LIMIT:
            hits.add("round_key")
        elif match.group(2):
            hits |= _record_hits(decode_round_end, payload)
        else:
            hits |= _record_hits(decode_round, payload)
    if rounds and any(not isinstance(n, str) for t in trials for n in t.params):
        hits.add("name")
    if hits:
        return hits
    lineage = _ORIGINAL(user_attrs, trials)
    if lineage.state not in ("open", "completed", "failed"):
        return hits
    for t in trials:
        _COUNTS["rows_read"] += 1
        try:
            recorded_trial_params(lineage, t)
        except Exception:  # noqa: BLE001 - this is the rule being measured
            hits.add("value")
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
