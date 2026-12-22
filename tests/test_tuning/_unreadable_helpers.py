"""Shared helpers for the H-0154 tests (stored content LizyML cannot read).

* :func:`memory_study` / :func:`stepped_study` -- a closed study in in-memory
  storage; the second one's last round runs no trial and declares *spec* for
  ``feature_fraction`` (or another name).
* :func:`add_row` / :func:`add_raw_value` -- a row through ``create_trial``,
  or a value ``create_trial`` refuses, through ``set_trial_param``.
* :func:`edit_attr` / :func:`reopen` -- rewrite a record; drop a round's end.
* :func:`assert_refused` -- criteria 1, 2, 5, 6, 10, 11, 13 and 15: every
  reader under every digit limit, with the study unchanged.
* :func:`assert_rows_readable` -- INV-2 on a study.
"""

from __future__ import annotations

import contextlib
import copy
import re
import sys
from collections.abc import Callable, Iterator, Mapping
from pathlib import Path
from typing import Any

import optuna
import pytest
from optuna.distributions import BaseDistribution, CategoricalDistribution
from optuna.trial import TrialState, create_trial

from lizyml import Model
from lizyml.core.exceptions import ErrorCode, LizyMLError
from lizyml.tuning import read_study_lineage
from lizyml.tuning.lineage import classify_study, end_key
from lizyml.tuning.rounds import recorded_trial_params
from tests.test_tuning._resume_helpers import frame, space_of
from tests.test_tuning._waiting_helpers import (
    full_snapshot,
    lineage_of,
    resume,
    round_1,
    study_of,
)

#: The smallest ``int`` of 641 digits, and the largest of 640.
LONG = 10**640
EDGE = 10**640 - 1
#: One digit more than Python's default limit.
OVER_DEFAULT = 10**4300

ALL_STATES = ("WAITING", "RUNNING", "FAIL", "PRUNED", "COMPLETE")
STEPPED: dict[str, Any] = {"type": "float", "low": 0.5, "high": 1.0, "step": 0.1}
OUTSIDE = "waiting_trial_outside_round"

DIGIT_LIMITS = (4300, 0, 640)
_LONG_RUN = re.compile(r"[0-9]{641,}")


@contextlib.contextmanager
def digit_limit(limit: int) -> Iterator[None]:
    """Pin Python's digit limit, and restore it (a no-op without one)."""
    if not hasattr(sys, "set_int_max_str_digits"):
        yield
        return
    before = sys.get_int_max_str_digits()
    sys.set_int_max_str_digits(limit)
    try:
        yield
    finally:
        sys.set_int_max_str_digits(before)


# ---------------------------------------------------------------------------
# Studies
# ---------------------------------------------------------------------------


def memory_study(tmp_path: Path) -> tuple[Any, dict[str, Any]]:
    """Study ``s`` after one ``completed`` round, in in-memory storage."""
    return round_1(tmp_path, storage=optuna.storages.InMemoryStorage())


def declare(storage: Any, cfg: dict[str, Any], spec: dict[str, Any], name: str) -> None:
    """Close a ``failed`` round that runs no trial and declares *name*."""
    space = space_of(cfg)
    space[name] = dict(spec)
    with pytest.raises(LizyMLError) as info:
        resume(storage, cfg, n_trials=0, space=space)
    assert info.value.code is ErrorCode.TUNING_FAILED


def stepped_study(
    tmp_path: Path,
    spec: dict[str, Any] = STEPPED,
    name: str = "feature_fraction",
) -> tuple[Any, dict[str, Any]]:
    """:func:`memory_study` plus a no-trial round 2 that declares *name*."""
    storage, cfg = memory_study(tmp_path)
    declare(storage, cfg, spec, name)
    return storage, cfg


def add_row(
    storage: Any,
    state: str,
    params: dict[Any, Any],
    distributions: Mapping[Any, BaseDistribution] | None = None,
    *,
    value: float = 1.0,
) -> None:
    """Add a row; each value gets a one-choice distribution by default."""
    if distributions is None:
        distributions = {k: CategoricalDistribution([v]) for k, v in params.items()}
    study_of(storage).add_trial(
        create_trial(
            state=TrialState[state],
            value=value if state == "COMPLETE" else None,
            params=params,
            distributions=dict(distributions),
        )
    )


def add_raw_value(storage: Any, state: str, name: str, value: Any) -> None:
    """Add a row holding *value*, through the storage API.

    ``create_trial`` raises ``OverflowError`` for a wide ``int``;
    ``set_trial_param`` with the index of a categorical choice does not.
    """
    study = study_of(storage)
    trial_id = storage.create_new_trial(study._study_id)
    storage.set_trial_param(trial_id, name, 0, CategoricalDistribution([value]))
    storage.set_trial_state_values(trial_id, TrialState[state])
    assert study.trials[-1].params == {name: value}
    assert study.trials[-1].state is TrialState[state]


def edit_attr(storage: Any, key: str, edit: Callable[[Any], None]) -> None:
    """Rewrite the study attribute *key* after *edit* changed a copy of it."""
    study = study_of(storage)
    record = copy.deepcopy(study.user_attrs[key])
    edit(record)
    study.set_user_attr(key, record)


def reopen(storage: Any, k: int) -> None:
    """Drop round *k*'s end from an in-memory study: the round is open."""
    study = study_of(storage)
    storage._studies[study._study_id].user_attrs.pop(end_key(k))
    assert end_key(k) not in study_of(storage).user_attrs


def float_dim(dims: list[dict[str, Any]], name: str | None = None) -> dict[str, Any]:
    """The first encoded ``float`` dim of *dims* (or the one named *name*)."""
    return next(
        d for d in dims if d["kind"] == "float" and name in (None, d.get("name"))
    )


# ---------------------------------------------------------------------------
# Readers
# ---------------------------------------------------------------------------


def estimate(storage: Any, cfg: dict[str, Any]) -> Any:
    return Model(cfg, data=frame()).estimate_tune_memory(
        resume=True, storage=storage, study_name="s", n_trials=1
    )


def restore(storage: Any, cfg: dict[str, Any]) -> Any:
    return Model(cfg, data=frame()).restore_tuning(storage=storage, study_name="s")


#: The three readers that raise, without ``tune(n_trials=1)``.
RAISING: dict[str, Callable[[Any, dict[str, Any]], Any]] = {
    "tune_0": lambda storage, cfg: resume(storage, cfg, n_trials=0),
    "estimate": estimate,
    "restore": restore,
}


# ---------------------------------------------------------------------------
# Assertions
# ---------------------------------------------------------------------------


def canonical(value: Any, above: tuple[int, ...] = ()) -> Any:
    """*value* as nested tuples that compare by content.

    A cycle ends, a NaN equals a NaN, and an ``int`` is written in hex, which
    no digit limit applies to.
    """
    if id(value) in above:
        return "<cycle>"
    inside = (*above, id(value))
    if isinstance(value, dict):
        items = ((canonical(k), canonical(v, inside)) for k, v in value.items())
        return ("dict", tuple(items))
    if isinstance(value, (list, tuple)):
        return (type(value).__name__, tuple(canonical(v, inside) for v in value))
    if type(value) is int:
        return hex(value)
    if isinstance(value, BaseDistribution):
        return (type(value).__name__, canonical(vars(value), inside))
    return f"{type(value).__name__}:{value!r}"


def assert_printable(exc: LizyMLError, *, key_digits: bool = False) -> None:
    """The text, the context and the ``repr`` print, with no long expansion."""
    texts = (str(exc), exc.user_message, repr(exc), repr(exc.context))
    if not key_digits:
        assert not any(_LONG_RUN.search(text) for text in texts)


def _refusal(call: Callable[[], Any]) -> LizyMLError:
    with pytest.raises(LizyMLError) as info:
        call()
    assert info.value.code is ErrorCode.CONFIG_INVALID
    return info.value


def assert_refused(
    storage: Any,
    cfg: dict[str, Any],
    state: str = "inconsistent",
    *,
    waiting: bool = False,
    key_digits: bool = False,
) -> str:
    """Every reader reports *state* and changes nothing; returns the reason.

    ``waiting``: the unreadable row is WAITING, so ``tune(n_trials=1)`` claims
    it and refuses it by H-0152. ``key_digits``: an attribute's name holds more
    than 640 digits, and a reason may write that name.
    """
    before = canonical(full_snapshot(storage))
    reason = ""
    for limit in DIGIT_LIMITS:
        with digit_limit(limit):
            assert read_study_lineage(storage, "s").state == state
            lineage, _ = lineage_of(storage)
            assert lineage.state == state and lineage.reason is not None
            reason = lineage.reason
            assert key_digits or not _LONG_RUN.search(reason)
            for name, call in RAISING.items():
                exc = _refusal(lambda call=call: call(storage, cfg))
                assert exc.context["state"] == state, name
                assert reason in exc.user_message, name
                assert_printable(exc, key_digits=key_digits)
            exc = _refusal(lambda: resume(storage, cfg, n_trials=1))
            if waiting:
                assert exc.context["reason"] == OUTSIDE
            else:
                assert exc.context["state"] == state
            assert_printable(exc, key_digits=key_digits)
    assert canonical(full_snapshot(storage)) == before
    return reason


def assert_lineage_reads(user_attrs: Any, trials: Any) -> Any:
    """INV-1 and INV-2 on one input; returns the lineage."""
    lineage = classify_study(user_attrs, trials)
    if lineage.state in ("open", "completed", "failed"):
        for trial in trials:
            recorded_trial_params(lineage, trial)
    return lineage


def assert_rows_readable(storage: Any, state: str) -> None:
    """The study reports *state* and every row reads (INV-2)."""
    study = study_of(storage)
    assert assert_lineage_reads(study.user_attrs, study.trials).state == state
    assert read_study_lineage(storage, "s").state == state
