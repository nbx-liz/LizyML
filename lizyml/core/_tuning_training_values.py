"""Admission check for ``category: training`` choices (H-0151).

Trial assembly converts a sampled ``early_stopping_rounds`` with ``int(...)``
and a sampled ``validation_ratio`` with ``float(...)``, and the inner valid
class refuses a ratio outside the open interval (0, 1). A categorical choice
those conversions cannot use used to surface only inside a trial: as a failed
trial (a budgeted tune, or ``ValueError``) or, for ``TypeError`` and
``OverflowError``, as ``TUNING_FAILED`` of the whole tune. The choices are
refused here, before any study write (INV-R4), by closed per-type rules:

* ``None`` is refused for both dimensions (rule ``none``);
* ``early_stopping_rounds``: a ``str`` is refused by type (rule ``str``; the
  ``int(str)`` result depends on Python's integer-string limit), and a
  non-finite ``float`` is refused (rule ``not_finite``);
* ``validation_ratio``: ``float(v)`` raising, or a result outside (0, 1)
  (``nan`` included), is refused (rule ``open_unit_interval``).

Numeric ranges are not checked: whether a sampler draws an end value is its
own business, and recorded ranges that trained must stay accepted.
"""

from __future__ import annotations

import math
from typing import Any

from lizyml.core._tune_budget import value_text
from lizyml.core.exceptions import ErrorCode, LizyMLError
from lizyml.core.types.search_dim import CategoricalDim, SearchDim

REASON = "training_dimension_value"

_EXPECTED = {
    "early_stopping_rounds": "an int-convertible number (not None, a str, or nan/inf)",
    "validation_ratio": "a number strictly between 0 and 1",
}


def _early_stopping_rule(choice: Any) -> str | None:
    """The rule a ``early_stopping_rounds`` *choice* breaks, or ``None``."""
    if choice is None:
        return "none"
    if isinstance(choice, str):
        return "str"
    if isinstance(choice, float) and not math.isfinite(choice):
        return "not_finite"
    return None


def _validation_ratio_rule(choice: Any) -> str | None:
    """The rule a ``validation_ratio`` *choice* breaks, or ``None``."""
    if choice is None:
        return "none"
    # Any ``Exception`` from the conversion is a refusal: a provider's default
    # choice is not held to H-0095's closed set of types, so its ``__float__``
    # may raise anything. A ``BaseException`` that is not one propagates.
    try:
        ratio = float(choice)
    except Exception:  # noqa: BLE001 - every conversion failure is refused
        return "open_unit_interval"
    return None if 0.0 < ratio < 1.0 else "open_unit_interval"


_RULES = {
    "early_stopping_rounds": _early_stopping_rule,
    "validation_ratio": _validation_ratio_rule,
}


def check_training_dimension_values(space: list[SearchDim], *, surface: str) -> None:
    """Refuse a categorical training choice no trial can be assembled from.

    Args:
        space: The round's effective space.
        surface: ``tuning.optuna.space`` or ``tune(space=)``.

    Raises:
        LizyMLError: ``CONFIG_INVALID`` with ``reason``
            ``"training_dimension_value"``, ``surface``, ``dim``, ``value``
            (the first refused choice, rendered without raising) and ``rule``.
    """
    for dim in space:
        if dim.category != "training" or not isinstance(dim, CategoricalDim):
            continue
        rule_of = _RULES.get(dim.name)
        if rule_of is None:
            continue
        for choice in dim.choices:
            rule = rule_of(choice)
            if rule is None:
                continue
            text = value_text(choice)
            raise LizyMLError(
                code=ErrorCode.CONFIG_INVALID,
                user_message=(
                    f"{surface}: category: training dimension '{dim.name}' has "
                    f"the choice {text}, which a trial cannot use; every choice "
                    f"must be {_EXPECTED[dim.name]}."
                ),
                context={
                    "surface": surface,
                    "dim": dim.name,
                    "reason": REASON,
                    "value": text,
                    "rule": rule,
                },
            )
