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
  (``nan`` included), is refused (rule ``open_unit_interval``);
* a choice whose type is not exactly one of H-0095's choice types
  (``NoneType``, ``bool``, ``int``, ``float``, ``str``) is refused for both
  dimensions (rule ``unsupported_type``; the H-0151 revision of
  #434 issuecomment-7250763171). A provider's default space skips H-0095's
  entrance check, and a subclass can override any operation the rules above
  would call, so the type is judged by identity before anything else runs.

Only ``type(choice)`` is read before the type is known to be exact. A
dimension name is matched only when its type is exactly ``str`` (owner ruling
#434 issuecomment-7251155821): a parsed space already requires that, so only
a provider could supply a ``str`` subclass name, and this check does not
handle one. The refusal names the dimension by this module's own constant.

Numeric ranges are not checked: whether a sampler draws an end value is its
own business, and recorded ranges that trained must stay accepted.
"""

from __future__ import annotations

import math
from typing import Any

from lizyml.core._tune_budget import value_text
from lizyml.core.exceptions import ErrorCode, LizyMLError
from lizyml.core.types.search_dim import CategoricalDim, SearchDim
from lizyml.tuning.search_space import _ALLOWED_CHOICE_TYPES

REASON = "training_dimension_value"
ESR = "early_stopping_rounds"
VR = "validation_ratio"

_EXPECTED = {
    ESR: "an int-convertible number (not None, a str, or nan/inf)",
    VR: "a number strictly between 0 and 1",
}


def _exact_type(choice: Any) -> bool:
    """Whether *choice*'s type is exactly one of H-0095's choice types.

    ``type()`` and ``is`` run no code of the choice or of its metaclass.
    """
    kind = type(choice)
    return any(kind is allowed for allowed in _ALLOWED_CHOICE_TYPES)


def _early_stopping_rule(choice: Any) -> str | None:
    """The rule a ``early_stopping_rounds`` *choice* of exact type breaks."""
    kind = type(choice)
    if choice is None:
        return "none"
    if kind is str:
        return "str"
    if kind is float and not math.isfinite(choice):
        return "not_finite"
    return None


def _validation_ratio_rule(choice: Any) -> str | None:
    """The rule a ``validation_ratio`` *choice* of exact type breaks."""
    if choice is None:
        return "none"
    # exact bool, int, float or str: ``float()`` raises only ValueError (a
    # non-numeric str) or OverflowError (an int too large for a float)
    try:
        ratio = float(choice)
    except (ValueError, OverflowError):
        return "open_unit_interval"
    return None if 0.0 < ratio < 1.0 else "open_unit_interval"


_RULES = {ESR: _early_stopping_rule, VR: _validation_ratio_rule}


def _rule(name: str, choice: Any) -> str | None:
    """The rule *choice* of the dimension *name* breaks, or ``None``."""
    if not _exact_type(choice):
        return "unsupported_type"
    return _RULES[name](choice)


def _canonical_name(name: Any) -> str | None:
    """:data:`ESR` or :data:`VR` when *name* is that name, else ``None``.

    Only an exact ``str`` matches; ``type()`` and ``is`` run no code of a
    subclass, so the comparison runs on an exact string only.
    """
    if type(name) is not str:
        return None
    for known in (ESR, VR):
        if name == known:
            return known
    return None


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
        name = _canonical_name(dim.name)
        if name is None:
            continue
        for choice in dim.choices:
            rule = _rule(name, choice)
            if rule is None:
                continue
            text = value_text(choice)
            raise LizyMLError(
                code=ErrorCode.CONFIG_INVALID,
                user_message=(
                    f"{surface}: category: training dimension '{name}' has "
                    f"the choice {text}, which a trial cannot use; every choice "
                    f"must be {_EXPECTED[name]}, of type None, bool, int, float "
                    "or str exactly."
                ),
                context={
                    "surface": surface,
                    "dim": name,
                    "reason": REASON,
                    "value": text,
                    "rule": rule,
                },
            )
