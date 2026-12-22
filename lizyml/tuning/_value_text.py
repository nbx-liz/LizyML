"""Renderings of a refused value that never raise (H-0150, H-0153).

Layer 2, so :mod:`lizyml.tuning.search_space` and the facade share them.
:func:`int_text` is Layer 0 (:mod:`lizyml.core.magnitude`).
"""

from __future__ import annotations

from typing import Any

from lizyml.core.magnitude import int_text
from lizyml.tuning.trial_failure import MAX_TEXT


def value_text(value: Any) -> str:
    """A rendering of any *value* that never raises.

    An ``int`` (not a ``bool``) goes through :func:`int_text`; anything else
    is its ``repr`` cut to :data:`MAX_TEXT`. Both carry the type name. A
    ``repr`` that raises or returns a non-str, or any other ``Exception``
    while the text is built (a ``str`` subclass whose slicing or formatting
    raises, say), gives ``<unprintable TYPE>``. A ``BaseException`` that is
    not an ``Exception`` propagates.
    """
    name = _type_name(value)
    try:
        if isinstance(value, int) and not isinstance(value, bool):
            # an exact int: no method of an int subclass is called
            text = int_text(int.__int__(value))
            return text if text.startswith("<") else f"{text} ({name})"
        text = repr(value)
        if not isinstance(text, str):
            return f"<unprintable {name}>"
        return f"{_plain(text)[:MAX_TEXT]} ({name})"
    except Exception:  # noqa: BLE001 - the rendering must not raise
        return f"<unprintable {name}>"


def _plain(text: str) -> str:
    """An exact ``str`` copy of *text*, calling no method of a subclass.

    ``str.__str__`` is the C slot: it copies a subclass instance into an exact
    ``str`` and raises ``TypeError`` for an object that only claims to be one.
    Every piece :func:`value_text` returns or formats passes through here (or
    is built from exact ``str`` values), so a ``str`` subclass whose slicing,
    formatting or ``startswith`` raises cannot reach the caller.
    """
    return str.__str__(text)


def _type_name(value: Any) -> str:
    """The type name of *value*, cut to :data:`MAX_TEXT`; never raises.

    The result is always an exact ``str``.
    """
    try:
        name = type.__getattribute__(type(value), "__name__")
        if not isinstance(name, str):
            return "<unknown type>"
        return _plain(name)[:MAX_TEXT]
    except Exception:  # noqa: BLE001 - the rendering must not raise
        return "<unknown type>"


def str_or_value_text(value: Any) -> str:
    """``str(value)``, or :func:`value_text` when ``str`` raises."""
    try:
        return str(value)
    except Exception:  # noqa: BLE001 - the refusal must not raise
        return value_text(value)
