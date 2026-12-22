"""The magnitudes LizyML accepts.

A search dimension's (H-0124 amendment 1, policy 9) and, on the tune entry
points, the digits of any ``int`` (H-0153, below).

Optuna samples every number as a ``float`` (``docs/audits/2026-10-tuning-resume/
probes/optuna_magnitude_facts.txt``):

* a ``float`` range whose width ``high - low`` is not a finite ``float`` fails
  to sample (``OverflowError: Range exceeds valid bounds``), even when each
  bound is finite;
* an ``int`` range is widened by half a step on each side and sampled as a
  ``float``. Half-integers are exact only below ``2**52``; from ``2**53``
  neighbouring integers share a ``float`` and the search silently gets coarser,
  and far enough out it fails.

So a ``float`` dimension's exact width must be at most ``sys.float_info.max``
and an ``int`` dimension's ``low``, ``high`` and ``step`` at most ``2**52`` in
absolute value. These predicates are pure, so the format readers, the
expansion and the tuning codec share them. Layer 0 (H-0134): the tuning codec
(:mod:`lizyml.core.tuning_codec`) reads them, and persistence writes through
that codec.

An ``int`` above Python's integer string digit limit (4300 by default, 640 at
the lowest) makes ``str``, ``repr`` and ``json.dumps`` raise ``ValueError``.
:func:`refuse_int_too_long` refuses one above 640 digits before anything can
write it (H-0153); the reader of a stored study finds one with
:func:`long_int_in` and :func:`int_too_long` (H-0154).
"""

from __future__ import annotations

import math
import sys
from collections.abc import Iterator, Sequence
from decimal import Decimal
from fractions import Fraction
from typing import Any

import numpy as np

from lizyml.core.exceptions import ErrorCode, LizyMLError

__all__ = [
    "FLOAT_WIDTH_LIMIT",
    "INT_DIGIT_LIMIT",
    "INT_LIMIT",
    "exact",
    "finite_float",
    "int_text",
    "int_too_large",
    "int_too_long",
    "long_int_in",
    "refuse_int_too_long",
    "width_too_large",
]

INT_LIMIT: int = 2**52
"""The largest absolute value of an ``int`` dim's ``low``, ``high`` or ``step``."""

FLOAT_WIDTH_LIMIT: Fraction = Fraction(sys.float_info.max)
"""The largest exact width ``high - low`` of a ``float`` dimension."""


def exact(value: Any) -> Fraction:
    """*value* as an exact rational: an integer as itself, else its float's text.

    A ``float`` (or a numpy floating scalar) is read through the shortest
    ``str`` of its ``float`` value, the reading Optuna's own step arithmetic
    uses; an ``int`` or numpy integer is exact already. The value must be
    finite.
    """
    if type(value) is int or isinstance(value, np.integer):
        return Fraction(int(value))
    if isinstance(value, Fraction):
        return value
    return Fraction(Decimal(str(float(value))))


def int_too_large(value: int) -> bool:
    """Whether an ``int`` dimension's *value* is past ``INT_LIMIT``."""
    return abs(value) > INT_LIMIT


def _binary(value: Any) -> Fraction:
    """The exact value a finite bound has as Optuna receives it.

    Optuna turns every bound into a ``float`` (an ``int`` bound of a
    ``float`` dimension too), so the width is judged on those values. An
    ``int`` too large for a ``float`` keeps its exact value, which is past the
    limit anyway.
    """
    try:
        return Fraction(float(value))
    except OverflowError:
        return Fraction(int(value))


def width_too_large(low: Any, high: Any) -> bool:
    """Whether the exact width ``high - low`` of finite bounds is past the limit.

    The width of the values themselves (a ``float`` read as its binary value,
    not as its shortest text the grid uses): when it is at most the largest
    float, the ``float`` subtraction Optuna does is finite too. Through the
    shortest text, ``[-max / 2, max / 2]`` would read wider than ``max`` though
    its ``float`` width is exactly ``max``.
    """
    return _binary(high) - _binary(low) > FLOAT_WIDTH_LIMIT


def finite_float(value: Any) -> bool:
    """Whether *value* is a number whose ``float`` is finite.

    An ``int`` too large for a ``float`` is not (``float()`` raises).
    """
    try:
        return math.isfinite(float(value))
    except OverflowError:
        return False


#: The most decimal digits of an ``int`` the tune entry points accept: the
#: lowest digit limit Python allows, so any accepted ``int`` can be written
#: under every limit. The limit of the running process is never read.
INT_DIGIT_LIMIT: int = 640

_DIGIT_BOUND: int = 10**INT_DIGIT_LIMIT

#: An ``int`` wider than this many bits is written by its bit length.
_INT_BITS = 64

#: A path component for a key whose type is exactly one of these. A key of
#: any other type gets one fixed text: no type name is read from it.
_KEY_LABELS: tuple[tuple[type, str], ...] = (
    (float, "<key of type float>"),
    (bool, "<key of type bool>"),
    (type(None), "<key of type NoneType>"),
    (tuple, "<key of type tuple>"),
    (frozenset, "<key of type frozenset>"),
)

#: ``None`` for a root, else ``(parent, component)``; a list only on refusal.
_Node = tuple[Any, Any] | None
#: One object to visit: its path, itself, and whether it is inside a dict key
#: (the path then ends at that key).
_Visit = tuple[_Node, Any, bool]


def int_text(value: int) -> str:
    """*value* in decimal when it fits in 64 bits, else its sign and bit
    length. Never raises: ``str()`` of a wide ``int`` can (Python's limit on
    integer-string conversion), so it is never called for one."""
    bits = value.bit_length()
    if bits <= _INT_BITS:
        return str(value)
    sign = "-" if value < 0 else ""
    return f"<{sign}int of {bits} bits>"


def int_too_long(value: Any) -> bool:
    """Whether *value* is exactly an ``int`` of more than
    :data:`INT_DIGIT_LIMIT` digits. Never converts it to decimal."""
    return type(value) is int and int.__ge__(int.__abs__(value), _DIGIT_BOUND)


def long_int_in(root: Any) -> int | None:
    """The first ``int`` past the bound inside *root*, a value of built-in
    containers (:func:`refuse_int_too_long`'s walk, without a config model)."""
    found = _find_long_int(root, (), set())
    return None if found is None else found[1]


def refuse_int_too_long(
    surface: str,
    roots: Sequence[tuple[str, Any]],
    model_types: tuple[type, ...],
) -> None:
    """Refuse an ``int`` above :data:`INT_DIGIT_LIMIT` digits under *roots*.

    Each root is ``(name, object)``, walked in order, depth first, a dict key
    before its value, each container in its own order; the first violation
    ends the walk. A type is compared by identity, never a subclass. Only
    ``dict``, ``list``, ``tuple``, ``set``, ``frozenset`` (each through the
    built-in type's own method) and the pydantic classes of *model_types* (the
    values of their instance ``__dict__``, except under a private attribute's
    name) are entered, so no method a caller wrote runs. Anything else is not
    looked into.

    Raises:
        LizyMLError: ``CONFIG_INVALID`` (``reason: "int_too_long"``), which
            never writes the value in decimal.
    """
    seen: set[int] = set()
    for root, value in roots:
        found = _find_long_int(value, model_types, seen)
        if found is None:
            continue
        node, long_int = found
        steps: list[Any] = []
        while node is not None:
            node, step = node
            steps.append(step)
        steps.reverse()
        text = int_text(long_int)
        raise LizyMLError(
            code=ErrorCode.CONFIG_INVALID,
            user_message=(
                f"{surface} does not accept an int of more than "
                f"{INT_DIGIT_LIMIT} digits: {root} holds {text} at path {steps}."
            ),
            context={
                "surface": surface,
                "root": root,
                "reason": "int_too_long",
                "path": steps,
                "max_digits": INT_DIGIT_LIMIT,
                "value": text,
            },
        )


def _find_long_int(
    root: Any, model_types: tuple[type, ...], seen: set[int]
) -> tuple[_Node, int] | None:
    """The first ``int`` past the bound under *root*, with its path.

    An explicit stack, so depth is not limited by recursion; a container in
    *seen* (by ``id``) is not entered again, so a cycle ends.
    """
    stack: list[Iterator[_Visit]] = [iter(((None, root, False),))]
    while stack:
        visit = next(stack[-1], None)
        if visit is None:
            stack.pop()
            continue
        node, value, in_key = visit
        if type(value) is int:
            if int_too_long(value):
                return node, value
        elif id(value) not in seen:
            children = _children(node, value, in_key, model_types)
            if children is not None:
                seen.add(id(value))
                stack.append(children)
    return None


def _children(
    node: _Node, value: Any, in_key: bool, model_types: tuple[type, ...]
) -> Iterator[_Visit] | None:
    """What to visit inside *value*; ``None`` for a type that is not entered."""
    kind = type(value)
    if kind is dict:
        return _dict_children(node, value, in_key)
    if kind is list or kind is tuple:
        return (
            (node if in_key else (node, index), item, in_key)
            for index, item in enumerate(kind.__iter__(value))
        )
    if kind is set or kind is frozenset:
        member = node if in_key else (node, "<set member>")
        return ((member, item, in_key) for item in kind.__iter__(value))
    if any(kind is model for model in model_types):
        fields = object.__getattribute__(value, "__dict__")
        # pydantic 2.1 leaves a private name given to ``model_construct`` in
        # ``__dict__``. Only an exact ``str`` is looked up: a subclass could
        # bring its own ``__hash__`` or ``__eq__``.
        private = kind.__private_attributes__
        return (
            (node if in_key else (node, _key_component(name)), item, in_key)
            for name, item in dict.items(fields)
            if not (type(name) is str and name in private)
        )
    return None


def _dict_children(node: _Node, value: Any, in_key: bool) -> Iterator[_Visit]:
    for key, item in dict.items(value):
        at = node if in_key else (node, _key_component(key))
        yield at, key, True
        yield at, item, in_key


def _key_component(key: Any) -> str:
    """How a path names *key*, calling no method of it and no ``repr``."""
    kind = type(key)
    if kind is str:
        return str.__str__(key)
    if kind is int:
        return int_text(key)
    for known, label in _KEY_LABELS:
        if kind is known:
            return label
    return "<key of another type>"
