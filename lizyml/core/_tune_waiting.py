"""_tune_waiting -- WAITING trials and the round that runs them (H-0152, #432).

``Model.tune`` itself never creates a WAITING trial; one reaches a stored study
only from outside (``study.enqueue_trial``, ``study.add_trial`` with a WAITING
row, or a public ``Tuner.tune(enqueue_params=...)`` that started no trial).
Optuna's ``optimize`` runs WAITING rows before it samples, and a trial's round
is decided by its number alone (``round_of``), so a round must start at the
rows it will run:

* :func:`claim_waiting_trials` -- the rows a new round that runs trials
  claims: the trailing WAITING rows numbered at or above ``L``, the last
  recorded round's ``start_trial``. The round's ``start_trial`` becomes the
  smallest of them, so the new round's range ``[S, inf)`` holds them and the
  earlier round's range shrinks by exactly those rows. A finished (not
  WAITING) trial is always below ``S`` and keeps its round.
* :func:`refuse_waiting_trials` -- what ``Model.tune`` refuses before any
  write (INV-R4) when the round runs trials (``plan.runs_optimize``), (b)
  first: ``waiting_trial_unattributable`` for a WAITING row below ``S`` (it
  would run inside the new round but count for an earlier one), then
  ``waiting_trial_outside_round`` for a claimed row the new round's effective
  space does not accept.
* :func:`as_run` / :func:`decides_every_waiting_row` -- ``tune`` plans from
  the study read as run (a WAITING row's ``params`` hold no run value;
  nothing trained on them). For a plan the refusal decides every WAITING row
  of, the smart-value check reads it as run too; for any other plan the
  stored rows are read strictly after the plan (``_tune_planning``).

Values are judged by exact type (H-0095's ``type() is`` style), and the
diagnostics carry names only: a fixed value is never rendered (an ``int``
above Python's digit limit cannot be). Each operation on a stored row's
objects takes one of two forms (the H-0152 table, #432
issuecomment-7255229559): (a) a base-type operation (``dict.__len__``,
``dict.items``, ``str.__str__``) after a ``type()`` judgment, or (b) a read
of a value Optuna built (the trial, its ``number`` and ``state``).
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime
from typing import TYPE_CHECKING, Any, Protocol

from lizyml.core.exceptions import ErrorCode, LizyMLError
from lizyml.core.types.search_dim import CategoricalDim, FloatDim, IntDim, SearchDim

if TYPE_CHECKING:
    from lizyml.tuning.lineage import TrialLike


class RoundPlan(Protocol):
    """The part of ``_tuning_plan.RoundPlan`` the refusal reads.

    A protocol, so this module (which ``_tuning_plan`` imports) imports
    nothing back from it.
    """

    @property
    def kind(self) -> str: ...

    @property
    def round_number(self) -> int: ...

    @property
    def start_trial(self) -> int: ...

    @property
    def effective(self) -> Sequence[SearchDim]: ...

    @property
    def runs_optimize(self) -> bool: ...


__all__ = [
    "OUTSIDE_ROUND",
    "SURFACE",
    "UNATTRIBUTABLE",
    "as_run",
    "claim_waiting_trials",
    "decides_every_waiting_row",
    "refuse_waiting_trials",
]

UNATTRIBUTABLE = "waiting_trial_unattributable"
OUTSIDE_ROUND = "waiting_trial_outside_round"
SURFACE = "tuning.study"
#: The Optuna system attribute that holds an enqueued row's fixed values.
FIXED_PARAMS = "fixed_params"


def _is_waiting(trial: Any) -> bool:
    # Form (b): the trial, its `state` member and the member's `name`.
    return bool(trial.state.name == "WAITING")


def claim_waiting_trials(
    trials: Sequence[TrialLike], last_start: int
) -> tuple[int, ...]:
    """The numbers of the trailing WAITING rows at or above *last_start*.

    "Trailing" is the unbroken run of WAITING rows at the end of the trial
    list in number order; a WAITING row followed by any other row is not
    claimed (it would make a finished trial part of the new round).
    """
    claimed: list[int] = []
    for trial in sorted(trials, key=lambda t: t.number, reverse=True):
        if not _is_waiting(trial) or trial.number < last_start:
            break
        claimed.append(trial.number)
    return tuple(sorted(claimed))


# ---------------------------------------------------------------------------
# Reading the study as run (implementation review round 1, finding 1)
# ---------------------------------------------------------------------------


def decides_every_waiting_row(plan: RoundPlan) -> bool:
    """Whether :func:`refuse_waiting_trials` decides every WAITING row.

    True for a new round that runs trials. Its start ``S`` is the smallest
    claimed row, or ``len(trials)`` when none is claimed, and the claimed
    rows are the whole trailing run of WAITING rows from ``S``, so every
    WAITING row is either below ``S`` (refused by (b)) or claimed (judged by
    (a), which refuses any row with ``params`` or ``distributions``). No
    WAITING row's values then reach a write or a reader. An open round runs
    the rows in its range unjudged, and a round that runs no trial leaves
    them in place: both keep the strict reading.
    """
    return plan.runs_optimize and plan.kind == "next"


@dataclass(frozen=True)
class _Unrun:
    """A WAITING row as run: its number, state and times, and no values."""

    number: int
    state: Any
    datetime_start: datetime | None
    datetime_complete: datetime | None
    params: dict[str, Any] = field(default_factory=dict)


def as_run(trials: Sequence[Any]) -> list[Any]:
    """*trials* with every WAITING row's ``params`` shown empty.

    For the readers of the values trials trained on: ``classify_study`` in
    ``tune``'s planning, and ``refuse_study_smart_values`` where
    :func:`decides_every_waiting_row` holds for the plan. Every other row is
    the given object.
    """
    return [
        _Unrun(t.number, t.state, t.datetime_start, t.datetime_complete)
        if _is_waiting(t)
        else t
        for t in trials
    ]


# ---------------------------------------------------------------------------
# The closed fixed-value predicate (policy 2 (a))
# ---------------------------------------------------------------------------


def _same_choice(choice: Any, value: Any) -> bool:
    """Same type exactly, and equal, or both NaN (a NaN choice is storable).

    A choice is exactly ``None`` / ``bool`` / ``int`` / ``float`` / ``str``
    (LizyML's own space), so ``==`` runs between two exact builtins.
    """
    if type(choice) is not type(value):
        return False
    if type(value) is float and math.isnan(value) and math.isnan(choice):
        return True
    return bool(choice == value)


def _inside(dim: SearchDim, value: Any) -> bool:
    """Whether the raw fixed *value* lies in *dim*, by exact type.

    An ``int`` on a float dimension is compared with the bounds as it is,
    never converted (``10**400`` is out of range, not an ``OverflowError``).
    """
    if isinstance(dim, CategoricalDim):
        return any(_same_choice(choice, value) for choice in dim.choices)
    kind = type(value)
    if isinstance(dim, IntDim):
        return kind is int and bool(dim.low <= value <= dim.high)
    assert isinstance(dim, FloatDim)  # noqa: S101 -- SearchDim is closed
    if kind is int:
        return bool(dim.low <= value <= dim.high)
    if kind is float:
        return math.isfinite(value) and bool(dim.low <= value <= dim.high)
    return False


def _find_fixed_params(system: Any) -> tuple[bool, bool, Any]:
    """``(found, malformed, value)`` of the ``fixed_params`` system attribute.

    No method of a stored key runs (#432 issuecomment-7254057093 and
    -7254701423): there is no ``in``, no ``system[...]`` and no ``hash()``,
    and the keys are walked with the base ``dict`` iteration
    (``dict.items``), because a subclass's own iteration can hash them (an
    ``OrderedDict``'s does). System attributes whose actual type
    (``type()``, not ``__class__``) is not a ``dict`` or a subclass of it
    are malformed (#432 issuecomment-7254903378). Only a key that is
    exactly ``str`` is compared, as a plain ``str``. A key of a ``str``
    subclass makes the row malformed when its plain value
    (``str.__str__``) is ``"fixed_params"``, and is ignored otherwise. Any
    other key is ignored: it cannot be the exact ``"fixed_params"`` without
    its own ``__eq__``, which is never run (Optuna's own lookup may still
    find it; that is out of scope).
    """
    if not issubclass(type(system), dict):  # `isinstance` reads `__class__`
        return False, True, None
    found, value = False, None
    for key, item in dict.items(system):
        kind = type(key)
        if kind is str:
            if str.__eq__(key, FIXED_PARAMS):
                found, value = True, item
        elif issubclass(kind, str) and str.__str__(key) == FIXED_PARAMS:
            return False, True, None
    return found, False, value


def _is_empty_dict(value: Any) -> bool:
    """A ``dict`` (or subclass, by ``type()``) that ``dict.__len__`` finds
    empty; no method of *value* runs (#432 issuecomment-7255229559)."""
    return issubclass(type(value), dict) and dict.__len__(value) == 0


def _outside_names(trial: Any, dims: Mapping[str, SearchDim]) -> tuple[list[str], bool]:
    """The names that put a claimed row outside the round (``[]`` when it
    fits), and whether the row's shape is wrong (no ``space=`` can fix it).

    Every operation on the row's objects is a base-type operation after a
    ``type()`` judgment, or reads a value Optuna built (the H-0152 table,
    #432 issuecomment-7255229559).
    """
    if not (_is_empty_dict(trial.params) and _is_empty_dict(trial.distributions)):
        return ["params"], True  # a template row: values never suggested
    found, malformed, fixed = _find_fixed_params(trial.system_attrs)
    if malformed:
        return [FIXED_PARAMS], True
    if not found:
        # No fixed values found by this scan: (a) does not apply. Every
        # dimension is sampled unless Optuna's own lookup finds a key this
        # scan ignores (out of scope, #432 issuecomment-7254701423).
        return [], False
    if type(fixed) is not dict:
        return [FIXED_PARAMS], True
    items = list(dict.items(fixed))
    if not all(type(name) is str for name, _ in items):
        return [FIXED_PARAMS], True
    # Exact `str` names against LizyML's own `dims`: `str` hash and equality.
    names = [
        name
        for name, value in items
        if name not in dims or not _inside(dims[name], value)
    ]
    return names, False


# ---------------------------------------------------------------------------
# The refusal (policy 2)
# ---------------------------------------------------------------------------


def _refuse_unattributable(number: int, plan: RoundPlan) -> None:
    raise LizyMLError(
        code=ErrorCode.CONFIG_INVALID,
        user_message=(
            f"trial {number} of the study is WAITING but numbered below round "
            f"{plan.round_number}'s first trial {plan.start_trial}: if it ran, its "
            "number would count it for an earlier round. Optuna has no public API "
            "to delete a WAITING trial; continue in a new study."
        ),
        context={"reason": UNATTRIBUTABLE, "trial": number, "surface": SURFACE},
    )


def _refuse_outside(
    number: int, names: list[str], plan: RoundPlan, *, shape: bool
) -> None:
    if shape:
        what = f"it is not a plain enqueued row ({', '.join(names)})"
        hint = (
            "Optuna has no public API to delete a WAITING trial; continue in a "
            "new study."
        )
    else:
        what = f"its fixed values do not fit the round's space ({', '.join(names)})"
        hint = (
            "Resume with a space= whose dimensions accept every fixed name and "
            "value, if there is one; otherwise continue in a new study."
        )
    raise LizyMLError(
        code=ErrorCode.CONFIG_INVALID,
        user_message=(
            f"trial {number} of the study is WAITING and round "
            f"{plan.round_number} would run it, but {what}. {hint}"
        ),
        context={
            "reason": OUTSIDE_ROUND,
            "trial": number,
            "names": names,
            "surface": SURFACE,
        },
    )


def refuse_waiting_trials(plan: RoundPlan, trials: Sequence[Any]) -> None:
    """Refuse a round that would run a WAITING row it cannot own (policy 2).

    Only when the round runs trials. (b) is judged first, for open and new
    rounds alike: a WAITING row numbered below ``plan.start_trial``. Then,
    for a new round only, (a): each claimed row (a WAITING row at or above
    ``plan.start_trial``) that is a template, carries a malformed
    ``fixed_params``, or fixes a name outside ``plan.effective`` or a value
    outside its dimension. Reads only.

    Raises:
        LizyMLError: ``CONFIG_INVALID`` with ``reason``
            ``"waiting_trial_unattributable"`` (context ``trial``,
            ``surface``) or ``"waiting_trial_outside_round"`` (context
            ``trial``, ``names``, ``surface``).
    """
    if not plan.runs_optimize:
        return
    waiting = sorted((t for t in trials if _is_waiting(t)), key=lambda t: int(t.number))
    for trial in waiting:
        if trial.number < plan.start_trial:
            _refuse_unattributable(trial.number, plan)
    if plan.kind != "next":  # only a new round after a recorded one claims
        return
    dims = {dim.name: dim for dim in plan.effective}
    for trial in waiting:
        names, shape = _outside_names(trial, dims)
        if names:
            _refuse_outside(trial.number, names, plan, shape=shape)
