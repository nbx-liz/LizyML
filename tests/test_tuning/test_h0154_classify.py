"""H-0154 (#457): what ``classify_study`` guards, its check order, INV-1, INV-2.

Acceptance criterion 7 and the order of policy 3, on synthetic records and
rows (no storage, no training). INV-1: content made of plain values always
gives a ``Lineage``. INV-2: in the states ``open``, ``completed`` and
``failed`` every row can be read.
"""

from __future__ import annotations

import copy
from collections.abc import Iterator
from typing import Any

import pytest

from lizyml.core.types.search_dim import CategoricalDim, FloatDim
from lizyml.tuning import lineage as lineage_module
from lizyml.tuning.lineage import (
    LineageCodecError,
    Route,
    classify_study,
    decode_round,
    end_key,
)
from tests.test_tuning._lineage_fixtures import (
    LR_BOUNDED,
    FakeTrial,
    attrs_of,
    make_trials,
    stored_end,
    stored_round,
    stored_study,
    two_round_attrs,
)
from tests.test_tuning._unreadable_helpers import (
    LONG,
    OVER_DEFAULT,
    assert_lineage_reads,
    digit_limit,
)

STUDY = "lizyml:study"
ROUND = "lizyml:round:1"
FF = FloatDim("feature_fraction", 0.5, 1.0, step=0.1)
BAGGING = CategoricalDim("bagging_fraction", (0.5, 0.75))
ROUTES = tuple(
    Route(name, name, "model")
    for name in ("learning_rate", "feature_fraction", "bagging_fraction")
)


class _Unprintable(Exception):
    """An ``Exception`` no list of types would name, whose text raises."""

    def __str__(self) -> str:
        raise AssertionError("the text of the exception was read")

    __repr__ = __str__


def _stepped_attrs() -> dict[str, Any]:
    """One closed round whose space holds a plain, a stepped and a choice dim."""
    record = stored_round(
        1, 0, effective=(LR_BOUNDED, FF, BAGGING), routes_added=ROUTES
    )
    return attrs_of(stored_study(), (record,), {1: stored_end()})


def _row(number: int, **params: Any) -> FakeTrial:
    return FakeTrial(number=number, params=params)


# ---------------------------------------------------------------------------
# Criterion 7: the guard around one record
# ---------------------------------------------------------------------------

DECODERS = {
    "decode_study": (STUDY, "unreadable"),
    "decode_round": (ROUND, "inconsistent"),
    "decode_round_end": (end_key(1), "inconsistent"),
}


def _raiser(exc: BaseException) -> Any:
    def decoder(payload: Any) -> Any:
        raise exc

    return decoder


@pytest.mark.parametrize("name", DECODERS)
def test_any_exception_of_a_decoder_is_the_records_state(
    name: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    key, state = DECODERS[name]
    monkeypatch.setattr(lineage_module, name, _raiser(_Unprintable()))
    lineage = classify_study(two_round_attrs(), make_trials(6))
    assert lineage.state == state and lineage.reason is not None
    assert lineage.reason.startswith(f"{key}: ")
    assert "_Unprintable" in lineage.reason


@pytest.mark.parametrize("name", DECODERS)
def test_a_decoders_memory_error_is_not_converted(
    name: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(lineage_module, name, _raiser(MemoryError()))
    with pytest.raises(MemoryError):
        classify_study(two_round_attrs(), make_trials(6))


@pytest.mark.parametrize("name", DECODERS)
def test_control_a_codec_refusal_keeps_its_text(
    name: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    key, state = DECODERS[name]
    monkeypatch.setattr(lineage_module, name, _raiser(LineageCodecError("as is")))
    lineage = classify_study(two_round_attrs(), make_trials(6))
    prefix = "" if name == "decode_study" else f"{key}: "
    assert (lineage.state, lineage.reason) == (state, f"{prefix}as is")


def test_a_deeply_nested_record_is_inconsistent() -> None:
    nested: list[Any] = []
    for _ in range(100_000):
        nested = [nested]
    attrs = {**two_round_attrs(), ROUND: {"declaration": nested}}
    lineage = classify_study(attrs, make_trials(6))
    assert lineage.state == "inconsistent"
    assert lineage.reason is not None and "RecursionError" in lineage.reason


def test_an_error_outside_the_guard_is_not_converted(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Only the reading of one record or one row is guarded (control)."""

    def broken(*args: Any) -> Any:
        raise RuntimeError("a defect of the structure check")

    monkeypatch.setattr(lineage_module, "_structure_problem", broken)
    with pytest.raises(RuntimeError):
        classify_study(two_round_attrs(), make_trials(6))


def test_the_round_decoder_refuses_a_timeout_no_float_holds() -> None:
    record = two_round_attrs()[ROUND]
    record["budget"]["timeout"] = ["int", 10**400]
    with pytest.raises(LineageCodecError, match="timeout"):
        decode_round(record)
    record["budget"]["timeout"] = ["int", 10**300]
    assert decode_round(record).timeout == 10**300


# ---------------------------------------------------------------------------
# Policy 3: the reading of one row, and the order of the checks
# ---------------------------------------------------------------------------


def test_any_exception_of_a_rows_reading_is_inconsistent(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def unread(params: Any, dims: Any) -> Any:
        raise _Unprintable

    monkeypatch.setattr(lineage_module, "recorded_params", unread, raising=False)
    lineage = classify_study(two_round_attrs(), make_trials(6))
    assert lineage.state == "inconsistent" and lineage.reason is not None
    assert "trial 0 " in lineage.reason and "round 1" in lineage.reason
    assert "_Unprintable" in lineage.reason


def test_a_memory_error_of_a_rows_reading_is_not_converted(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def exhausted(params: Any, dims: Any) -> Any:
        raise MemoryError

    monkeypatch.setattr(lineage_module, "recorded_params", exhausted, raising=False)
    with pytest.raises(MemoryError):
        classify_study(two_round_attrs(), make_trials(6))


@pytest.mark.parametrize("backwards", [False, True], ids=["given", "reversed"])
@pytest.mark.parametrize(
    ("low", "high", "expected"),
    [("bad", LONG, "ValueError"), (LONG, "bad", "<int of")],
    ids=["value_then_int", "int_then_value"],
)
def test_the_lowest_unreadable_row_decides(
    low: Any, high: Any, expected: str, backwards: bool
) -> None:
    rows = [_row(0), _row(1, feature_fraction=low), _row(2, feature_fraction=high)]
    lineage = classify_study(_stepped_attrs(), rows[::-1] if backwards else rows)
    assert lineage.state == "inconsistent" and lineage.reason is not None
    assert "trial 1 " in lineage.reason and expected in lineage.reason
    assert "bad" not in lineage.reason


def test_a_long_int_is_judged_before_the_same_rows_reading() -> None:
    rows = [_row(0, feature_fraction="bad", bagging_fraction=LONG)]
    reason = classify_study(_stepped_attrs(), rows).reason
    assert reason is not None
    assert "bagging_fraction" in reason and "<int of" in reason


@pytest.mark.parametrize(
    ("rows", "expected"),
    [
        # 1 before 2: the round starts need no name.
        ([FakeTrial(0, params={7: 1})], "last round starts at trial 3"),
        # 2 before 3: any row's non-str name before another row's unknown name.
        (
            [_row(0, unrouted=1), *make_trials(4)[1:], FakeTrial(4, params={7: 1})],
            "trial 4 ",
        ),
        # 3 before 4: an unknown name before a lower row's long int.
        (
            [_row(0, learning_rate=LONG), *make_trials(4)[1:], _row(4, unrouted=1)],
            "trial parameters with no route: ['unrouted']",
        ),
    ],
    ids=["starts", "non_str_name", "unknown_name"],
)
def test_the_checks_run_in_the_order_of_the_table(
    rows: list[FakeTrial], expected: str
) -> None:
    lineage = classify_study(two_round_attrs(), rows)
    assert lineage.state == "inconsistent" and lineage.reason is not None
    assert lineage.reason.startswith(expected)


@pytest.mark.parametrize("value", [LONG, -LONG], ids=["positive", "negative"])
def test_the_bound_counts_the_digits_of_the_absolute_value(value: int) -> None:
    attrs = _stepped_attrs()
    refused = classify_study(attrs, [_row(0, learning_rate=value)])
    assert refused.state == "inconsistent"
    nearer = value - 1 if value > 0 else value + 1
    assert classify_study(attrs, [_row(0, learning_rate=nearer)]).state == "completed"


# ---------------------------------------------------------------------------
# INV-1 and INV-2 over plain content at every position
# ---------------------------------------------------------------------------


def _cycle() -> list[Any]:
    loop: list[Any] = []
    loop.append(loop)
    return loop


PLAIN: tuple[Any, ...] = (
    None,
    True,
    0,
    -1,
    7,
    LONG,
    -OVER_DEFAULT,
    10**400,
    0.0,
    -0.1,
    1e308,
    float("nan"),
    float("inf"),
    "",
    "bad",
    "\ud800",
    [],
    ["int", 10**400],
    ["int", LONG],
    ["float", 0.0],
    ["float", -1e308],
    {},
    {0: 1, "x": 2},
    {LONG: 1},
    (1, [2]),
    _cycle(),
)


def _paths(value: Any, at: tuple[Any, ...] = ()) -> Iterator[tuple[Any, ...]]:
    """Every position inside *value*, itself included."""
    yield at
    if isinstance(value, dict):
        for key, item in value.items():
            yield from _paths(item, (*at, key))
    elif isinstance(value, list):
        for index, item in enumerate(value):
            yield from _paths(item, (*at, index))


def _replaced(record: Any, path: tuple[Any, ...], value: Any) -> Any:
    if not path:
        return value
    out = copy.deepcopy(record)
    inner = out
    for part in path[:-1]:
        inner = inner[part]
    inner[path[-1]] = value
    return out


@pytest.mark.parametrize("limit", [4300, 640])
@pytest.mark.parametrize("key", [STUDY, ROUND, end_key(1)])
def test_plain_content_anywhere_in_a_record_gives_a_lineage(
    key: str, limit: int
) -> None:
    attrs = _stepped_attrs()
    trials = [_row(0, learning_rate=0.1, feature_fraction=0.6), _row(1)]
    assert assert_lineage_reads(attrs, trials).state == "completed"
    states = set()
    with digit_limit(limit):
        for path in _paths(attrs[key]):
            for value in PLAIN:
                changed = {**attrs, key: _replaced(attrs[key], path, value)}
                states.add(assert_lineage_reads(changed, trials).state)
    assert ("unreadable" if key == STUDY else "inconsistent") in states


@pytest.mark.parametrize("limit", [4300, 640])
def test_plain_names_and_values_of_a_row_give_a_lineage(limit: int) -> None:
    attrs = _stepped_attrs()
    names: list[Any] = [
        *("learning_rate", "feature_fraction", "bagging_fraction", "unrouted"),
        *("\ud800", None, 7, 1.5, True, LONG, OVER_DEFAULT, (1, "a")),
    ]
    states = set()
    with digit_limit(limit):
        for name in names:
            for value in PLAIN:
                for extra in ({}, {"learning_rate": 0.1}, {8: 1}):
                    rows = [_row(0), FakeTrial(1, params={name: value, **extra})]
                    states.add(assert_lineage_reads(attrs, rows).state)
    assert states == {"completed", "inconsistent"}


@pytest.mark.parametrize("limit", [4300, 640])
def test_plain_attribute_names_give_a_lineage(limit: int) -> None:
    names: tuple[Any, ...] = (
        *(7, None, 1.5, True, LONG, OVER_DEFAULT, (1, "a"), "other", "\ud800"),
        *(f"lizyml:round:{'1' * n}{end}" for n in (640, 641, 5000) for end in "x "),
        *("lizyml:round:" + "1" * n for n in (1, 640, 641, 5000)),
        *("lizyml:round:" + "1" * n + ":end" for n in (1, 640, 641, 5000)),
    )
    with digit_limit(limit):
        for name in names:
            for value in PLAIN:
                attrs = {**_stepped_attrs(), name: value}
                state = assert_lineage_reads(attrs, [_row(0)]).state
                if not str.startswith(str(type(name) is str and name), "lizyml:"):
                    assert state == "completed"
                else:
                    assert state == "inconsistent"
