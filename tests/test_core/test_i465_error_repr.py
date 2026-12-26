"""Regression tests for unprintable LizyMLError context and cause (#465)."""

from __future__ import annotations

import sys
from collections.abc import Iterator
from typing import Any

import pytest

from lizyml import Model
from lizyml.config.loader import load_config
from lizyml.core.exceptions import ErrorCode, LizyMLError
from tests._helpers import make_binary_df, make_config

BIG = 10**5000
HAS_DIGIT_LIMIT = hasattr(sys, "get_int_max_str_digits")
requires_digit_limit = pytest.mark.skipif(
    not HAS_DIGIT_LIMIT, reason="this Python has no integer string digit limit"
)


@pytest.fixture(autouse=True)
def digit_limit() -> Iterator[None]:
    if not HAS_DIGIT_LIMIT:
        yield
        return
    previous = sys.get_int_max_str_digits()
    sys.set_int_max_str_digits(4300)
    try:
        yield
    finally:
        sys.set_int_max_str_digits(previous)


class RuntimeRepr:
    def __repr__(self) -> str:
        raise RuntimeError("repr failed")


class InvalidRepr:
    def __repr__(self) -> Any:
        return 1


class RecursiveRepr:
    def __repr__(self) -> str:
        raise RecursionError("repr recursed")


class InterruptedRepr:
    def __repr__(self) -> str:
        raise KeyboardInterrupt


@pytest.mark.parametrize(
    ("context", "expected"),
    [
        pytest.param(
            {"a": 1, "v": BIG},
            "{'a': 1, 'v': <unprintable int>}",
            marks=requires_digit_limit,
        ),
        pytest.param(
            {"a": 1, "v": [{"k": BIG}]},
            "{'a': 1, 'v': <unprintable list>}",
            marks=requires_digit_limit,
        ),
        pytest.param({BIG: 1}, "{<unprintable int>: 1}", marks=requires_digit_limit),
        ({"v": RuntimeRepr()}, "{'v': <unprintable RuntimeRepr>}"),
        ({"v": InvalidRepr()}, "{'v': <unprintable InvalidRepr>}"),
        ({"v": RecursiveRepr()}, "{'v': <unprintable RecursiveRepr>}"),
    ],
    ids=["E1", "E2", "E3", "E5-runtime", "E5-invalid", "E6"],
)
def test_unprintable_context(context: dict[Any, Any], expected: str) -> None:
    err = LizyMLError(ErrorCode.CONFIG_INVALID, "bad", context=context)
    assert repr(err) == (
        "LizyMLError(code=<ErrorCode.CONFIG_INVALID: 'CONFIG_INVALID'>, "
        f"user_message='bad', context={expected})"
    )


@requires_digit_limit
def test_e4_unprintable_cause() -> None:
    err = LizyMLError(ErrorCode.CONFIG_INVALID, "bad", cause=ValueError(BIG))
    assert repr(err) == (
        "LizyMLError(code=<ErrorCode.CONFIG_INVALID: 'CONFIG_INVALID'>, "
        "user_message='bad', cause=<unprintable ValueError>)"
    )


def test_e7_keyboard_interrupt_propagates() -> None:
    err = LizyMLError(ErrorCode.CONFIG_INVALID, "bad", context={"v": InterruptedRepr()})
    with pytest.raises(KeyboardInterrupt):
        repr(err)


@pytest.mark.parametrize(
    ("kwargs", "expected"),
    [
        (
            {},
            "LizyMLError(code=<ErrorCode.CONFIG_INVALID: 'CONFIG_INVALID'>, "
            "user_message='bad')",
        ),
        (
            {"context": {"a": 1, "b": "two", "c": None, "d": {"x": True}, "e": {}}},
            "LizyMLError(code=<ErrorCode.CONFIG_INVALID: 'CONFIG_INVALID'>, "
            "user_message='bad', context={'a': 1, 'b': 'two', 'c': None, "
            "'d': {'x': True}, 'e': {}})",
        ),
        (
            {"context": {}},
            "LizyMLError(code=<ErrorCode.CONFIG_INVALID: 'CONFIG_INVALID'>, "
            "user_message='bad')",
        ),
        (
            {"debug_message": "detail"},
            "LizyMLError(code=<ErrorCode.CONFIG_INVALID: 'CONFIG_INVALID'>, "
            "user_message='bad', debug_message='detail')",
        ),
        (
            {"cause": ValueError("root")},
            "LizyMLError(code=<ErrorCode.CONFIG_INVALID: 'CONFIG_INVALID'>, "
            "user_message='bad', cause=ValueError('root'))",
        ),
        (
            {
                "context": {"a": 1, "b": "two", "c": None, "d": {"x": True}, "e": {}},
                "debug_message": "detail",
                "cause": ValueError("root"),
            },
            "LizyMLError(code=<ErrorCode.CONFIG_INVALID: 'CONFIG_INVALID'>, "
            "user_message='bad', debug_message='detail', context={'a': 1, "
            "'b': 'two', 'c': None, 'd': {'x': True}, 'e': {}}, "
            "cause=ValueError('root'))",
        ),
    ],
    ids=["minimal", "context", "empty-context", "debug", "cause", "all"],
)
def test_e8_printable_repr_unchanged(kwargs: dict[str, Any], expected: str) -> None:
    err = LizyMLError(ErrorCode.CONFIG_INVALID, "bad", **kwargs)
    assert repr(err) == expected


@requires_digit_limit
def test_e9_invalid_target() -> None:
    cfg = make_config("binary")
    cfg["data"]["target"] = BIG
    with pytest.raises(LizyMLError) as caught:
        load_config(cfg)
    assert caught.value.code is ErrorCode.CONFIG_INVALID
    assert "CONFIG_INVALID" in repr(caught.value)


@requires_digit_limit
def test_e9_invalid_exclude() -> None:
    cfg = make_config("binary")
    cfg["features"] = {"exclude": [BIG]}
    with pytest.raises(LizyMLError) as caught:
        load_config(cfg)
    assert caught.value.code is ErrorCode.CONFIG_INVALID
    assert "CONFIG_INVALID" in repr(caught.value)


@requires_digit_limit
def test_e9_invalid_metric_parameter() -> None:
    cfg = make_config(
        "binary",
        n_estimators=3,
        n_splits=2,
        split_method="stratified_kfold",
        num_threads=2,
    )
    model = Model(cfg)
    model.fit(make_binary_df(n=100))
    with pytest.raises(LizyMLError) as caught:
        model.evaluate([{"precision_at_k": {"k": BIG}}])
    assert caught.value.code is ErrorCode.CONFIG_INVALID
    assert "CONFIG_INVALID" in repr(caught.value)


class NamePropertyMeta(type):
    @property
    def __name__(self) -> str:
        raise RuntimeError("name unavailable")


class NameAccessMeta(type):
    def __getattribute__(self, name: str) -> Any:
        if name == "__name__":
            raise RuntimeError("name unavailable")
        return super().__getattribute__(name)


@pytest.mark.parametrize("meta", [NamePropertyMeta, NameAccessMeta], ids=["E10", "E11"])
def test_unprintable_name(meta: type) -> None:
    class BadName(str, metaclass=meta):
        def __repr__(self) -> str:
            raise RuntimeError("repr unavailable")

    err = LizyMLError(
        ErrorCode.UNSUPPORTED_METRIC,
        "bad",
        context={"metric": BadName("unknown_metric")},
    )
    try:
        actual = repr(err)
    except RuntimeError as exc:
        # Pytest's traceback formatter also reads the offending class name.
        pytest.fail(f"RuntimeError: {exc}", pytrace=False)
    assert actual == (
        "LizyMLError(code=<ErrorCode.UNSUPPORTED_METRIC: 'UNSUPPORTED_METRIC'>, "
        "user_message='bad', context={'metric': <unprintable BadName>})"
    )


def test_e12_repr_str_subclass() -> None:
    class UnformattableStr(str):
        def __format__(self, format_spec: str) -> str:
            raise RuntimeError("format unavailable")

    class SubclassRepr:
        def __repr__(self) -> str:
            return UnformattableStr("plain text")

    err = LizyMLError(
        ErrorCode.CONFIG_INVALID,
        "bad",
        context={"v": RuntimeRepr(), "w": SubclassRepr()},
    )
    assert repr(err) == (
        "LizyMLError(code=<ErrorCode.CONFIG_INVALID: 'CONFIG_INVALID'>, "
        "user_message='bad', context={'v': <unprintable RuntimeRepr>, 'w': plain text})"
    )


def test_e14_unformattable_class_name() -> None:
    class NameText(str):
        def __format__(self, format_spec: str) -> str:
            raise RuntimeError("class name cannot be formatted")

    def failing_repr(self: str) -> str:
        raise RuntimeError("repr unavailable")

    BadMetric = type(NameText("BadMetric"), (str,), {"__repr__": failing_repr})
    err = LizyMLError(
        ErrorCode.UNSUPPORTED_METRIC,
        "bad",
        context={"metric": BadMetric("unknown_metric")},
    )
    try:
        actual = repr(err)
    except RuntimeError as exc:
        # Pytest's traceback formatter also reads the offending class name.
        pytest.fail(f"RuntimeError: {exc}", pytrace=False)
    assert actual == (
        "LizyMLError(code=<ErrorCode.UNSUPPORTED_METRIC: 'UNSUPPORTED_METRIC'>, "
        "user_message='bad', context={'metric': <unprintable BadMetric>})"
    )


def test_e15_printable_cause_format() -> None:
    class FormattedText(str):
        def __format__(self, format_spec: str) -> str:
            return "displayed cause"

    class Cause(RecursionError):
        def __repr__(self) -> str:
            return FormattedText("raw cause")

    class BadConfig(dict[str, Any]):
        def get(self, *args: Any, **kwargs: Any) -> Any:
            raise Cause("recursed")

    with pytest.raises(LizyMLError) as caught:
        load_config(BadConfig())
    assert repr(caught.value) == (
        "LizyMLError(code=<ErrorCode.CONFIG_INVALID: 'CONFIG_INVALID'>, "
        "user_message='Config is nested too deeply.', debug_message='recursed', "
        "cause=displayed cause)"
    )


def test_e16_unformattable_cause() -> None:
    class UnformattableText(str):
        def __format__(self, format_spec: str) -> str:
            raise RuntimeError("format unavailable")

    class Cause(RecursionError):
        def __repr__(self) -> str:
            return UnformattableText("plain cause")

    err = LizyMLError(ErrorCode.CONFIG_INVALID, "bad", cause=Cause())
    try:
        actual = repr(err)
    except RuntimeError as exc:
        pytest.fail(f"RuntimeError: {exc}", pytrace=False)
    assert actual == (
        "LizyMLError(code=<ErrorCode.CONFIG_INVALID: 'CONFIG_INVALID'>, "
        "user_message='bad', cause=plain cause)"
    )


def test_e17_unreadable_cause_truth() -> None:
    class Cause(RecursionError):
        def __bool__(self) -> bool:
            raise RuntimeError("truth unavailable")

    class BadConfig(dict[str, Any]):
        def get(self, *args: Any, **kwargs: Any) -> Any:
            raise Cause("recursed")

    with pytest.raises(LizyMLError) as caught:
        load_config(BadConfig())
    try:
        actual = repr(caught.value)
    except RuntimeError as exc:
        pytest.fail(f"RuntimeError: {exc}", pytrace=False)
    assert actual == (
        "LizyMLError(code=<ErrorCode.CONFIG_INVALID: 'CONFIG_INVALID'>, "
        "user_message='Config is nested too deeply.', debug_message='recursed', "
        "cause=Cause('recursed'))"
    )


def test_e18_false_cause() -> None:
    class Cause(RecursionError):
        def __bool__(self) -> bool:
            return False

    err = LizyMLError(ErrorCode.CONFIG_INVALID, "bad", cause=Cause("recursed"))
    assert repr(err) == (
        "LizyMLError(code=<ErrorCode.CONFIG_INVALID: 'CONFIG_INVALID'>, "
        "user_message='bad')"
    )
