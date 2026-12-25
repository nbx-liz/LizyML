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


@pytest.fixture(autouse=True)
def digit_limit() -> Iterator[None]:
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
        ({"a": 1, "v": BIG}, "{'a': 1, 'v': <unprintable int>}"),
        ({"a": 1, "v": [{"k": BIG}]}, "{'a': 1, 'v': <unprintable list>}"),
        ({BIG: 1}, "{<unprintable int>: 1}"),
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


def test_e9_invalid_target() -> None:
    cfg = make_config("binary")
    cfg["data"]["target"] = BIG
    with pytest.raises(LizyMLError) as caught:
        load_config(cfg)
    assert caught.value.code is ErrorCode.CONFIG_INVALID
    assert "CONFIG_INVALID" in repr(caught.value)


def test_e9_invalid_exclude() -> None:
    cfg = make_config("binary")
    cfg["features"] = {"exclude": [BIG]}
    with pytest.raises(LizyMLError) as caught:
        load_config(cfg)
    assert caught.value.code is ErrorCode.CONFIG_INVALID
    assert "CONFIG_INVALID" in repr(caught.value)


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
