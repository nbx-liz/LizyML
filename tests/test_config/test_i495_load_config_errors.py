"""Regression coverage for load_config error handling (#495)."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import MappingProxyType

import pytest
import yaml
from pydantic import ValidationError

from lizyml import Model
from lizyml.config.loader import load_config
from lizyml.core.exceptions import ErrorCode, LizyMLError


def _config(model: dict) -> dict:
    return {
        "config_version": 1,
        "task": "regression",
        "data": {"target": "y"},
        "model": model,
    }


def _assert_file_error(
    error: LizyMLError, path: Path, cause: type[Exception] | None
) -> None:
    assert error.code == ErrorCode.CONFIG_INVALID
    assert error.context == {"config_path": str(path)}
    if cause is None:
        assert error.cause is None
    else:
        assert isinstance(error.cause, cause)
        assert error.__cause__ is error.cause


def _assert_validation_error(error: LizyMLError) -> None:
    assert error.code == ErrorCode.CONFIG_INVALID
    assert error.context["validation_errors"]
    assert isinstance(error.cause, ValidationError)
    assert error.__cause__ is error.cause


@pytest.mark.parametrize(
    ("suffix", "content"),
    [
        pytest.param(".json", b"\xff", id="json-invalid-utf8"),
        pytest.param(".yaml", b"\xff", id="yaml-invalid-utf8"),
        pytest.param(".json", "{}".encode("utf-16"), id="json-utf16"),
    ],
)
def test_o1_bad_encoding(tmp_path, suffix, content):
    path = tmp_path / f"config{suffix}"
    path.write_bytes(content)
    with pytest.raises(LizyMLError) as exc:
        load_config(path)
    _assert_file_error(exc.value, path, UnicodeDecodeError)


def test_o2_null_byte_path(tmp_path):
    path = tmp_path / "a\0b.json"
    with pytest.raises(LizyMLError) as exc:
        load_config(str(path))
    _assert_file_error(exc.value, path, ValueError)


def test_o3_surrogate_path(tmp_path):
    path = tmp_path / "\ud800.json"
    with pytest.raises(LizyMLError) as exc:
        load_config(str(path))
    assert exc.value.code == ErrorCode.CONFIG_INVALID
    assert exc.value.context == {"config_path": str(path)}


def test_o4_invalid_yaml_date(tmp_path):
    path = tmp_path / "config.yaml"
    path.write_text("x: 2024-13-45", encoding="utf-8")
    with pytest.raises(LizyMLError) as exc:
        load_config(path)
    _assert_file_error(exc.value, path, ValueError)


@pytest.mark.parametrize(
    ("scalar", "cause"),
    [
        ("!!int ''", IndexError),
        ("!!int abc", ValueError),
        ("!!float abc", ValueError),
        ("!!bool abc", KeyError),
        ("!!timestamp abc", AttributeError),
    ],
)
def test_o5_invalid_yaml_scalar(tmp_path, scalar, cause):
    path = tmp_path / "config.yaml"
    path.write_text(f"x: {scalar}", encoding="utf-8")
    with pytest.raises(LizyMLError) as exc:
        load_config(path)
    _assert_file_error(exc.value, path, cause)


@pytest.fixture
def default_digit_limit():
    previous = sys.get_int_max_str_digits()
    sys.set_int_max_str_digits(4300)
    try:
        yield
    finally:
        sys.set_int_max_str_digits(previous)


@pytest.mark.parametrize("suffix", [".json", ".yaml"])
def test_o6_long_integer(tmp_path, suffix, default_digit_limit):
    path = tmp_path / f"config{suffix}"
    digits = "1" * 5001
    content = '{"x": ' + digits + "}" if suffix == ".json" else f"x: {digits}"
    path.write_text(content, encoding="utf-8")
    with pytest.raises(LizyMLError) as exc:
        load_config(path)
    _assert_file_error(exc.value, path, ValueError)


@pytest.mark.parametrize(("suffix", "depth"), [(".json", 100_000), (".yaml", 3000)])
def test_o7_deeply_nested_file(tmp_path, suffix, depth):
    path = tmp_path / f"config{suffix}"
    path.write_text('{"x": ' + "[" * depth + "0" + "]" * depth + "}", encoding="utf-8")
    with pytest.raises(LizyMLError) as exc:
        load_config(path)
    _assert_file_error(exc.value, path, RecursionError)


def test_o8_deeply_nested_json_model_params(tmp_path):
    path = tmp_path / "config.json"
    content = json.dumps(_config({"name": "lgbm", "params": {"x": None}}))
    path.write_text(
        content.replace("null", "[" * 2000 + "0" + "]" * 2000), encoding="utf-8"
    )
    with pytest.raises(LizyMLError) as exc:
        load_config(path)
    _assert_file_error(exc.value, path, RecursionError)


def test_o9_deeply_nested_dict_model_params():
    value = 0
    for _ in range(2000):
        value = [value]
    raw = _config({"name": "lgbm", "params": {"x": value}})
    with pytest.raises(LizyMLError) as exc:
        load_config(raw)
    assert exc.value.code == ErrorCode.CONFIG_INVALID
    assert "config_path" not in exc.value.context
    assert isinstance(exc.value.cause, RecursionError)
    assert exc.value.__cause__ is exc.value.cause


@pytest.mark.parametrize("content", ["[1]", "null", "5", '"x"', "true"])
def test_o10_non_mapping_json(tmp_path, content):
    path = tmp_path / "config.json"
    path.write_text(content, encoding="utf-8")
    with pytest.raises(LizyMLError) as exc:
        load_config(path)
    _assert_file_error(exc.value, path, None)


@pytest.mark.parametrize("name", [[1], {}, set()], ids=["list", "dict", "set"])
def test_o11_invalid_model_name(name):
    with pytest.raises(LizyMLError) as exc:
        load_config(_config({"name": name}))
    _assert_validation_error(exc.value)


def test_o11_invalid_model_name_file(tmp_path):
    path = tmp_path / "config.json"
    path.write_text(json.dumps(_config({"name": [1]})), encoding="utf-8")
    with pytest.raises(LizyMLError) as exc:
        load_config(path)
    _assert_validation_error(exc.value)


@pytest.mark.parametrize("params", [5, [1], None, "ab"])
def test_o12_invalid_nested_params(params):
    raw = _config({"name": "lgbm", "lgbm": {"params": params}})
    with pytest.raises(LizyMLError) as exc:
        load_config(raw)
    _assert_validation_error(exc.value)


def test_o12_invalid_env_params(monkeypatch):
    monkeypatch.setenv("LIZYML__model__lgbm__params", "5")
    with pytest.raises(LizyMLError) as exc:
        load_config(_config({"name": "lgbm"}))
    _assert_validation_error(exc.value)


@pytest.mark.parametrize("params", [5, [1], None, "ab"])
def test_o13_invalid_outer_params(params):
    raw = _config(
        {"name": "lgbm", "params": params, "lgbm": {"params": {"max_bin": 63}}}
    )
    with pytest.raises(LizyMLError) as exc:
        load_config(raw)
    _assert_validation_error(exc.value)


def test_o14_model_non_mapping_file(tmp_path):
    path = tmp_path / "config.json"
    path.write_text("[1]", encoding="utf-8")
    with pytest.raises(LizyMLError) as exc:
        Model(path)
    _assert_file_error(exc.value, path, None)


@pytest.mark.parametrize("source", [None, [1], 5])
def test_o15_invalid_source_type(source):
    with pytest.raises(TypeError):
        load_config(source)


def test_o15_model_invalid_source_type():
    with pytest.raises(TypeError):
        Model(None)


@pytest.mark.parametrize("kind", ["missing", "directory"])
def test_o16_unreadable_file(tmp_path, kind):
    path = tmp_path / "config.json"
    if kind == "directory":
        path.mkdir()
    with pytest.raises(LizyMLError) as exc:
        load_config(path)
    _assert_file_error(exc.value, path, OSError)
    assert exc.value.user_message == f"Cannot read config file: {path}"


def test_o16_unknown_extension(tmp_path):
    path = tmp_path / "config.txt"
    path.write_text("{}", encoding="utf-8")
    with pytest.raises(LizyMLError) as exc:
        load_config(path)
    _assert_file_error(exc.value, path, None)
    assert exc.value.user_message == f"Unsupported config file format '.txt': {path}"


@pytest.mark.parametrize("content", ["", "- 1"])
def test_o16_non_mapping_yaml(tmp_path, content):
    path = tmp_path / "config.yaml"
    path.write_text(content, encoding="utf-8")
    with pytest.raises(LizyMLError) as exc:
        load_config(path)
    _assert_file_error(exc.value, path, None)
    assert exc.value.user_message == (
        f"YAML file must contain a mapping at the top level: {path}"
    )


@pytest.mark.parametrize(
    ("suffix", "cause"), [(".json", json.JSONDecodeError), (".yaml", yaml.YAMLError)]
)
def test_o16_invalid_syntax(tmp_path, suffix, cause):
    path = tmp_path / f"config{suffix}"
    path.write_text("{", encoding="utf-8")
    with pytest.raises(LizyMLError) as exc:
        load_config(path)
    _assert_file_error(exc.value, path, cause)
    assert exc.value.user_message == f"Failed to parse config file: {path}"


@pytest.mark.parametrize("variant", ["dict", "env", "outer-proxy", "inner-proxy"])
def test_o17_valid_merge(monkeypatch, variant):
    outer_params = {"max_bin": 63}
    inner_params = {"num_leaves": 7}
    model = {"name": "lgbm", "params": outer_params}
    if variant == "env":
        monkeypatch.setenv("LIZYML__model__lgbm__params__num_leaves", "7")
    else:
        if variant == "outer-proxy":
            model["params"] = MappingProxyType(outer_params)
        if variant == "inner-proxy":
            inner_params = MappingProxyType(inner_params)
        model["lgbm"] = {"params": inner_params}
    config = load_config(_config(model))
    assert config.model.params == {"max_bin": 63, "num_leaves": 7}


def test_r1_model_name_override_after_merge(tmp_path, monkeypatch):
    path = tmp_path / "config.yaml"
    path.write_text(
        "config_version: 1\n"
        "task: regression\n"
        "data: {target: y}\n"
        "model: {name: 7, 7: {params: {max_bin: 63}}}\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("LIZYML__MODEL__NAME", "lgbm")
    config = load_config(path)
    assert config.model.params == {"max_bin": 63}
