"""H-0155: calibration seed coercion, refusal and existing fit behavior."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest

from lizyml import Model
from lizyml.core.exceptions import ErrorCode, LizyMLError
from tests.test_core.test_h0155_seed_range import (
    CALIBRATION,
    HUGE,
    assert_seed_error,
    seed_config,
    seed_frame,
)
from tests.test_tuning.test_h0153_int_digit_bound import digit_limit as digit_limit


def calibration_config(value: Any, *, method: str = "isotonic") -> dict[str, Any]:
    cfg = seed_config()
    cfg["calibration"]["method"] = method
    if method != "isotonic":
        cfg["calibration"]["params"].clear()
    cfg["calibration"]["params"]["seed"] = value
    return cfg


@pytest.mark.parametrize(
    "value",
    [
        pytest.param(-1.0, id="negative-float"),
        pytest.param("-7", id="negative-string"),
        pytest.param(None, id="none"),
        pytest.param("x", id="invalid-string"),
        pytest.param(float("inf"), id="infinity"),
        pytest.param(float("nan"), id="nan"),
        pytest.param(np.int64(-1), id="negative-numpy"),
        pytest.param(b"7", id="bytes"),
        pytest.param([7], id="list"),
    ],
)
def test_5_refuses_invalid_calibration_values(value: Any, tmp_path: Path) -> None:
    model = Model(calibration_config(value), output_dir=tmp_path / "runs")
    with pytest.raises(LizyMLError) as caught:
        model.fit(data=seed_frame())
    assert_seed_error(caught.value, CALIBRATION, value)
    assert list(tmp_path.iterdir()) == []


def test_5_refuses_a_cyclic_mapping(tmp_path: Path) -> None:
    cycle: dict[str, Any] = {}
    cycle["again"] = cycle
    model = Model(calibration_config(cycle), output_dir=tmp_path / "runs")
    with pytest.raises(LizyMLError) as caught:
        model.fit(data=seed_frame())
    assert_seed_error(caught.value, CALIBRATION, cycle)
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize(
    "value",
    [
        pytest.param(HUGE, id="huge-int"),
        pytest.param("0" * 640 + "7", id="long-string"),
        pytest.param(Path("0" * 640 + "7"), id="long-path"),
    ],
)
def test_5_refuses_long_values_at_each_digit_limit(
    value: Any, digit_limit: int, tmp_path: Path
) -> None:
    model = Model(calibration_config(value), output_dir=tmp_path / "runs")
    with pytest.raises(LizyMLError) as caught:
        model.fit(data=seed_frame())
    assert_seed_error(caught.value, CALIBRATION, value)
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("value", ["x", b"7"])
def test_5_estimate_memory_refuses_invalid_calibration_values(value: Any) -> None:
    with pytest.raises(LizyMLError) as caught:
        Model(calibration_config(value)).estimate_memory(data=seed_frame())
    assert_seed_error(caught.value, CALIBRATION, value)


def test_5_fit_refuses_seed_even_when_isotonic_skips_its_split(tmp_path: Path) -> None:
    model = Model(calibration_config(-1), output_dir=tmp_path / "runs")
    with pytest.raises(LizyMLError) as caught:
        model.fit(data=seed_frame().iloc[:18])
    assert_seed_error(caught.value, CALIBRATION, -1)
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize(
    "value,converted",
    [
        pytest.param(1.5, 1, id="float"),
        pytest.param("7", 7, id="string"),
        pytest.param(True, 1, id="bool"),
        pytest.param(-0.5, 0, id="negative-fraction"),
        pytest.param(np.int64(7), 7, id="numpy"),
        pytest.param(Path("7"), 7, id="path"),
    ],
)
def test_6_control_calibration_still_accepts_coercible_values(
    value: Any, converted: int
) -> None:
    data = seed_frame()
    actual = Model(calibration_config(value))
    expected = Model(calibration_config(converted))
    actual.fit(data=data)
    expected.fit(data=data)
    assert actual.evaluate() == expected.evaluate()
    np.testing.assert_array_equal(
        actual.predict(data).pred, expected.predict(data).pred
    )


def test_6_control_platt_keeps_its_own_seed_refusal(tmp_path: Path) -> None:
    model = Model(calibration_config(-1, method="platt"), output_dir=tmp_path)
    with pytest.raises(LizyMLError) as caught:
        model.fit(data=seed_frame())
    assert caught.value.code is ErrorCode.CONFIG_INVALID
    assert caught.value.context == {
        "surface": "calibration.params",
        "calibrator": "platt",
        "parameter": "seed",
    }
    assert len(list(tmp_path.iterdir())) == 1


def test_6_control_fit_keeps_the_existing_duplicate_refusal(tmp_path: Path) -> None:
    cfg = calibration_config(7)
    cfg["calibration"]["params"]["random_seed"] = 8
    with pytest.raises(LizyMLError) as caught:
        Model(cfg, output_dir=tmp_path).fit(data=seed_frame())
    assert caught.value.code is ErrorCode.CONFIG_INVALID
    assert caught.value.context == {
        "conflicts": [
            {
                "surface": "calibration.params",
                "parameter": "seed",
                "spellings": ["random_seed", "seed"],
            }
        ],
    }
    assert len(list(tmp_path.iterdir())) == 1


def test_6_fit_refuses_an_invalid_second_spelling_before_creating_a_run(
    tmp_path: Path,
) -> None:
    cfg = calibration_config(7)
    cfg["calibration"]["params"]["random_seed"] = -1
    with pytest.raises(LizyMLError) as caught:
        Model(cfg, output_dir=tmp_path / "runs").fit(data=seed_frame())
    assert_seed_error(caught.value, CALIBRATION, -1)
    assert list(tmp_path.iterdir()) == []
