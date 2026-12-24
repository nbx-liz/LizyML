"""Validate seed ranges at the Model training and estimation entry points."""

from __future__ import annotations

from typing import Any

from lizyml.config import schema
from lizyml.core.exceptions import ErrorCode, LizyMLError
from lizyml.core.magnitude import INT_DIGIT_LIMIT
from lizyml.core.param_domain import normalise_value
from lizyml.tuning._value_text import value_text

_MIN_SEED = 0
_MAX_SEED = 2**32 - 1

_ConfigField = tuple[str, tuple[type, ...]]
_CONFIG = (schema.LizyMLConfig,)
_TRAINING = ("training", _CONFIG)

INT_SEED_FIELDS: tuple[tuple[_ConfigField, ...], ...] = (
    (_TRAINING, ("seed", (schema.TrainingConfig,))),
    (
        ("split", _CONFIG),
        (
            "random_state",
            (
                schema.KFoldConfig,
                schema.StratifiedKFoldConfig,
                schema.StratifiedGroupKFoldConfig,
            ),
        ),
    ),
    (
        _TRAINING,
        ("early_stopping", (schema.TrainingConfig,)),
        ("inner_valid", (schema.EarlyStoppingConfig,)),
        (
            "random_state",
            (schema.HoldoutInnerValidConfig, schema.GroupHoldoutInnerValidConfig),
        ),
    ),
)

_CALIBRATION = ("calibration", _CONFIG)
_CALIBRATION_METHOD = ("method", (schema.CalibrationConfig,))
_CALIBRATION_PARAMS = ("params", (schema.CalibrationConfig,))


def _read_field(holder: Any, field: _ConfigField) -> Any:
    name, allowed_types = field
    if not any(type(holder) is kind for kind in allowed_types):
        return None
    fields = object.__getattribute__(holder, "__dict__")
    for key, value in dict.items(fields):
        if type(key) is str and key == name:
            return value
    return None


def _calibration_seed_ok(value: Any) -> bool:
    if not any(type(value) is kind for kind in (int, bool, float, str)):
        try:
            value = normalise_value(value)
        except Exception:  # noqa: BLE001 - unnormalisable seeds are refused.
            return False
    if type(value) is int or type(value) is bool:
        return _MIN_SEED <= value <= _MAX_SEED
    if type(value) is str:
        if len(value) > INT_DIGIT_LIMIT:
            return False
    elif type(value) is not float:
        return False
    try:
        return _MIN_SEED <= int(value) <= _MAX_SEED
    except (ValueError, OverflowError):
        return False


def _refuse(field: str, value: Any) -> None:
    text = value_text(value)
    raise LizyMLError(
        code=ErrorCode.CONFIG_INVALID,
        user_message=f"{field} must be in {_MIN_SEED} .. {_MAX_SEED}. Got {text}.",
        context={
            "reason": "seed_out_of_range",
            "field": field,
            "min": _MIN_SEED,
            "max": _MAX_SEED,
            "value": text,
        },
    )


def refuse_out_of_range_seeds(config: Any) -> None:
    """Refuse the first invalid seed in config field order (H-0155)."""
    for path in INT_SEED_FIELDS:
        value = config
        for field in path:
            value = _read_field(value, field)
        if type(value) is int and not _MIN_SEED <= value <= _MAX_SEED:
            _refuse(".".join(name for name, _ in path), value)

    calibration = _read_field(config, _CALIBRATION)
    method = _read_field(calibration, _CALIBRATION_METHOD)
    if type(method) is not str or method != "isotonic":
        return
    params = _read_field(calibration, _CALIBRATION_PARAMS)
    if type(params) is not dict:
        return

    from lizyml.estimators.lgbm.param_names import LGBM_CANONICAL_NAME

    for name, value in params.items():
        if type(name) is not str:
            continue
        if LGBM_CANONICAL_NAME.get(name, name) == "seed" and not _calibration_seed_ok(
            value
        ):
            _refuse("calibration.params.seed", value)
