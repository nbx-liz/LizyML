"""Facade dispatch from a model config to its estimator provider."""

from __future__ import annotations

from typing import Any


def get_provider(model_cfg: Any) -> Any:
    """Return the EstimatorProvider for the given model config.

    Dispatches on ``model_cfg.name`` to import the provider lazily.
    New algorithms only need to add an ``elif`` branch here.

    Args:
        model_cfg: A pydantic model config (e.g. ``LGBMConfig``).

    Returns:
        An ``EstimatorProvider`` instance.

    Raises:
        LizyMLError with CONFIG_INVALID for unknown model names.
    """
    from lizyml.core.exceptions import ErrorCode, LizyMLError

    name: str = getattr(model_cfg, "name", "")
    if name == "lgbm":
        from lizyml.estimators.lgbm.provider import LGBMProvider

        return LGBMProvider()

    raise LizyMLError(
        code=ErrorCode.CONFIG_INVALID,
        user_message=f"Unknown model name '{name}'. Supported: lgbm",
        context={"model_name": name},
    )
