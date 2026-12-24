"""The H-0155 rule as the measurements apply it (#464). Not shipped code."""

from __future__ import annotations

from typing import Any

MAX_SEED = 2**32 - 1
MAX_TEXT = 640
TUNE_FAMILY = ("tune", "estimate_tune_memory", "restore_tuning")
ENTRY_POINTS = ("fit", "estimate_memory", *TUNE_FAMILY)


def _plain(value: Any) -> bool:
    """Whether the exact type is one of the table's, compared by identity."""
    return any(type(value) is kind for kind in (bool, int, float, str))


def calibration_seed_ok(value: Any) -> bool:
    """Policy 4: decide by the exact type, normalising only other types."""
    if not _plain(value):
        from lizyml.core.param_domain import normalise_value

        try:
            value = normalise_value(value)
        except Exception:  # policy 4: a value that cannot be normalised is refused
            return False
        if not _plain(value):
            return False
    if type(value) is str and len(value) > MAX_TEXT:
        return False
    try:
        return 0 <= int(value) <= MAX_SEED
    except (ValueError, OverflowError):
        return False


def seeds(cfg: Any) -> list[tuple[str, Any]]:
    """Policy 2: the seeds *cfg* holds, in the order of the table."""
    from lizyml.config import schema
    from lizyml.estimators.lgbm.param_names import LGBM_CANONICAL_NAME

    if not isinstance(cfg, schema.LizyMLConfig):
        return []
    inner = cfg.training.early_stopping.inner_valid
    found = [("training.seed", cfg.training.seed)]
    seeded = isinstance(
        cfg.split,
        (
            schema.KFoldConfig,
            schema.StratifiedKFoldConfig,
            schema.StratifiedGroupKFoldConfig,
        ),
    )
    if seeded and cfg.split.random_state is not None:  # None inherits training.seed
        found.append(("split.random_state", cfg.split.random_state))
    if isinstance(
        inner, (schema.HoldoutInnerValidConfig, schema.GroupHoldoutInnerValidConfig)
    ):
        found.append(("inner_valid.random_state", inner.random_state))
    if cfg.calibration is not None and cfg.calibration.method == "isotonic":
        found.extend(
            ("calibration.params.seed", value)
            for name, value in (cfg.calibration.params or {}).items()
            if LGBM_CANONICAL_NAME.get(name, name) == "seed"
        )
    return found


def refused(name: str, value: Any) -> bool:
    if name == "calibration.params.seed":
        return not calibration_seed_ok(value)
    return type(value) is int and not 0 <= value <= MAX_SEED
