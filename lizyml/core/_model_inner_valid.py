"""Inner-validation strategy construction for fit, tune and code export."""

from __future__ import annotations

import warnings
from collections.abc import Callable
from typing import Any

from lizyml.config.schema import HoldoutInnerValidConfig, LizyMLConfig
from lizyml.core import _model_param_checks
from lizyml.core.types.task import TaskType
from lizyml.training.inner_valid import (
    BlockedGroupInnerValid,
    GroupHoldoutInnerValid,
    HoldoutInnerValid,
    NoInnerValid,
    TimeHoldoutInnerValid,
)

InnerValidType = (
    HoldoutInnerValid
    | GroupHoldoutInnerValid
    | TimeHoldoutInnerValid
    | BlockedGroupInnerValid
    | NoInnerValid
)


def _auto_inner_gap(split_cfg: Any) -> int:
    """Look-ahead gap to purge at the inner-valid boundary (H-0085 / #212).

    Propagated from the outer split so the early-stopping split gets the same
    guard: ``purge_gap`` for ``purged_time_series`` (which also holds any
    deprecated ``embargo``, H-0115), ``gap`` for ``time_series``. Other
    methods contribute no inner gap. The outer splitter reads the same
    Config field, so the two gaps cannot differ.
    """
    method = getattr(split_cfg, "method", None)
    if method == "purged_time_series":
        return int(getattr(split_cfg, "purge_gap", 0))
    if method == "time_series":
        return int(getattr(split_cfg, "gap", 0))
    return 0


def _resolve_auto_inner_valid(
    split_method: str,
    ratio: float,
    seed: int,
    *,
    task: TaskType | None = None,
    gap: int = 0,
) -> (
    HoldoutInnerValid
    | GroupHoldoutInnerValid
    | TimeHoldoutInnerValid
    | BlockedGroupInnerValid
):
    """Resolve inner validation strategy based on the outer split method."""
    if split_method == "blocked_group_kfold":
        return BlockedGroupInnerValid(ratio=ratio, task=task or "regression")
    if split_method == "stratified_kfold":
        return HoldoutInnerValid(ratio=ratio, random_state=seed, stratify=True)
    if split_method in ("group_kfold", "stratified_group_kfold"):
        return GroupHoldoutInnerValid(ratio=ratio, random_state=seed)
    if split_method in ("time_series", "purged_time_series"):
        return TimeHoldoutInnerValid(ratio=ratio, gap=gap)
    if split_method == "group_time_series":
        return GroupHoldoutInnerValid(ratio=ratio, random_state=seed)
    return HoldoutInnerValid(ratio=ratio, random_state=seed, stratify=False)


def build_inner_valid(cfg: LizyMLConfig) -> InnerValidType:
    """Instantiate inner validation strategy from training config.

    When early stopping is enabled but ``inner_valid`` is not explicitly
    set, the strategy is auto-resolved based on the outer split method:

    - ``stratified_kfold`` → ``HoldoutInnerValid(stratify=True)``
    - ``group_kfold`` / ``stratified_group_kfold`` → ``GroupHoldoutInnerValid``
    - ``time_series`` → ``TimeHoldoutInnerValid``
    - ``kfold`` (or other) → ``HoldoutInnerValid(stratify=False)``
    """
    es = cfg.training.early_stopping
    if not es.enabled:
        return NoInnerValid()

    iv_cfg = es.inner_valid
    split_method = cfg.split.method
    seed = cfg.training.seed
    gap = _auto_inner_gap(cfg.split)

    # Auto-resolve: inner_valid absent or created from validation_ratio default
    if iv_cfg is None:
        return _resolve_auto_inner_valid(
            split_method, 0.1, seed, task=cfg.task, gap=gap
        )
    if not es._inner_valid_explicit:
        return _resolve_auto_inner_valid(
            split_method, iv_cfg.ratio, seed, task=cfg.task, gap=gap
        )

    # Explicit config — dispatch by concrete type
    if isinstance(iv_cfg, HoldoutInnerValidConfig):
        if split_method in ("time_series", "purged_time_series"):
            warnings.warn(
                "Explicit inner_valid method='holdout' uses a shuffled random "
                f"split, but the outer split.method='{split_method}' is "
                "time-ordered. The early-stopping validation will not respect "
                "time order and may be temporally leaked. Consider "
                "inner_valid.method='time_holdout'.",
                UserWarning,
                stacklevel=2,
            )
        return HoldoutInnerValid(
            ratio=iv_cfg.ratio,
            random_state=iv_cfg.random_state,
            stratify=iv_cfg.stratify,
        )
    if iv_cfg.method == "group_holdout":
        return GroupHoldoutInnerValid(
            ratio=iv_cfg.ratio,
            random_state=iv_cfg.random_state,
        )
    if iv_cfg.method == "time_holdout":
        return TimeHoldoutInnerValid(ratio=iv_cfg.ratio)
    return NoInnerValid()


def make_inner_valid_factory(
    cfg: LizyMLConfig,
) -> Callable[
    [float],
    (
        HoldoutInnerValid
        | GroupHoldoutInnerValid
        | TimeHoldoutInnerValid
        | BlockedGroupInnerValid
    ),
]:
    """Return a factory that produces InnerValidStrategy for a given ratio.

    Used by the Tuner when ``validation_ratio`` is a search dimension.
    """
    split_method = cfg.split.method
    seed = cfg.training.seed
    task = cfg.task
    gap = _auto_inner_gap(cfg.split)

    def factory(
        ratio: float,
    ) -> (
        HoldoutInnerValid
        | GroupHoldoutInnerValid
        | TimeHoldoutInnerValid
        | BlockedGroupInnerValid
    ):
        return _resolve_auto_inner_valid(split_method, ratio, seed, task=task, gap=gap)

    return factory


def resolve_inner_valid(
    cfg: LizyMLConfig, training_overrides: dict[str, Any] | None
) -> InnerValidType:
    """The inner-validation strategy a fit trains with, from the fit's inputs.

    One function with two callers: ``Model._build_train_components`` builds the
    strategy the trainers use, and ``export_code`` rebuilds it from the same
    persisted inputs -- the config and the training overlay the fit applied
    (H-0109) -- so the generated ``train.py`` is handed the split the refit
    used (H-0120). A tuned ratio goes through ``make_inner_valid_factory``;
    without one, ``build_inner_valid`` also resolves explicit ``inner_valid``
    config and the early-stopping-off case (H-0094 decision 13).
    """
    tuned_ratio = _model_param_checks.tuned_validation_ratio(training_overrides)
    if tuned_ratio is not None:
        return make_inner_valid_factory(cfg)(tuned_ratio)
    return build_inner_valid(cfg)
