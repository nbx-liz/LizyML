"""Outer CV and legacy calibration splitter construction for the facade."""

from __future__ import annotations

import warnings
from typing import Any

import numpy.typing as npt

from lizyml.config.schema import (
    BlockedGroupKFoldConfig,
    GroupKFoldConfig,
    GroupTimeSeriesConfig,
    HoldoutInnerValidConfig,
    KFoldConfig,
    LizyMLConfig,
    PurgedTimeSeriesConfig,
    SplitConfig,
    StratifiedGroupKFoldConfig,
    StratifiedKFoldConfig,
    TimeSeriesConfig,
)
from lizyml.core.types.task import TaskType
from lizyml.splitters.base import BaseSplitter
from lizyml.splitters.blocked_group_kfold import BlockedGroupKFoldSplitter
from lizyml.splitters.group_kfold import (
    GroupKFoldSplitter,
    StratifiedGroupKFoldSplitter,
)
from lizyml.splitters.group_time_series import GroupTimeSeriesSplitter
from lizyml.splitters.kfold import KFoldSplitter, StratifiedKFoldSplitter
from lizyml.splitters.purged_time_series import PurgedTimeSeriesSplitter
from lizyml.splitters.time_series import TimeSeriesSplitter


def _resolve_stratify(stratify: str | bool, task: TaskType) -> bool:
    """Resolve ``stratify: "auto"`` to a concrete boolean."""
    if isinstance(stratify, bool):
        return stratify
    if stratify == "auto":
        return task in ("binary", "multiclass")
    # Defensive fallback — schema restricts to Literal["auto"] | bool
    return str(stratify).lower() == "true"  # pragma: no cover


def _build_splitter_for_method(
    split_cfg: SplitConfig,
    n_splits: int,
    *,
    block_values: npt.NDArray[Any] | None = None,
    task: TaskType | None = None,
    seed: int | None = None,
) -> BaseSplitter:
    """Build a splitter from split config, using the given *n_splits*.

    Shared implementation for both outer CV and calibration CV splitters.
    The *n_splits* parameter is separated so that callers can override it
    (e.g. ``calibration.n_splits`` instead of ``split.n_splits``).

    ``seed`` is the fallback used when a split config's ``random_state`` is
    ``None`` (H-0080): an explicit ``random_state`` wins, otherwise the
    splitter inherits ``training.seed`` (passed by ``build_splitter`` as
    ``seed``). ``seed=None`` itself falls back to the historical default 42.
    """
    resolved_seed = 42 if seed is None else seed
    if isinstance(split_cfg, BlockedGroupKFoldConfig):
        if block_values is None:
            from lizyml.core.exceptions import ErrorCode, LizyMLError

            raise LizyMLError(
                code=ErrorCode.CONFIG_INVALID,
                user_message=(
                    "blocked_group_kfold requires block_values "
                    "(extracted from blocks.col by Facade)."
                ),
                context={
                    "split_method": "blocked_group_kfold",
                    "blocks_col": split_cfg.blocks.col,
                },
            )
        stratify_bool = _resolve_stratify(
            split_cfg.groups.stratify, task or "regression"
        )
        return BlockedGroupKFoldSplitter(
            block_values=block_values,
            cutoffs=split_cfg.blocks.cutoffs,
            mode=split_cfg.blocks.mode,
            train_window=split_cfg.blocks.train_window,
            n_splits=split_cfg.groups.n_splits,
            stratify=stratify_bool,
            shuffle=split_cfg.groups.shuffle,
            random_state=resolved_seed,
            min_train_rows=split_cfg.min_train_rows,
            min_valid_rows=split_cfg.min_valid_rows,
        )
    if isinstance(split_cfg, StratifiedKFoldConfig):
        return StratifiedKFoldSplitter(
            n_splits=n_splits,
            shuffle=True,
            random_state=(
                split_cfg.random_state
                if split_cfg.random_state is not None
                else resolved_seed
            ),
        )
    if isinstance(split_cfg, GroupKFoldConfig):
        return GroupKFoldSplitter(n_splits=n_splits)
    if isinstance(split_cfg, StratifiedGroupKFoldConfig):
        return StratifiedGroupKFoldSplitter(
            n_splits=n_splits,
            shuffle=split_cfg.shuffle,
            random_state=(
                split_cfg.random_state
                if split_cfg.random_state is not None
                else resolved_seed
            ),
        )
    if isinstance(split_cfg, TimeSeriesConfig):
        return TimeSeriesSplitter(
            n_splits=n_splits,
            gap=split_cfg.gap,
            max_train_size=split_cfg.train_size_max,
            max_test_size=split_cfg.test_size_max,
        )
    if isinstance(split_cfg, PurgedTimeSeriesConfig):
        return PurgedTimeSeriesSplitter(
            n_splits=n_splits,
            purge_gap=split_cfg.purge_gap,
            max_train_size=split_cfg.train_size_max,
            max_test_size=split_cfg.test_size_max,
        )
    if isinstance(split_cfg, GroupTimeSeriesConfig):
        return GroupTimeSeriesSplitter(
            n_splits=n_splits,
            gap=split_cfg.gap,
            max_train_size=split_cfg.train_size_max,
            max_test_size=split_cfg.test_size_max,
        )
    if isinstance(split_cfg, KFoldConfig):
        return KFoldSplitter(
            n_splits=n_splits,
            shuffle=split_cfg.shuffle,
            random_state=(
                split_cfg.random_state
                if split_cfg.random_state is not None
                else resolved_seed
            ),
        )
    # Loud fail — adding a new SplitConfig variant without updating this
    # dispatch must not silently produce KFold splits (#119).
    from lizyml.core.exceptions import ErrorCode, LizyMLError

    type_name = type(split_cfg).__name__
    raise LizyMLError(
        code=ErrorCode.CONFIG_INVALID,
        user_message=(
            f"Unhandled SplitConfig type: {type_name}. "
            "Update _build_splitter_for_method dispatch when adding a new variant."
        ),
        context={"split_config_type": type_name},
    )


def get_outer_n_splits(cfg: LizyMLConfig) -> int:
    """Return the outer CV n_splits regardless of split config variant (H-0073).

    ``BlockedGroupKFoldConfig`` exposes ``groups.n_splits`` (the outer
    KFold over groups) while every other variant has a top-level
    ``n_splits``. Centralised here so that the splitter factories
    and ``_model_persistence`` use the same resolution.
    """
    if isinstance(cfg.split, BlockedGroupKFoldConfig):
        return cfg.split.groups.n_splits
    return cfg.split.n_splits


def check_regression_stratification(cfg: LizyMLConfig) -> None:
    """Refuse a regression config that asks to stratify on the target.

    Stratification keeps each fold's **class** proportions; a regression target
    has no classes (H-0120 amendment 2, following the 2026-03-05 stratified
    default, H-0060's ``stratify: auto`` and H-0092 decision 6). Left to
    scikit-learn, a continuous target raised its own ``ValueError`` and an
    integer-valued one was silently treated as class labels -- an outcome
    decided by the data, not the config. Every config position that stratifies
    on the target is checked:

    - ``split.method`` ``stratified_kfold`` / ``stratified_group_kfold``;
    - an explicit ``split.groups.stratify: true`` (``blocked_group_kfold``;
      ``auto`` already resolves to no stratification for regression);
    - an explicit ``training.early_stopping.inner_valid`` with
      ``stratify: true``.

    Raises:
        LizyMLError: With ``CONFIG_INVALID``, naming the position.
    """
    if cfg.task != "regression":
        return
    from lizyml.core.exceptions import ErrorCode, LizyMLError

    positions: list[str] = []
    if cfg.split.method in ("stratified_kfold", "stratified_group_kfold"):
        positions.append(f"split.method={cfg.split.method!r}")
    if (
        isinstance(cfg.split, BlockedGroupKFoldConfig)
        and cfg.split.groups.stratify is True
    ):
        positions.append("split.groups.stratify=true")
    es = cfg.training.early_stopping
    if (
        es._inner_valid_explicit
        and isinstance(es.inner_valid, HoldoutInnerValidConfig)
        and es.inner_valid.stratify
    ):
        positions.append("training.early_stopping.inner_valid.stratify=true")
    if positions:
        raise LizyMLError(
            code=ErrorCode.CONFIG_INVALID,
            user_message=(
                f"task='regression' cannot stratify on the target "
                f"({', '.join(positions)}): stratification keeps class "
                "proportions, and a regression target has no classes. Use "
                "split.method='kfold' or 'group_kfold', or stratify: false."
            ),
            context={"task": cfg.task, "positions": positions},
        )


def build_splitter(
    cfg: LizyMLConfig,
    *,
    block_values: npt.NDArray[Any] | None = None,
    task: TaskType | None = None,
    seed: int | None = None,
) -> BaseSplitter:
    """Instantiate outer CV splitter from config.

    Raises:
        LizyMLError: With ``CONFIG_INVALID`` when a regression config asks to
            stratify on the target (:func:`check_regression_stratification`).
    """
    split_cfg = cfg.split
    # Both `fit` and `tune` build the outer splitter here before any training.
    check_regression_stratification(cfg)

    # Warn if classification task explicitly uses kfold (H-0013)
    if split_cfg.method == "kfold" and cfg.task in ("binary", "multiclass"):
        warnings.warn(
            f"task='{cfg.task}' with split.method='kfold' does not "
            "preserve class distribution. Consider using 'stratified_kfold' "
            "instead.",
            UserWarning,
            stacklevel=2,
        )

    n_splits = get_outer_n_splits(cfg)

    # BlockedGroupKFoldConfig has no n_splits at top level — pass block_values etc.
    if isinstance(split_cfg, BlockedGroupKFoldConfig):
        return _build_splitter_for_method(
            split_cfg,
            n_splits,
            block_values=block_values,
            task=cfg.task if task is None else task,
            seed=cfg.training.seed if seed is None else seed,
        )

    # General (non-blocked) splitters: thread training.seed as the fallback
    # for any split config whose random_state is None (H-0080).
    return _build_splitter_for_method(
        split_cfg,
        n_splits,
        seed=cfg.training.seed if seed is None else seed,
    )


def build_calibration_splitter(cfg: LizyMLConfig) -> BaseSplitter:
    """Instantiate calibration CV splitter from config (H-0044).

    .. deprecated:: H-0058
        Calibration cross-fit now reuses outer CV splits.
        This function is kept for backward compatibility only.
    """
    import warnings

    warnings.warn(
        "build_calibration_splitter is deprecated (H-0058). "
        "Calibration cross-fit now reuses outer CV splits. "
        "Will be removed in v1.0.",
        DeprecationWarning,
        stacklevel=2,
    )
    assert cfg.calibration is not None  # noqa: S101
    return _build_splitter_for_method(cfg.split, cfg.calibration.n_splits)
