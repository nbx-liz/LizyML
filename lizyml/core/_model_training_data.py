"""Data loading and split-specific training data preparation for Model."""

from __future__ import annotations

from typing import Any, Protocol

import numpy.typing as npt
import pandas as pd

from lizyml.config.schema import BlockedGroupKFoldConfig, LizyMLConfig
from lizyml.core._codegen_inputs import input_categories
from lizyml.core._feature_name_check import config_roles
from lizyml.core.exceptions import ErrorCode, LizyMLError
from lizyml.core.specs.feature_spec import FeatureSpec
from lizyml.core.specs.problem_spec import ProblemSpec
from lizyml.data import dataframe_builder, datasource
from lizyml.data.dataframe_builder import DataFrameComponents

_TS_METHODS = frozenset({"time_series", "purged_time_series", "group_time_series"})
_BLOCK_METHODS = frozenset({"blocked_group_kfold"})


class _TrainingDataSource(Protocol):
    _cfg: LizyMLConfig
    _data: pd.DataFrame | None
    _block_values: npt.NDArray[Any] | None
    _input_categories: dict[str, list[Any]]

    def _load_data(self, data: pd.DataFrame | None) -> pd.DataFrame: ...


def load_data(model: _TrainingDataSource, data: pd.DataFrame | None) -> pd.DataFrame:
    """Resolve data from argument, constructor, or config path."""
    if data is not None:
        return data
    if model._data is not None:
        return model._data
    if model._cfg.data.path:
        return datasource.read(model._cfg.data.path)
    raise LizyMLError(
        code=ErrorCode.DATA_SCHEMA_INVALID,
        user_message=(
            "No data provided. Pass a DataFrame to fit(data=df) or "
            "set data.path in the config."
        ),
        context={
            # Defensive: only the boolean is logged so that user file
            # paths never leak through error logs / repr (cf. #118 audit).
            "cfg_data_path_set": bool(model._cfg.data.path),
            "constructor_data": model._data is not None,
        },
    )


def prepare_training_data(
    model: _TrainingDataSource, data: pd.DataFrame | None
) -> tuple[pd.DataFrame, pd.Series, npt.NDArray[Any] | None, DataFrameComponents]:
    """Load data, build specs, and prepare X/y/groups for training.

    Handles time-series sorting when the split method requires it.
    """
    cfg = model._cfg
    model._block_values = None  # reset per-call transient state
    df = model._load_data(data)
    # H-0148: a repeated role or feature label is refused before the split.
    dataframe_builder.check_duplicate_columns(
        df, config_roles(cfg), cfg.features.exclude
    )

    problem_spec = ProblemSpec(
        task=cfg.task,
        target=cfg.data.target,
        time_col=cfg.data.time_col,
        group_col=cfg.data.group_col,
        data_path=cfg.data.path,
    )
    feature_spec = FeatureSpec(
        exclude=tuple(cfg.features.exclude),
        auto_categorical=cfg.features.auto_categorical,
        categorical=tuple(cfg.features.categorical),
    )

    components = dataframe_builder.build(df, problem_spec, feature_spec)
    # H-0120 amendment 4: the builder casts every categorical column to
    # `category`, so which features the input itself declared `category`
    # is visible only here. `fit` commits it with the rest of its record.
    model._input_categories = input_categories(df, list(components.X.columns))
    groups: npt.NDArray[Any] | None = (
        components.group_col.to_numpy() if components.group_col is not None else None
    )

    # Determine split-driven ordering/extraction. The pure data transforms
    # live in dataframe_builder (#209).
    blocked: tuple[str, str] | None = None
    if cfg.split.method in _BLOCK_METHODS:
        if not isinstance(cfg.split, BlockedGroupKFoldConfig):
            raise LizyMLError(
                code=ErrorCode.CONFIG_INVALID,
                user_message=(
                    "Internal error: expected BlockedGroupKFoldConfig "
                    f"for method '{cfg.split.method}'."
                ),
                context={"split_method": cfg.split.method},
            )
        blocked = (cfg.split.blocks.col, cfg.split.groups.col)

    components, groups, model._block_values = dataframe_builder.prepare_for_split(
        df,
        components,
        groups,
        time_series=cfg.split.method in _TS_METHODS,
        method_name=cfg.split.method,
        blocked=blocked,
    )
    return components.X, components.y, groups, components
