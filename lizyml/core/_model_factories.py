"""Compatibility imports for the facade factories and parameter checks."""

from __future__ import annotations

import warnings as warnings
from collections.abc import Callable as Callable
from collections.abc import Iterable as Iterable
from collections.abc import Mapping as Mapping
from typing import Any as Any

import numpy.typing as npt  # noqa: F401 - compatibility import

from lizyml.config.schema import (
    BlockedGroupKFoldConfig as BlockedGroupKFoldConfig,
)
from lizyml.config.schema import (
    GroupKFoldConfig as GroupKFoldConfig,
)
from lizyml.config.schema import (
    GroupTimeSeriesConfig as GroupTimeSeriesConfig,
)
from lizyml.config.schema import (
    HoldoutInnerValidConfig as HoldoutInnerValidConfig,
)
from lizyml.config.schema import (
    KFoldConfig as KFoldConfig,
)
from lizyml.config.schema import (
    LizyMLConfig as LizyMLConfig,
)
from lizyml.config.schema import (
    PurgedTimeSeriesConfig as PurgedTimeSeriesConfig,
)
from lizyml.config.schema import (
    SplitConfig as SplitConfig,
)
from lizyml.config.schema import (
    StratifiedGroupKFoldConfig as StratifiedGroupKFoldConfig,
)
from lizyml.config.schema import (
    StratifiedKFoldConfig as StratifiedKFoldConfig,
)
from lizyml.config.schema import (
    TimeSeriesConfig as TimeSeriesConfig,
)
from lizyml.core._model_calibration import (
    LGBM_BACKED_CALIBRATORS as LGBM_BACKED_CALIBRATORS,
)
from lizyml.core._model_calibration import (
    canonicalise_calibration_params as canonicalise_calibration_params,
)
from lizyml.core._model_calibration import (
    check_calibration_param_names as check_calibration_param_names,
)
from lizyml.core._model_calibration import (
    prepare_calibration_params as prepare_calibration_params,
)
from lizyml.core._model_inner_valid import (
    InnerValidType as InnerValidType,
)
from lizyml.core._model_inner_valid import (
    _auto_inner_gap as _auto_inner_gap,
)
from lizyml.core._model_inner_valid import (
    _resolve_auto_inner_valid as _resolve_auto_inner_valid,
)
from lizyml.core._model_inner_valid import (
    build_inner_valid as build_inner_valid,
)
from lizyml.core._model_inner_valid import (
    make_inner_valid_factory as make_inner_valid_factory,
)
from lizyml.core._model_inner_valid import (
    resolve_inner_valid as resolve_inner_valid,
)
from lizyml.core._model_param_checks import (
    TRAINING_MANAGED_PARAMS as TRAINING_MANAGED_PARAMS,
)
from lizyml.core._model_param_checks import (
    applied_training_overlay as applied_training_overlay,
)
from lizyml.core._model_param_checks import (
    check_duplicate_identities as check_duplicate_identities,
)
from lizyml.core._model_param_checks import (
    check_duplicate_space_dimensions as check_duplicate_space_dimensions,
)
from lizyml.core._model_param_checks import (
    check_param_names as check_param_names,
)
from lizyml.core._model_param_checks import (
    check_param_values as check_param_values,
)
from lizyml.core._model_param_checks import (
    check_smart_managed_overrides as check_smart_managed_overrides,
)
from lizyml.core._model_param_checks import (
    check_training_managed_overrides as check_training_managed_overrides,
)
from lizyml.core._model_param_checks import (
    check_training_managed_space as check_training_managed_space,
)
from lizyml.core._model_param_checks import (
    effective_early_stopping_rounds as effective_early_stopping_rounds,
)
from lizyml.core._model_param_checks import (
    model_space_names as model_space_names,
)
from lizyml.core._model_param_checks import (
    normalise_and_check as normalise_and_check,
)
from lizyml.core._model_param_checks import (
    overlay_params as overlay_params,
)
from lizyml.core._model_param_checks import (
    tuned_validation_ratio as tuned_validation_ratio,
)
from lizyml.core._model_provider import get_provider as get_provider
from lizyml.core._model_splitters import (
    _build_splitter_for_method as _build_splitter_for_method,
)
from lizyml.core._model_splitters import (
    _resolve_stratify as _resolve_stratify,
)
from lizyml.core._model_splitters import (
    build_calibration_splitter as build_calibration_splitter,
)
from lizyml.core._model_splitters import (
    build_splitter as build_splitter,
)
from lizyml.core._model_splitters import (
    check_regression_stratification as check_regression_stratification,
)
from lizyml.core._model_splitters import (
    get_outer_n_splits as get_outer_n_splits,
)
from lizyml.core.param_domain import normalise_params as normalise_params
from lizyml.core.types.task import TaskType as TaskType
from lizyml.splitters.base import BaseSplitter as BaseSplitter
from lizyml.splitters.blocked_group_kfold import (
    BlockedGroupKFoldSplitter as BlockedGroupKFoldSplitter,
)
from lizyml.splitters.group_kfold import (
    GroupKFoldSplitter as GroupKFoldSplitter,
)
from lizyml.splitters.group_kfold import (
    StratifiedGroupKFoldSplitter as StratifiedGroupKFoldSplitter,
)
from lizyml.splitters.group_time_series import (
    GroupTimeSeriesSplitter as GroupTimeSeriesSplitter,
)
from lizyml.splitters.kfold import (
    KFoldSplitter as KFoldSplitter,
)
from lizyml.splitters.kfold import (
    StratifiedKFoldSplitter as StratifiedKFoldSplitter,
)
from lizyml.splitters.purged_time_series import (
    PurgedTimeSeriesSplitter as PurgedTimeSeriesSplitter,
)
from lizyml.splitters.time_series import TimeSeriesSplitter as TimeSeriesSplitter
from lizyml.training.inner_valid import (
    BlockedGroupInnerValid as BlockedGroupInnerValid,
)
from lizyml.training.inner_valid import (
    GroupHoldoutInnerValid as GroupHoldoutInnerValid,
)
from lizyml.training.inner_valid import (
    HoldoutInnerValid as HoldoutInnerValid,
)
from lizyml.training.inner_valid import (
    NoInnerValid as NoInnerValid,
)
from lizyml.training.inner_valid import (
    TimeHoldoutInnerValid as TimeHoldoutInnerValid,
)
