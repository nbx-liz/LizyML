"""FitState / TuningState — frozen snapshots of Model state for Mixin methods (#112).

Created by ``Model._get_fit_state()`` / ``Model._get_tuning_state()`` and consumed by
``ModelPlotsMixin`` / ``ModelTablesMixin`` / ``ModelPersistenceMixin``. After H-0077
(Phase 2) Mixin methods read state exclusively from these snapshots — direct
``self._*`` access is forbidden inside Mixin bodies.

Two state types are distinguished by lifecycle:

* :class:`FitState` — post-``fit()`` / ``tune()`` / ``load()`` snapshot. Required
  for any diagnostic API that depends on ``fit_result`` (plots, tables, export).
* :class:`TuningState` — post-``tune()`` snapshot, valid even before ``fit()`` is
  called. Required for ``tuning_plot`` / ``tuning_table`` / ``boundary_table``.

Both classes are frozen and contain only references — they are cheap to build
once per public-API call. They must NOT capture transient training state
(e.g. per-fold buffers); only the handles required by diagnostic / export
methods belong here.
"""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Protocol

from lizyml.core.exceptions import ErrorCode, LizyMLError

if TYPE_CHECKING:
    import pandas as pd

    from lizyml.config.schema import LizyMLConfig
    from lizyml.core.types.fit_result import FitResult
    from lizyml.core.types.tuning_result import TuningResult
    from lizyml.estimators.provider import EstimatorProvider
    from lizyml.training.refit_trainer import RefitResult


@dataclass(frozen=True)
class FitState:
    """Frozen snapshot of post-fit Model state for Mixin consumption.

    Attributes:
        cfg: The active :class:`LizyMLConfig` (always present).
        fit_result: Output of :meth:`Model.fit`. Required for any
            diagnostic / plot / table method.
        refit_result: Output of refit on full data. ``None`` when the
            user disabled refit or the model was loaded without it.
        tuning_result: Output of :meth:`Model.tune`. ``None`` when tune
            was not called. **This is the model's current tuning result, not
            necessarily the one the fitted models were trained from** —
            ``tune()`` replaces it and leaves the fitted adapters alone.
            Anything asking "what did this fit use?" must read
            ``applied_training_params`` or the trained adapter, not this.
        applied_training_params: The ``best_training_params`` overlay that the
            last :meth:`Model.fit` actually applied, as a plain dict; ``{}``
            when the fit ran without a tuning result. :meth:`export` records it
            and :meth:`Model.load` restores it (H-0109). ``None`` means
            *unknown*: the model was loaded from an artifact written before the
            record existed, and the reporting surfaces fall back to the
            configured values (the bound H-0094 decision 13 stated, which now
            applies to such artifacts only).
        provider: The estimator provider used for the current model.
            Required for SHAP, params summary, and codegen export.
        metrics: Pre-computed metrics dict (``{"raw": {...}, "calibrated":
            {...}}``). Populated by :meth:`Evaluator.evaluate`.
        y: Training target (transient — absent after :meth:`Model.load` if
            the artifact does not contain ``analysis_context``).
        X: Training features (transient — same caveat as ``y``).
        run_dir: Active run directory for log/artifact output. ``None``
            until ``fit`` / ``tune`` allocate one.
        output_dir: User-configured root for run directories. ``None``
            when neither config nor constructor specified one.
    """

    cfg: LizyMLConfig
    fit_result: FitResult
    refit_result: RefitResult | None
    tuning_result: TuningResult | None
    applied_training_params: dict[str, Any] | None
    provider: EstimatorProvider
    metrics: dict[str, Any] | None
    y: pd.Series | None
    X: pd.DataFrame | None
    run_dir: Path | None
    output_dir: str | Path | None
    # None retains legacy config-based inference; {} is an explicit empty policy.
    tuning_fixed_params: dict[str, Any] | None = None
    # The row-weight rule the last fit's refit applied, "balanced" or "none";
    # recorded by `export` and restored by `Model.load` (H-0120 amendment 1).
    # None means unknown: an artifact written before the record, for which
    # `export_code` derives the rule from the config and the current tuning
    # result.
    applied_sample_weight: str | None = None
    # The features the last fit's input frame held as `category`, with their
    # categories (H-0120 amendment 4); None means unknown.
    declared_categories: dict[str, list[Any]] | None = None
    # Whether `tuning_result` holds its trial history (H-0134 P5); `export`
    # writes "history": null when it does not, so a re-export of a model
    # loaded without the history never invents an empty one.
    tuning_history_available: bool = True


@dataclass(frozen=True)
class TuningState:
    """Frozen snapshot of post-``tune()`` Model state for Mixin consumption.

    Used by ``tuning_plot`` / ``tuning_table`` / ``boundary_table`` which must
    work after ``tune()`` even when ``fit()`` has not been called. Keeping this
    distinct from :class:`FitState` preserves the latter's "fit-required"
    invariant and avoids forcing every Mixin method to handle a ``None``
    ``fit_result``.

    Attributes:
        cfg: The active :class:`LizyMLConfig`.
        tuning_result: Output of :meth:`Model.tune`. Always non-``None`` —
            :meth:`Model._get_tuning_state` raises ``MODEL_NOT_FIT`` when
            ``tune()`` has not been called.
    """

    cfg: LizyMLConfig
    tuning_result: TuningResult


class _FitStateSource(Protocol):
    _cfg: LizyMLConfig
    _refit_result: RefitResult | None
    _tuning_result: TuningResult | None
    _tuning_history_available: bool
    _tuning_fixed_params: dict[str, Any] | None
    _applied_training_params: dict[str, Any] | None
    _applied_sample_weight: str | None
    _declared_categories: dict[str, list[Any]] | None
    _provider: EstimatorProvider | None
    _metrics: dict[str, Any] | None
    _y: pd.Series | None
    _X: pd.DataFrame | None
    _run_dir: Path | None
    _output_dir: str | Path | None

    def _require_fit(self) -> FitResult: ...


def get_fit_state(model: _FitStateSource) -> FitState:
    """Return a frozen snapshot of post-fit state for Mixin methods (#112).

    Single read path for ``ModelPlotsMixin`` / ``ModelTablesMixin`` /
    ``ModelPersistenceMixin``. After H-0077 (Phase 2) Mixin methods read
    state exclusively from the returned ``FitState`` — direct ``self._*``
    access from Mixin bodies is forbidden.

    Raises:
        :class:`~lizyml.core.exceptions.LizyMLError` with
        ``MODEL_NOT_FIT`` when called before ``fit()`` (delegated via
        ``Model._require_fit()``).
    """
    fit_result = model._require_fit()
    if model._provider is None:
        raise LizyMLError(
            code=ErrorCode.MODEL_NOT_FIT,
            user_message=(
                "Provider is not initialised. Call fit() before "
                "diagnostic / export APIs."
            ),
            context={"method": "_get_fit_state"},
        )
    return FitState(
        cfg=model._cfg,
        fit_result=fit_result,
        refit_result=model._refit_result,
        tuning_result=model._tuning_result,
        tuning_history_available=model._tuning_history_available,
        tuning_fixed_params=deepcopy(model._tuning_fixed_params),
        applied_training_params=(
            None
            if model._applied_training_params is None
            else dict(model._applied_training_params)
        ),
        applied_sample_weight=model._applied_sample_weight,
        declared_categories=(
            None
            if model._declared_categories is None
            else {c: list(v) for c, v in model._declared_categories.items()}
        ),
        provider=model._provider,
        metrics=model._metrics,
        y=model._y,
        X=model._X,
        run_dir=model._run_dir,
        output_dir=model._output_dir,
    )
