"""Metric registry helpers: task-aware lookup and validation.

Supports ``MetricEntry`` — either a plain string or a dict mapping a
metric name to its keyword arguments (H-0065).

The registry is the literal schema ``_SCHEMA`` (H-0131). It is checked once,
when this module is imported, and resolved inside :func:`_build` into a
read-only table that only the public functions close over: nothing in this
module's namespace looks a class up by name or adds a registration.
"""

from __future__ import annotations

from types import MappingProxyType
from typing import TYPE_CHECKING, Any, Literal

from lizyml.core.exceptions import ErrorCode, LizyMLError
from lizyml.metrics.base import BaseMetric

TaskType = Literal["regression", "binary", "multiclass"]

# H-0065: A metric entry is either a plain name or {name: {param: value}}.
MetricEntry = str | dict[str, dict[str, Any]]

if TYPE_CHECKING:
    from collections.abc import Callable
    from typing import Protocol

    class _GetMetric(Protocol):
        def __call__(self, name: str, **kwargs: Any) -> BaseMetric: ...

    class _GetMetricsForTask(Protocol):
        def __call__(
            self, entries: list[MetricEntry], task: TaskType
        ) -> list[BaseMetric]: ...


#: H-0131: one row ``(key, module, class qualname)`` per metric, in the order
#: an unknown name's message lists them. A literal, checked by ``check_schema``.
_SCHEMA: tuple[tuple[str, str, str], ...] = (
    ("logloss", "lizyml.metrics.classification", "LogLoss"),
    ("auc", "lizyml.metrics.classification", "AUC"),
    ("auc_pr", "lizyml.metrics.classification", "AUCPR"),
    ("f1", "lizyml.metrics.classification", "F1"),
    ("accuracy", "lizyml.metrics.classification", "Accuracy"),
    ("brier", "lizyml.metrics.classification", "Brier"),
    ("ece", "lizyml.metrics.classification", "ECE"),
    ("precision_at_k", "lizyml.metrics.classification", "PrecisionAtK"),
    ("rmse", "lizyml.metrics.regression", "RMSE"),
    ("mae", "lizyml.metrics.regression", "MAE"),
    ("r2", "lizyml.metrics.regression", "R2"),
    ("rmsle", "lizyml.metrics.regression", "RMSLE"),
    ("mape", "lizyml.metrics.regression", "MAPE"),
    ("huber", "lizyml.metrics.regression", "HuberLoss"),
    ("smape", "lizyml.metrics.regression", "SMAPE"),
    ("wape", "lizyml.metrics.regression", "WAPE"),
    ("mase", "lizyml.metrics.regression", "MASE"),
)

# Metrics that are valid per task type. Read-only (H-0131); its keys must be
# exactly the schema's, which `_build` checks when this module is imported.
_TASK_METRICS: MappingProxyType[TaskType, frozenset[str]] = MappingProxyType(
    {
        "regression": frozenset(
            ["rmse", "mae", "r2", "rmsle", "mape", "huber", "smape", "wape", "mase"]
        ),
        "binary": frozenset(
            [
                "logloss",
                "auc",
                "auc_pr",
                "f1",
                "accuracy",
                "brier",
                "ece",
                "precision_at_k",
            ]
        ),
        "multiclass": frozenset(
            ["logloss", "f1", "accuracy", "auc", "auc_pr", "brier"]
        ),
    }
)


# ---------------------------------------------------------------------------
# MetricEntry parsing (H-0065)
# ---------------------------------------------------------------------------


def parse_metric_entry(entry: MetricEntry) -> tuple[str, dict[str, Any]]:
    """Normalise a single MetricEntry to ``(name, kwargs)``.

    Args:
        entry: ``"rmse"`` or ``{"precision_at_k": {"k": 20}}``.

    Returns:
        ``(metric_name, kwargs_dict)`` — kwargs is empty for plain strings.

    Raises:
        :class:`~lizyml.core.exceptions.LizyMLError` with ``CONFIG_INVALID``
        when the dict form is malformed.
    """
    if isinstance(entry, str):
        return entry, {}

    if not isinstance(entry, dict):
        raise LizyMLError(
            code=ErrorCode.CONFIG_INVALID,
            user_message=(
                f"MetricEntry must be a str or dict, got {type(entry).__name__}."
            ),
            context={"entry": entry},
        )

    if len(entry) != 1:
        raise LizyMLError(
            code=ErrorCode.CONFIG_INVALID,
            user_message=(
                "MetricEntry dict must have exactly one key (the metric name). "
                f"Got {len(entry)} keys: {sorted(entry.keys())}."
            ),
            context={"entry": entry},
        )

    name = next(iter(entry))
    kwargs = entry[name]

    if not isinstance(kwargs, dict):
        raise LizyMLError(
            code=ErrorCode.CONFIG_INVALID,
            user_message=(
                f"MetricEntry value for '{name}' must be a dict of parameters, "
                f"got {type(kwargs).__name__}."
            ),
            context={"entry": entry},
        )

    return name, kwargs


def parse_metric_entries(
    entries: list[MetricEntry],
) -> list[tuple[str, dict[str, Any]]]:
    """Normalise a list of MetricEntry to ``[(name, kwargs), ...]``."""
    return [parse_metric_entry(e) for e in entries]


# ---------------------------------------------------------------------------
# Metric instantiation (H-0131: the table exists only inside `_build`)
# ---------------------------------------------------------------------------


def _build() -> tuple[_GetMetric, _GetMetricsForTask, Callable[[], tuple[str, ...]]]:
    """Check the schema, seal it, and return the three functions that use it."""
    # `import ... as` binds the module itself: `lizyml.metrics` is not yet an
    # attribute of `lizyml` while the package is still being imported.
    import lizyml.metrics.classification as classification
    import lizyml.metrics.regression as regression
    from lizyml.core.registries import check_schema

    modules = (classification, regression)
    check_schema("metrics", _SCHEMA, modules=modules, base=BaseMetric)
    by_name = {module.__name__: module for module in modules}
    classes: MappingProxyType[str, type[BaseMetric]] = MappingProxyType(
        {key: getattr(by_name[module], qualname) for key, module, qualname in _SCHEMA}
    )
    names = tuple(classes)
    task_metrics = _TASK_METRICS
    task_keys: frozenset[str] = frozenset().union(*task_metrics.values())
    if task_keys != frozenset(classes):
        raise RuntimeError(
            "_TASK_METRICS must name exactly the metric schema's keys; "
            f"only in _TASK_METRICS: {sorted(task_keys - frozenset(classes))}, "
            f"only in the schema: {sorted(frozenset(classes) - task_keys)}"
        )

    def get_metric(name: str, **kwargs: Any) -> BaseMetric:
        """Return an instantiated metric by name.

        Args:
            name: Registered metric key (e.g. ``"rmse"``, ``"auc"``).
            **kwargs: Optional keyword arguments forwarded to the metric
                constructor (e.g. ``k=20`` for ``PrecisionAtK``).

        Returns:
            Instantiated :class:`BaseMetric`.

        Raises:
            :class:`~lizyml.core.exceptions.LizyMLError` with
            ``UNSUPPORTED_METRIC`` when *name* is not registered.
        """
        try:
            cls = classes[name]
        except KeyError:
            raise LizyMLError(
                code=ErrorCode.UNSUPPORTED_METRIC,
                user_message=(
                    f"Metric '{name}' is not registered. Available: {list(names)}"
                ),
                context={"metric": name},
            ) from None
        try:
            instance: BaseMetric = cls(**kwargs)
        except (TypeError, ValueError) as exc:
            raise LizyMLError(
                code=ErrorCode.CONFIG_INVALID,
                user_message=(f"Invalid parameters for metric '{name}': {exc}"),
                context={"metric": name, "kwargs": kwargs},
            ) from exc
        return instance

    def get_metrics_for_task(
        entries: list[MetricEntry],
        task: TaskType,
    ) -> list[BaseMetric]:
        """Return instantiated metrics, validating task compatibility.

        Accepts both plain strings and ``MetricEntry`` dicts (H-0065). Each
        entry is built before its task is checked, so invalid parameters are
        ``CONFIG_INVALID`` even for a metric the task does not accept.

        Args:
            entries: List of metric keys or ``{name: {param: value}}`` dicts.
            task: ML task type.

        Returns:
            List of :class:`BaseMetric` instances.

        Raises:
            :class:`~lizyml.core.exceptions.LizyMLError` with
            ``UNSUPPORTED_METRIC`` for unknown names or task-incompatible
            metrics.
        """
        valid_for_task = task_metrics.get(task, frozenset())
        metrics: list[BaseMetric] = []
        for entry in entries:
            name, kwargs = parse_metric_entry(entry)
            metric = get_metric(name, **kwargs)
            if name not in valid_for_task:
                raise LizyMLError(
                    code=ErrorCode.UNSUPPORTED_METRIC,
                    user_message=(
                        f"Metric '{name}' is not compatible with task '{task}'. "
                        f"Valid metrics for '{task}': {sorted(valid_for_task)}"
                    ),
                    context={"metric": name, "task": task},
                )
            metrics.append(metric)
        return metrics

    def metric_names() -> tuple[str, ...]:
        """Return the registered metric keys, in schema order (H-0131)."""
        return names

    return get_metric, get_metrics_for_task, metric_names


get_metric, get_metrics_for_task, metric_names = _build()
