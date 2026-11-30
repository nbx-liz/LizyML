"""LizyML metrics package.

The metrics are declared in the literal schema of ``lizyml.metrics.registry``
(H-0131); ``get_metric`` and ``get_metrics_for_task`` build them by name.
"""

from lizyml.metrics.base import BaseMetric
from lizyml.metrics.classification import (
    AUC,
    AUCPR,
    ECE,
    F1,
    Accuracy,
    Brier,
    LogLoss,
    PrecisionAtK,
)
from lizyml.metrics.registry import (
    MetricEntry,
    get_metric,
    get_metrics_for_task,
    parse_metric_entries,
    parse_metric_entry,
)
from lizyml.metrics.regression import (
    MAE,
    MAPE,
    MASE,
    R2,
    RMSE,
    RMSLE,
    SMAPE,
    WAPE,
    HuberLoss,
)

__all__ = [
    "BaseMetric",
    # regression
    "RMSE",
    "MAE",
    "R2",
    "RMSLE",
    "MAPE",
    "HuberLoss",
    "SMAPE",
    "WAPE",
    "MASE",
    # classification
    "LogLoss",
    "AUC",
    "AUCPR",
    "F1",
    "Accuracy",
    "Brier",
    "ECE",
    "PrecisionAtK",
    # helpers
    "MetricEntry",
    "get_metric",
    "get_metrics_for_task",
    "parse_metric_entry",
    "parse_metric_entries",
]
