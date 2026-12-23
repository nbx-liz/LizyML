"""#475: ``min_data_in_bin`` and its ratio do not move the memory estimate.

The provider's closed set left both names out, so ``estimate_tune_memory`` was
``incomplete`` for every space that held one of them. The estimate counts
``min(values, cap) + 2`` bins per feature; a larger ``min_data_in_bin`` only
merges bins, so the count stays an upper bound.
"""

from __future__ import annotations

from typing import Any

import lightgbm
import numpy as np
import pandas as pd
import pytest

from lizyml import Model
from lizyml.estimators.lgbm.memory_check import feature_bins
from lizyml.estimators.lgbm.provider import LGBMProvider
from tests.test_core.test_h0150_estimate_tune_memory import (
    N_FOLDS,
    _cfg,
    _df,
    _estimate,
    _Recorder,
    _space,
    _trial_estimates,
)

RATIO = "min_data_in_bin_ratio"
NATIVE = "min_data_in_bin"

DIMENSIONS: dict[str, tuple[str, dict[str, Any]]] = {
    "ratio_range": (
        RATIO,
        {"type": "float", "low": 0.001, "high": 0.5, "category": "smart"},
    ),
    "ratio_choices": (
        RATIO,
        {"type": "categorical", "choices": [0.01, 0.2, None], "category": "smart"},
    ),
    "native_range": (NATIVE, {"type": "int", "low": 1, "high": 80}),
    "native_choices": (NATIVE, {"type": "categorical", "choices": [1, 3, 80]}),
}


def _config(name: str, task: str = "regression", **kw: Any) -> dict[str, Any]:
    """A config that lets *name* be set: the ratio and the native are exclusive."""
    cfg = _cfg(task, **kw)
    if name == NATIVE:
        cfg["model"][RATIO] = None
    return cfg


@pytest.mark.parametrize("name", [RATIO, NATIVE])
def test_the_provider_says_the_estimate_does_not_read_it(name: str) -> None:
    assert LGBMProvider().memory_role(name) == "none"


@pytest.mark.parametrize("name", [RATIO, NATIVE])
def test_the_estimate_is_the_same_across_the_range(name: str) -> None:
    values = [None, 1e-4, 0.01, 0.5, 0.999] if name == RATIO else [1, 3, 50, 10**6]
    df = _df("regression")
    estimates = []
    for value in values:
        cfg = _config(name)
        target = cfg["model"] if name == RATIO else cfg["model"]["params"]
        target[name] = value
        estimates.append(Model(cfg).estimate_memory(data=df))
    assert estimates == [estimates[0]] * len(values)


@pytest.mark.parametrize("case", DIMENSIONS)
def test_a_space_with_it_is_complete_and_bounds_every_trial(
    case: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    name, dim = DIMENSIONS[case]
    df = _df("regression")
    without = _estimate(_config(name, space=_space()), df)
    cfg = _config(name, space=_space(**{name: dim}))
    est = _estimate(cfg, df)
    assert est.status == "complete"
    assert est.unresolved == () and est.failures == ()
    assert est.envelope is not None and est.envelope == without.envelope

    recorder = _Recorder()
    monkeypatch.setattr(lightgbm, "train", recorder)
    Model(cfg).tune(data=df)
    sizes = _trial_estimates(recorder, df.drop(columns="target"), auto=True)
    assert len(recorder.calls) == 4 * N_FOLDS
    assert max(sizes) <= est.envelope.estimate_bytes
    assert len({params[NATIVE] for params, _ in recorder.calls if NATIVE in params}) > 1


@pytest.mark.parametrize("task", ["regression", "binary", "multiclass"])
def test_the_default_space_with_the_ratio_is_complete(task: str) -> None:
    space = {RATIO: DIMENSIONS["ratio_range"][1]}
    df = _df(task)
    default = _estimate(_cfg(task), df)
    est = _estimate(_cfg(task, space=space, mode="merge"), df)
    assert est.status == "complete" and est.unresolved == ()
    assert est.envelope == default.envelope


@pytest.mark.parametrize("max_bin", [None, 2, 15, 1023])
@pytest.mark.parametrize("min_data_in_bin", [1, 3, 40, 200, 4000])
def test_lightgbm_builds_no_more_bins_than_the_estimate_counts(
    min_data_in_bin: int, max_bin: int | None
) -> None:
    n = 400
    rng = np.random.default_rng(0)
    values = rng.normal(size=n)
    X = pd.DataFrame(
        {
            "numeric": values,
            "missing": np.where(rng.random(n) < 0.3, np.nan, values),
            "zeros": np.where(rng.random(n) < 0.6, 0.0, values),
            "integer": rng.integers(0, 7, n),
            "category": pd.Categorical(rng.integers(0, 12, n)),
        }
    )
    params: dict[str, Any] = {
        "min_data_in_bin": min_data_in_bin,
        "feature_pre_filter": False,
        "verbose": -1,
    }
    if max_bin is not None:
        params["max_bin"] = max_bin
    dataset = lightgbm.Dataset(X, label=values, params=params).construct()
    for i, column in enumerate(X.columns):
        assert dataset.feature_num_bin(i) <= feature_bins(X[[column]], params)
