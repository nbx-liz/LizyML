"""Regression tests for a splitter that yields no outer CV folds (#497)."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from unittest.mock import Mock

import pandas as pd
import pytest

from lizyml import Model
from lizyml.core.exceptions import ErrorCode, LizyMLError
from lizyml.core.types.artifacts import RunMeta
from lizyml.data.fingerprint import compute
from lizyml.splitters.base import BaseSplitter
from lizyml.training.cv_trainer import CVTrainer
from lizyml.training.inner_valid import NoInnerValid
from tests._helpers import make_config, make_pairwise_df

_MESSAGE = (
    "The split yields no fold for 120 rows. Reduce the gap (purge_gap) or n_splits, "
    "check the block cutoffs and the minimum rows per fold, or use more data."
)


def _data() -> pd.DataFrame:
    return (
        make_pairwise_df("regression", n=120, group_col="g", n_groups=12, time_col="t")
        .rename(columns={"feat_a": "a"})
        .drop(columns="feat_b")
    )


def _config() -> dict:
    cfg = make_config("regression", n_estimators=3)
    cfg["training"]["early_stopping"] = {"enabled": False}
    return cfg


def _purged_config(purge_gap: int) -> dict:
    cfg = _config()
    cfg["data"]["time_col"] = "t"
    cfg["split"] = {
        "method": "purged_time_series",
        "n_splits": 2,
        "purge_gap": purge_gap,
    }
    return cfg


def _context(splitter: str) -> dict:
    return {"reason": "no_folds", "n_samples": 120, "splitter": splitter}


def _assert_refusal(err: LizyMLError, splitter: str) -> None:
    assert err.code is ErrorCode.CONFIG_INVALID
    assert err.context == _context(splitter)
    assert err.user_message == _MESSAGE


@pytest.mark.parametrize("purge_gap", [80, 200])
def test_purged_fit_no_folds(purge_gap: int) -> None:
    with pytest.raises(LizyMLError) as caught:
        Model(_purged_config(purge_gap)).fit(_data())
    _assert_refusal(caught.value, "PurgedTimeSeriesSplitter")


@pytest.mark.parametrize(
    ("cutoff", "minimums"),
    [
        (60, {"min_train_rows": 1000}),
        (60, {"min_valid_rows": 1000}),
        (500, {}),
    ],
    ids=["min_train_rows", "min_valid_rows", "empty_valid_block"],
)
def test_blocked_group_fit_no_folds(cutoff: int, minimums: dict) -> None:
    cfg = _config()
    cfg["split"] = {
        "method": "blocked_group_kfold",
        "groups": {"col": "g", "n_splits": 3},
        "blocks": {"col": "t", "cutoffs": [cutoff]},
        **minimums,
    }
    with pytest.raises(LizyMLError) as caught:
        Model(cfg).fit(_data())
    _assert_refusal(caught.value, "BlockedGroupKFoldSplitter")


class _EmptySplitter(BaseSplitter):
    def split(self, n_samples, y=None, groups=None):
        return iter(())


def test_cv_trainer_no_folds_does_not_create_components() -> None:
    data = _data()
    X, y = data.drop(columns="target"), data["target"]
    pipeline_factory = Mock(side_effect=AssertionError("Pipeline factory called"))
    estimator_factory = Mock(side_effect=AssertionError("Estimator factory called"))
    trainer = CVTrainer(
        outer_splitter=_EmptySplitter(),
        inner_valid=NoInnerValid(),
        pipeline_factory=pipeline_factory,
        estimator_factory=estimator_factory,
    )
    run_meta = RunMeta(
        lizyml_version="0.0.0",
        python_version=sys.version,
        deps_versions={},
        config_normalized={},
        config_version=1,
        run_id="no-folds",
        timestamp="2026-01-01T00:00:00",
    )
    with pytest.raises(LizyMLError) as caught:
        trainer.fit(X, y, data_fingerprint=compute(X), run_meta=run_meta)
    _assert_refusal(caught.value, "_EmptySplitter")
    pipeline_factory.assert_not_called()
    estimator_factory.assert_not_called()


def test_tune_no_folds_fails_both_trials() -> None:
    cfg = _purged_config(200)
    cfg["tuning"] = {
        "optuna": {
            "params": {"n_trials": 2},
            "space_mode": "replace",
            "space": {"learning_rate": {"type": "float", "low": 0.05, "high": 0.1}},
        }
    }
    with pytest.raises(LizyMLError) as caught:
        Model(cfg, data=_data()).tune()
    err = caught.value
    assert err.code is ErrorCode.TUNING_FAILED
    assert _MESSAGE in err.user_message
    states = err.context["trial_states"]
    assert states["trials"] == 2
    assert states["FAIL"] == 2


def test_purged_fit_no_folds_under_optimized_python() -> None:
    script = """
import json
from lizyml import Model
from lizyml.core.exceptions import LizyMLError
from tests.test_training.test_i497_no_folds import _data, _purged_config

try:
    Model(_purged_config(200)).fit(_data())
except LizyMLError as err:
    print(json.dumps({
        "code": err.code.value,
        "context": err.context,
        "message": err.user_message,
    }))
"""
    child = subprocess.run(
        [sys.executable, "-O", "-c", script],
        cwd=Path(__file__).resolve().parents[2],
        capture_output=True,
        text=True,
        check=False,
        timeout=60,
    )
    assert child.returncode == 0, child.stderr
    assert json.loads(child.stdout) == {
        "code": ErrorCode.CONFIG_INVALID.value,
        "context": _context("PurgedTimeSeriesSplitter"),
        "message": _MESSAGE,
    }


def test_purged_fit_one_fold_succeeds() -> None:
    result = Model(_purged_config(40)).fit(_data())
    assert len(result.models) == 1
