"""H-0131 acceptance 4, 6 and 8: what the sealed helpers return and still do.

Sealing the registries changes where the table lives, not what the helpers
answer: the same instances, the same error codes and messages (the order of
``Available:`` included), construction before the task check, and the same
classes inside saved artifacts. The Facade's calibration preflight is the one
deliberate change: an unregistered method is ``CALIBRATION_NOT_SUPPORTED``
instead of a raw ``KeyError``. Each check has a negative control that breaks
the implementation and shows the check fails.
"""

from __future__ import annotations

import importlib
import json
import pickle
import shutil
import subprocess
import sys
import types
from pathlib import Path
from typing import Any

import pytest

from lizyml.core.exceptions import ErrorCode, LizyMLError
from tests._registry_schema import (
    CALIBRATION_HELPER,
    CALIBRATOR_ROWS,
    METRIC_HELPER,
    METRIC_ROWS,
    REPO,
    TASK_PAIRS,
    load_copy,
    patched_source,
    shipped_schema,
)


def _metrics() -> types.ModuleType:
    return importlib.import_module("lizyml.metrics.registry")


def _calibration() -> types.ModuleType:
    return importlib.import_module("lizyml.calibration.registry")


def _row_class(row: tuple[str, str, str]) -> type:
    return getattr(importlib.import_module(row[1]), row[2])  # type: ignore[no-any-return]


# ---------------------------------------------------------------------------
# Acceptance 4: the shape of what the helpers return
# ---------------------------------------------------------------------------


def _assert_metric_returns(helper: types.ModuleType) -> None:
    from lizyml.metrics.base import BaseMetric

    one = helper.get_metric("rmse")
    assert isinstance(one, BaseMetric) and not isinstance(one, type)
    many = helper.get_metrics_for_task(["rmse", "mae"], "regression")
    assert type(many) is list and len(many) == 2
    assert all(isinstance(m, BaseMetric) and not isinstance(m, type) for m in many)
    names = helper.metric_names()
    assert type(names) is tuple and names
    assert all(type(name) is str for name in names)


def _assert_calibrator_returns(helper: types.ModuleType) -> None:
    from lizyml.calibration.base import BaseCalibratorAdapter

    one = helper.get_calibrator("platt")
    assert isinstance(one, BaseCalibratorAdapter) and not isinstance(one, type)
    assert helper.validate_calibrator_params("platt", {}) is None
    names = helper.calibrator_names()
    assert type(names) is tuple and names
    assert all(type(name) is str for name in names)


def _spy_on(cls: type, calls: dict[str, int], mp: pytest.MonkeyPatch) -> None:
    """Count *cls*'s constructions and its ``validate_params`` calls."""
    real_init = cls.__init__
    real_validate = cls.__dict__["validate_params"].__func__

    def init(self: Any, *args: Any, **kwargs: Any) -> None:
        calls["init"] += 1
        real_init(self, *args, **kwargs)

    def validate(klass: type, params: dict[str, Any]) -> None:
        calls["validate"] += 1
        real_validate(klass, params)

    mp.setattr(cls, "__init__", init)
    mp.setattr(cls, "validate_params", classmethod(validate))


def _assert_validates_without_building(
    helper: types.ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Policy 3: the class validator runs, and no calibrator is constructed."""
    for row in shipped_schema(CALIBRATION_HELPER):
        calls = {"init": 0, "validate": 0}
        with monkeypatch.context() as mp:
            _spy_on(_row_class(row), calls, mp)
            assert helper.validate_calibrator_params(row[0], {}) is None
        assert calls == {"init": 0, "validate": 1}, (row, calls)


def test_validate_calibrator_params_builds_no_calibrator(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _assert_validates_without_building(_calibration(), monkeypatch)


def test_control_validation_through_a_built_calibrator_is_caught(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    copy = load_copy(
        CALIBRATION_HELPER,
        [
            (
                "        resolve(name).validate_params(params)\n",
                "        get_calibrator(name, params)\n",
            )
        ],
    )
    with pytest.raises(AssertionError):
        _assert_validates_without_building(copy, monkeypatch)


def test_the_metric_helpers_return_instances_and_names() -> None:
    _assert_metric_returns(_metrics())


def test_the_calibrator_helpers_return_instances_names_and_none() -> None:
    _assert_calibrator_returns(_calibration())


def _leak_class(real: Any) -> Any:
    def leaking(*args: Any, **kwargs: Any) -> Any:
        value = real(*args, **kwargs)
        if isinstance(value, list):
            return [type(v) for v in value]
        if isinstance(value, tuple):
            return (*value, int)
        return type(value) if value is not None else int

    return leaking


@pytest.mark.parametrize(
    "function", ["get_metric", "get_metrics_for_task", "metric_names"]
)
def test_control_a_metric_helper_returning_a_class_is_caught(
    monkeypatch: pytest.MonkeyPatch, function: str
) -> None:
    helper = _metrics()
    monkeypatch.setattr(helper, function, _leak_class(getattr(helper, function)))
    with pytest.raises(AssertionError):
        _assert_metric_returns(helper)


@pytest.mark.parametrize(
    "function", ["get_calibrator", "validate_calibrator_params", "calibrator_names"]
)
def test_control_a_calibrator_helper_returning_a_class_is_caught(
    monkeypatch: pytest.MonkeyPatch, function: str
) -> None:
    helper = _calibration()
    monkeypatch.setattr(helper, function, _leak_class(getattr(helper, function)))
    with pytest.raises(AssertionError):
        _assert_calibrator_returns(helper)


def _assert_parse_returns(helper: types.ModuleType) -> None:
    name, kwargs = helper.parse_metric_entry("rmse")
    assert (name, kwargs) == ("rmse", {}) and type(kwargs) is dict
    _, again = helper.parse_metric_entry("rmse")
    assert again is not kwargs, "a name-only entry shares one empty dict"
    given = {"k": 5}
    name, kwargs = helper.parse_metric_entry({"precision_at_k": given})
    assert name == "precision_at_k" and kwargs is given
    mixed = helper.parse_metric_entries(["auc", {"precision_at_k": given}])
    assert type(mixed) is list and len(mixed) == 2
    assert mixed[0] == ("auc", {}) and mixed[1][0] == "precision_at_k"
    assert mixed[1][1] is given


def test_parse_returns_the_callers_kwargs_or_a_new_empty_dict() -> None:
    _assert_parse_returns(_metrics())


def test_control_parse_copying_the_kwargs_is_caught(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    helper = _metrics()
    real = helper.parse_metric_entry

    def copying(entry: Any) -> tuple[str, dict[str, Any]]:
        name, kwargs = real(entry)
        return name, dict(kwargs)

    monkeypatch.setattr(helper, "parse_metric_entry", copying)
    with pytest.raises(AssertionError):
        _assert_parse_returns(helper)


# ---------------------------------------------------------------------------
# Acceptance 6: the behaviour is unchanged
# ---------------------------------------------------------------------------


def test_every_metric_key_builds_its_schema_class() -> None:
    helper = _metrics()
    rows = shipped_schema(METRIC_HELPER)
    assert len(rows) == 17
    for row in rows:
        assert type(helper.get_metric(row[0])) is _row_class(row), row
    k_row = next(row for row in rows if row[0] == "precision_at_k")
    assert type(helper.get_metric("precision_at_k", k=5)) is _row_class(k_row)


def test_every_calibrator_key_builds_its_schema_class() -> None:
    helper = _calibration()
    rows = shipped_schema(CALIBRATION_HELPER)
    assert len(rows) == 3
    for row in rows:
        assert type(helper.get_calibrator(row[0])) is _row_class(row), row


def _assert_baseline_task_pairs(helper: types.ModuleType) -> None:
    """The 23 measured pairs pass, and the task table declares exactly them."""
    classes = {row[0]: _row_class(row) for row in shipped_schema(METRIC_HELPER)}
    assert len(TASK_PAIRS) == 23
    for task, key in sorted(TASK_PAIRS):
        try:
            built = helper.get_metrics_for_task([key], task)
        except LizyMLError as err:
            raise AssertionError(f"{(task, key)} refused: {err}") from err
        assert [type(m) for m in built] == [classes[key]], (task, key)
    declared = {
        (task, key) for task, keys in helper._TASK_METRICS.items() for key in keys
    }
    assert declared == TASK_PAIRS, sorted(declared ^ TASK_PAIRS)


def test_every_task_and_key_pair_passes_the_task_check() -> None:
    _assert_baseline_task_pairs(_metrics())


def test_control_a_same_count_substitution_is_caught() -> None:
    """Multiclass ``brier`` swapped for ``ece``: still 23 pairs, still 17 keys."""
    copy = load_copy(
        METRIC_HELPER,
        [
            (
                '["logloss", "f1", "accuracy", "auc", "auc_pr", "brier"]',
                '["logloss", "f1", "accuracy", "auc", "auc_pr", "ece"]',
            )
        ],
    )
    assert sum(len(keys) for keys in copy._TASK_METRICS.values()) == 23
    with pytest.raises(AssertionError):
        _assert_baseline_task_pairs(copy)


#: The messages measured at develop 4b3ca6a (docs/audits/2026-11-i366/helper_reach.out).
UNKNOWN_METRIC = (
    "Metric 'nope' is not registered. Available: ['logloss', 'auc', 'auc_pr', "
    "'f1', 'accuracy', 'brier', 'ece', 'precision_at_k', 'rmse', 'mae', 'r2', "
    "'rmsle', 'mape', 'huber', 'smape', 'wape', 'mase']"
)
UNKNOWN_CALIBRATOR = "Unknown calibration method: 'nope'."


def _assert_unknown_messages(metrics: types.ModuleType) -> None:
    with pytest.raises(LizyMLError) as err:
        metrics.get_metric("nope")
    assert err.value.code is ErrorCode.UNSUPPORTED_METRIC
    assert err.value.user_message == UNKNOWN_METRIC


def test_an_unknown_metric_message_is_unchanged() -> None:
    _assert_unknown_messages(_metrics())


def test_an_unknown_calibrator_is_refused_alike_by_both_calibrator_helpers() -> None:
    helper = _calibration()
    for call in (
        lambda: helper.get_calibrator("nope"),
        lambda: helper.validate_calibrator_params("nope", {"tol": 1e-7}),
    ):
        with pytest.raises(LizyMLError) as err:
            call()
        assert err.value.code is ErrorCode.CALIBRATION_NOT_SUPPORTED
        assert err.value.user_message == UNKNOWN_CALIBRATOR
        assert err.value.context == {"method": "nope"}


def test_control_a_reordered_available_list_is_caught() -> None:
    copy = load_copy(
        METRIC_HELPER, [("Available: {list(names)}", "Available: {sorted(names)}")]
    )
    with pytest.raises(AssertionError):
        _assert_unknown_messages(copy)


def _assert_construction_before_task(helper: types.ModuleType) -> None:
    with pytest.raises(LizyMLError) as invalid:
        helper.get_metrics_for_task(["auc"], "regression")
    assert invalid.value.code is ErrorCode.UNSUPPORTED_METRIC
    with pytest.raises(LizyMLError) as bad_args:
        helper.get_metric("precision_at_k", k=0)
    assert bad_args.value.code is ErrorCode.CONFIG_INVALID
    with pytest.raises(LizyMLError) as both:
        helper.get_metrics_for_task([{"precision_at_k": {"k": 0}}], "regression")
    assert both.value.code is ErrorCode.CONFIG_INVALID


def test_construction_is_checked_before_the_task() -> None:
    _assert_construction_before_task(_metrics())


def test_control_the_task_checked_first_is_caught() -> None:
    copy = load_copy(
        METRIC_HELPER,
        [
            (
                "            metric = get_metric(name, **kwargs)\n"
                "            if name not in valid_for_task:\n",
                "            if name not in valid_for_task:\n",
            ),
            (
                "            metrics.append(metric)\n",
                "            metrics.append(get_metric(name, **kwargs))\n",
            ),
        ],
    )
    with pytest.raises(AssertionError):
        _assert_construction_before_task(copy)


def test_the_names_are_in_schema_order() -> None:
    assert _metrics().metric_names() == tuple(
        row[0] for row in shipped_schema(METRIC_HELPER)
    )
    assert _calibration().calibrator_names() == ("beta", "isotonic", "platt")


# --- The Facade's preflight ---------------------------------------------------


class _CalibrationCfg:
    """The two attributes the preflight reads."""

    def __init__(self, method: str, params: dict[str, Any] | None) -> None:
        self.method = method
        self.params = params


#: Measured at b98a834 through ``Model.fit`` and the preflight alike.
PLATT_UNKNOWN = (
    "calibration.params for calibrator 'platt': 'nope_param' is not an accepted "
    "setting. Accepted: ['bounds', 'method', 'options', 'target_smoothing', "
    "'tol', 'x0']."
)


def test_an_unknown_platt_param_is_refused_as_before() -> None:
    from lizyml.core._model_factories import check_calibration_param_names

    with pytest.raises(LizyMLError) as err:
        check_calibration_param_names(_CalibrationCfg("platt", {"nope_param": 1}))
    assert err.value.code is ErrorCode.CONFIG_INVALID
    assert err.value.user_message == PLATT_UNKNOWN


def _built_config_with_method(method: str) -> Any:
    from lizyml.config.schema import CalibrationConfig, LizyMLConfig
    from tests._helpers import make_config

    raw = make_config("binary", calibration="platt", calibration_params={"tol": 1e-7})
    cfg = LizyMLConfig.model_validate(raw)
    unchecked = CalibrationConfig.model_construct(
        method=method, n_splits=cfg.calibration.n_splits, params={"tol": 1e-7}
    )
    return cfg.model_copy(update={"calibration": unchecked})


def test_a_built_config_naming_no_calibrator_is_refused_before_training() -> None:
    from lizyml import Model
    from tests._helpers import make_binary_df
    from tests._train_spy import record_lightgbm_calls

    cfg = _built_config_with_method("nope")
    assert cfg.calibration.method == "nope" and cfg.calibration.params
    with record_lightgbm_calls() as seen, pytest.raises(LizyMLError) as err:
        Model(cfg, data=make_binary_df()).fit()
    assert err.value.code is ErrorCode.CALIBRATION_NOT_SUPPORTED
    assert err.value.user_message == "Unknown calibration method: 'nope'."
    assert not seen["train_params"], "LightGBM trained before the refusal"


# --- Startup at import time ---------------------------------------------------

_COUNT_PROBE = """
import importlib.util, json, os, sys
sys.path.insert(0, %(root)r)
for third_party in ("numpy", "pandas", "scipy", "sklearn", "lightgbm", "optuna"):
    try:  # imported first only so profiling the lizyml import stays cheap
        __import__(third_party)
    except ImportError:
        pass
spec = importlib.util.find_spec("lizyml")
target = os.path.realpath(
    os.path.join(spec.submodule_search_locations[0], "core", "registries.py")
)
counts = {}
schemas = {}
def profile(frame, event, arg):
    code = frame.f_code
    if event == "call" and code.co_name == "check_schema" and (
        os.path.realpath(code.co_filename) == target
    ):
        args = frame.f_locals
        category = args.get("category")
        counts[category] = counts.get(category, 0) + 1
        schemas.setdefault(category, []).append(
            [list(row) for row in args.get("schema", ())]
        )
sys.setprofile(profile)
importlib.import_module(%(first)r)
helpers = {"metrics": "lizyml.metrics.registry",
           "calibration": "lizyml.calibration.registry"}
loaded = sorted(c for c, name in helpers.items() if name in sys.modules)
at_import = dict(counts)
schemas_at_import = {c: list(s) for c, s in schemas.items()}
import lizyml.metrics.registry as m, lizyml.calibration.registry as c
sizes = {"metric_names": len(m.metric_names()),
         "calibrator_names": len(c.calibrator_names())}
m.get_metric("rmse"); c.get_calibrator("platt")
sys.setprofile(None)
import lizyml
print(json.dumps({"file": lizyml.__file__, "loaded": loaded,
                  "at_import": at_import, "after_calls": counts, "sizes": sizes,
                  "schemas_at_import": schemas_at_import}))
"""

FIRST_IMPORTS = (
    "lizyml",
    "lizyml.metrics.regression",
    "lizyml.metrics.registry",
    "lizyml.calibration.platt",
    "lizyml.calibration.registry",
)


def _count_startups(root: Path, first: str) -> dict[str, Any]:
    done = subprocess.run(
        [sys.executable, "-c", _COUNT_PROBE % {"root": str(root), "first": first}],
        cwd=root,
        capture_output=True,
        text=True,
        timeout=600,
        check=False,
    )
    assert done.returncode == 0, done.stderr
    seen: dict[str, Any] = json.loads(done.stdout.strip().splitlines()[-1])
    assert Path(seen["file"]).resolve().is_relative_to((root / "lizyml").resolve())
    return seen


def _assert_started_at_import(seen: dict[str, Any], first: str) -> None:
    loaded = seen["loaded"]
    assert "metrics" in loaded, "importing lizyml always loads the metric helper"
    if first.startswith("lizyml.calibration"):
        assert "calibration" in loaded
    assert seen["at_import"] == dict.fromkeys(loaded, 1), seen
    # Each call validates the shipped schema, not some other tuple (`()` included).
    shipped = {"metrics": METRIC_ROWS, "calibration": CALIBRATOR_ROWS}
    assert seen["schemas_at_import"] == {
        category: [[list(row) for row in shipped[category]]] for category in loaded
    }, seen["schemas_at_import"]
    assert seen["after_calls"] == {"metrics": 1, "calibration": 1}, seen
    assert seen["sizes"] == {"metric_names": 17, "calibrator_names": 3}


@pytest.mark.parametrize("first", FIRST_IMPORTS)
def test_each_helper_checks_its_schema_once_at_import(first: str) -> None:
    _assert_started_at_import(_count_startups(REPO, first), first)


_LAZY_BUILD = (
    "get_metric, get_metrics_for_task, metric_names = _build()\n",
    "def get_metric(*a, **k):\n    return _build()[0](*a, **k)\n"
    "def get_metrics_for_task(*a, **k):\n    return _build()[1](*a, **k)\n"
    "def metric_names():\n    return _build()[2]()\n",
)


def _patched_tree(tmp_path: Path, helper: Path, change: tuple[str, str]) -> Path:
    """A copy of ``lizyml/`` whose *helper* has *change* applied."""
    root = tmp_path / "copy"
    root.mkdir()
    shutil.copytree(
        REPO / "lizyml",
        root / "lizyml",
        ignore=shutil.ignore_patterns("__pycache__"),
    )
    target = root / helper.relative_to(REPO)
    target.write_text(patched_source(helper, [change]), encoding="utf-8")
    return root


def test_control_a_helper_built_on_first_call_is_caught(tmp_path: Path) -> None:
    root = _patched_tree(tmp_path, METRIC_HELPER, _LAZY_BUILD)
    seen = _count_startups(root, "lizyml")
    with pytest.raises(AssertionError):
        _assert_started_at_import(seen, "lizyml")


#: helper -> its startup call with the shipped schema replaced by ``()``.
_EMPTY_SCHEMA = {
    "metrics": (
        METRIC_HELPER,
        ('check_schema("metrics", _SCHEMA,', 'check_schema("metrics", (),'),
    ),
    "calibration": (
        CALIBRATION_HELPER,
        ('check_schema("calibration", _SCHEMA,', 'check_schema("calibration", (),'),
    ),
}


@pytest.mark.parametrize("category", sorted(_EMPTY_SCHEMA))
def test_control_a_helper_checking_an_empty_schema_is_caught(
    tmp_path: Path, category: str
) -> None:
    """Call counts and name totals stay the same; only the schema argument shows it."""
    helper, change = _EMPTY_SCHEMA[category]
    root = _patched_tree(tmp_path, helper, change)
    first = "lizyml.calibration.registry"
    seen = _count_startups(root, first)
    assert seen["sizes"] == {"metric_names": 17, "calibrator_names": 3}
    with pytest.raises(AssertionError):
        _assert_started_at_import(seen, first)


#: helper -> a shipped row changed to an alias its module also binds.
_ALIASED_ROW = {
    "metrics": (
        METRIC_HELPER,
        ("huber", "lizyml.metrics.regression", "BaseMetric"),
        '("huber", "lizyml.metrics.regression", "HuberLoss")',
    ),
    "calibration": (
        CALIBRATION_HELPER,
        ("platt", "lizyml.calibration.platt", "BaseCalibratorAdapter"),
        '("platt", "lizyml.calibration.platt", "PlattCalibrator")',
    ),
}


def _assert_aliased_row_refused(
    helper: Path, row: tuple[str, str, str], replacements: list[tuple[str, str]]
) -> None:
    try:
        load_copy(helper, replacements)
    except RuntimeError as err:
        assert repr(row) in str(err) and "is an alias" in str(err), err
        return
    raise AssertionError(f"{row} reached the sealed table")


@pytest.mark.parametrize("category", sorted(_ALIASED_ROW))
def test_a_helper_with_an_aliased_row_refuses_to_start(category: str) -> None:
    helper, row, shipped = _ALIASED_ROW[category]
    _assert_aliased_row_refused(helper, row, [(shipped, repr(row))])


@pytest.mark.parametrize("category", sorted(_ALIASED_ROW))
def test_control_an_aliased_row_with_an_empty_schema_checked_is_caught(
    category: str,
) -> None:
    helper, row, shipped = _ALIASED_ROW[category]
    with pytest.raises(AssertionError):
        _assert_aliased_row_refused(
            helper, row, [(shipped, repr(row)), _EMPTY_SCHEMA[category][1]]
        )


# ---------------------------------------------------------------------------
# Acceptance 8: saved artifacts still load, from the same definition modules
# ---------------------------------------------------------------------------

CALIBRATION_PICKLE = (
    REPO / "tests" / "test_architecture" / "data" / "calibration_result_e8b4c4e.pkl"
)
PLATT_ARTIFACT = REPO / "tests" / "test_persistence" / "data" / "v0_17_1_platt"


def _load_old_pickle() -> Any:
    return pickle.loads(CALIBRATION_PICKLE.read_bytes())  # noqa: S301 - fixture


def test_the_old_calibration_pickle_loads_its_platt_calibrator() -> None:
    from lizyml.calibration.platt import PlattCalibrator

    assert type(_load_old_pickle().c_final) is PlattCalibrator


@pytest.mark.filterwarnings("ignore")
def test_the_old_platt_artifact_loads() -> None:
    from lizyml import Model

    assert Model.load(PLATT_ARTIFACT / "artifact") is not None


def test_control_the_pickle_with_its_definition_module_hidden_fails(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setitem(sys.modules, "lizyml.calibration.platt", None)
    with pytest.raises(ImportError):
        _load_old_pickle()


@pytest.mark.filterwarnings("ignore")
def test_control_the_artifact_with_its_definition_module_hidden_fails(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from lizyml import Model

    monkeypatch.setitem(sys.modules, "lizyml.calibration.platt", None)
    try:
        Model.load(PLATT_ARTIFACT / "artifact")
    except ImportError:
        return
    except LizyMLError as err:
        assert err.code is ErrorCode.DESERIALIZATION_FAILED, err
        return
    raise AssertionError("the artifact loaded without its definition module")
