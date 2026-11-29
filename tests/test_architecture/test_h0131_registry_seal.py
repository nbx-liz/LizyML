"""H-0131 acceptance 1, 2, 3 and 5: the two registries are sealed schemas.

BLUEPRINT §2.1's concerns 3 (looking a class up while bypassing the registry
helpers) and 4 (rewriting a registration) are closed by construction for the
metric and calibrator registries: each is a literal schema, checked once when
its helper is imported and resolved into a read-only table only the helper's
public functions close over. These tests pin that construction. Every check
has a negative control that breaks the implementation (a monkeypatch, a
patched copy, or a break applied in a fresh process) and shows the check
fails; the bounds the Proposal leaves to review (closure cells, monkeypatched
modules, wrappers under an existing name) are out of scope here.
"""

from __future__ import annotations

import importlib
import json
import subprocess
import sys
import types
from collections.abc import Callable
from typing import Any

import pytest

from tests._registry_schema import (
    CALIBRATION_HELPER,
    CORE_REGISTRIES,
    METRIC_HELPER,
    REPO,
    closure_cells,
    load_copy,
    patched_source,
    schema_literal,
    shipped_schema,
)

# ---------------------------------------------------------------------------
# Acceptance 1: the old handles are gone
# ---------------------------------------------------------------------------

OLD_HANDLES = ("MetricRegistry", "CalibratorRegistry", "_Registry")
SEALED_MODULES = (
    "lizyml.core.registries",
    "lizyml.metrics",
    "lizyml.metrics.registry",
    "lizyml.calibration",
    "lizyml.calibration.registry",
)


def _assert_no_old_handle(modules: list[types.ModuleType]) -> None:
    for module in modules:
        for name in OLD_HANDLES:
            assert not hasattr(module, name), f"{module.__name__}.{name} exists"


def _sealed_modules() -> list[types.ModuleType]:
    return [importlib.import_module(name) for name in SEALED_MODULES]


def test_no_module_carries_an_old_registry_handle() -> None:
    _assert_no_old_handle(_sealed_modules())


@pytest.mark.parametrize("module_name", SEALED_MODULES)
@pytest.mark.parametrize("handle", OLD_HANDLES)
def test_control_a_restored_handle_is_caught(
    monkeypatch: pytest.MonkeyPatch, module_name: str, handle: str
) -> None:
    module = importlib.import_module(module_name)
    monkeypatch.setattr(module, handle, object(), raising=False)
    with pytest.raises(AssertionError):
        _assert_no_old_handle(_sealed_modules())


# ---------------------------------------------------------------------------
# Acceptance 2: the literal schemas and the startup check
# ---------------------------------------------------------------------------

METRIC_ROWS = (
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
CALIBRATOR_ROWS = (
    ("beta", "lizyml.calibration.beta", "BetaCalibrator"),
    ("isotonic", "lizyml.calibration.isotonic", "IsotonicCalibrator"),
    ("platt", "lizyml.calibration.platt", "PlattCalibrator"),
)


def test_the_metric_schema_is_the_measured_literal_in_order() -> None:
    assert shipped_schema(METRIC_HELPER) == METRIC_ROWS


def test_the_calibrator_schema_is_the_measured_literal_in_order() -> None:
    assert shipped_schema(CALIBRATION_HELPER) == CALIBRATOR_ROWS


def test_control_two_swapped_rows_are_caught() -> None:
    swapped = patched_source(
        METRIC_HELPER,
        [
            (
                '    ("auc", "lizyml.metrics.classification", "AUC"),\n'
                '    ("auc_pr", "lizyml.metrics.classification", "AUCPR"),\n',
                '    ("auc_pr", "lizyml.metrics.classification", "AUCPR"),\n'
                '    ("auc", "lizyml.metrics.classification", "AUC"),\n',
            )
        ],
    )
    with pytest.raises(AssertionError):
        assert schema_literal(swapped) == METRIC_ROWS


@pytest.mark.parametrize(
    "old,new",
    [
        # a row built by an expression
        (
            '    ("rmse", "lizyml.metrics.regression", "RMSE"),\n',
            '    ("rm" + "se", "lizyml.metrics.regression", "RMSE"),\n',
        ),
        # the whole schema built by an expression
        (
            '    ("mase", "lizyml.metrics.regression", "MASE"),\n)',
            '    ("mase", "lizyml.metrics.regression", "MASE"),\n) + ()',
        ),
    ],
)
def test_control_a_schema_built_by_an_expression_is_caught(old: str, new: str) -> None:
    with pytest.raises(AssertionError):
        schema_literal(patched_source(METRIC_HELPER, [(old, new)]))


def _fake_module(name: str, **attrs: Any) -> types.ModuleType:
    module = types.ModuleType(name)
    for attr, value in attrs.items():
        setattr(module, attr, value)
    return module


def _owned(cls: type, module: str, qualname: str) -> type:
    cls.__module__ = module
    cls.__qualname__ = qualname
    return cls


def _bad_cases() -> dict[str, tuple[Any, ...]]:
    """case -> (schema, modules, base, refused row, phrase): each trips one check."""
    from lizyml.metrics.base import BaseMetric

    inside = "lizyml.metrics._h0131_fake"
    outside = "lizyml.calibration._h0131_fake"
    good = _owned(type("Good", (BaseMetric,), {}), inside, "Good")
    plain = _owned(type("Plain", (), {}), inside, "Plain")
    stray = _owned(type("Stray", (BaseMetric,), {}), outside, "Stray")
    fake = _fake_module(inside, Good=good, Plain=plain, Alias=good)
    other = _fake_module(outside, Stray=stray)
    good_row = ("good", inside, "Good")
    cases: dict[str, tuple[Any, ...]] = {
        "duplicate_key": (
            (good_row, ("good", inside, "Good")),
            (fake,),
            "more than once",
        ),
        "outside_package": ((("stray", outside, "Stray"),), (other,), "outside"),
        "module_not_imported": (
            (("missing", "lizyml.metrics._h0131_missing", "Good"),),
            (fake,),
            "not among the modules",
        ),
        "unreachable_qualname": (
            (("nope", inside, "Nope"),),
            (fake,),
            "does not exist",
        ),
        "alias": ((("alias", inside, "Alias"),), (fake,), "is an alias"),
        "not_a_subclass": (
            (("plain", inside, "Plain"),),
            (fake,),
            "not a subclass of BaseMetric",
        ),
    }
    return {
        case: (schema, modules, BaseMetric, schema[-1], phrase)
        for case, (schema, modules, phrase) in cases.items()
    }


def _assert_refuses(check: Callable[..., Any], case: str) -> None:
    schema, modules, base, row, phrase = _bad_cases()[case]
    try:
        check("metrics", schema, modules=modules, base=base)
    except RuntimeError as err:
        message = str(err)
    except Exception as err:  # noqa: BLE001 - any other error is a failed check
        raise AssertionError(f"{type(err).__name__}, not RuntimeError") from err
    else:
        raise AssertionError(f"{case}: the schema was accepted")
    assert repr(row) in message, message
    assert phrase in message, message


BAD_CASES = (
    "duplicate_key",
    "outside_package",
    "module_not_imported",
    "unreachable_qualname",
    "alias",
    "not_a_subclass",
)

#: case -> the one check a broken copy of core/registries.py loses.
CHECK_REMOVED = {
    "duplicate_key": ("        if key in seen:\n", "        if False:\n"),
    "outside_package": (
        "        if not module_name.startswith(package):\n",
        "        if False:\n",
    ),
    "module_not_imported": ("        if module is None:\n", "        if False:\n"),
    "unreachable_qualname": (
        "        if not hasattr(module, qualname):\n",
        "        if False:\n",
    ),
    "alias": (
        'getattr(cls, "__module__", None) != module_name\n'
        '            or getattr(cls, "__qualname__", None) != qualname',
        "False",
    ),
    "not_a_subclass": (
        "        if not (isinstance(cls, type) and issubclass(cls, base)):\n",
        "        if False:\n",
    ),
}


@pytest.mark.parametrize("case", BAD_CASES)
def test_check_schema_refuses_the_row(case: str) -> None:
    from lizyml.core import registries

    _assert_refuses(registries.check_schema, case)


@pytest.mark.parametrize("case", BAD_CASES)
def test_control_each_check_removed_is_caught(case: str) -> None:
    copy = load_copy(CORE_REGISTRIES, [CHECK_REMOVED[case]])
    with pytest.raises(AssertionError):
        _assert_refuses(copy.check_schema, case)


def test_check_schema_accepts_a_sound_schema() -> None:
    from lizyml.core import registries

    schema, modules, base, _, _ = _bad_cases()["duplicate_key"]
    assert (
        registries.check_schema("metrics", schema[:1], modules=modules, base=base)
        is None
    )


#: (helper, the startup check's input broken, the startup check removed)
STARTUP_CHECKS = {
    "task_metrics": (
        METRIC_HELPER,
        ('"wape", "mase"]', '"wape"]'),
        ("    if task_keys != frozenset(classes):\n", "    if False:\n"),
    ),
    "not_implemented": (
        CALIBRATION_HELPER,
        ("= MappingProxyType({})", '= MappingProxyType({"platt": "not yet"})'),
        ("    if overlap:\n", "    if False:\n"),
    ),
}


def _assert_startup_refuses(path: Any, replacements: list[tuple[str, str]]) -> None:
    try:
        load_copy(path, replacements)
    except RuntimeError:
        return
    raise AssertionError("the helper started with an inconsistent table")


@pytest.mark.parametrize("check", sorted(STARTUP_CHECKS))
def test_the_helper_refuses_to_start_on_an_inconsistent_table(check: str) -> None:
    path, broken, _ = STARTUP_CHECKS[check]
    _assert_startup_refuses(path, [broken])


@pytest.mark.parametrize("check", sorted(STARTUP_CHECKS))
def test_control_the_startup_check_removed_is_caught(check: str) -> None:
    path, broken, removed = STARTUP_CHECKS[check]
    with pytest.raises(AssertionError):
        _assert_startup_refuses(path, [broken, removed])


# ---------------------------------------------------------------------------
# Acceptance 3: no handle is reachable by name
# ---------------------------------------------------------------------------

_PROBE = """
import json, sys
import lizyml
mods = {}
for name in %(modules)r:
    __import__(name)
    mods[name] = sys.modules[name]
exec(%(brk)r)
out = {
    name: sorted(n for n in vars(m) if not (n.startswith("__") and n.endswith("__")))
    for name, m in mods.items()
}
helpers = {"lizyml.metrics.registry": ("get_metric", "get_metrics_for_task",
    "metric_names", "parse_metric_entry", "parse_metric_entries", "_build"),
    "lizyml.calibration.registry": ("get_calibrator", "calibrator_names",
    "validate_calibrator_params", "_build")}
attrs = {}
for name, functions in helpers.items():
    for fn in functions:
        attrs[name + "." + fn] = sorted(vars(getattr(mods[name], fn)))
print(json.dumps({"names": out, "attrs": attrs, "file": lizyml.__file__}))
"""

EXPECTED_NAMES: dict[str, set[str]] = {
    "lizyml.core.registries": {"annotations", "ModuleType", "check_schema"},
    "lizyml.metrics.registry": {
        "annotations",
        "TYPE_CHECKING",
        "Any",
        "Literal",
        "MappingProxyType",
        "ErrorCode",
        "LizyMLError",
        "BaseMetric",
        "TaskType",
        "MetricEntry",
        "_SCHEMA",
        "_TASK_METRICS",
        "parse_metric_entry",
        "parse_metric_entries",
        "_build",
        "get_metric",
        "get_metrics_for_task",
        "metric_names",
    },
    "lizyml.calibration.registry": {
        "annotations",
        "TYPE_CHECKING",
        "Any",
        "MappingProxyType",
        "BaseCalibratorAdapter",
        "ErrorCode",
        "LizyMLError",
        "_SCHEMA",
        "_build",
        "get_calibrator",
        "calibrator_names",
        "validate_calibrator_params",
    },
    # The public names, plus the submodules loaded by this import.
    "lizyml.metrics": {
        "BaseMetric",
        "RMSE",
        "MAE",
        "R2",
        "RMSLE",
        "MAPE",
        "HuberLoss",
        "SMAPE",
        "WAPE",
        "MASE",
        "LogLoss",
        "AUC",
        "AUCPR",
        "F1",
        "Accuracy",
        "Brier",
        "ECE",
        "PrecisionAtK",
        "MetricEntry",
        "get_metric",
        "get_metrics_for_task",
        "parse_metric_entry",
        "parse_metric_entries",
        "base",
        "classification",
        "regression",
        "registry",
    },
    "lizyml.calibration": {
        "BaseCalibratorAdapter",
        "BetaCalibrator",
        "CalibrationResult",
        "IsotonicCalibrator",
        "PlattCalibrator",
        "cross_fit_calibrate",
        "get_calibrator",
        "base",
        "beta",
        "cross_fit",
        "isotonic",
        "platt",
        "registry",
        "_optimizer",
    },
}


def _probe(brk: str = "") -> dict[str, Any]:
    code = _PROBE % {"modules": SEALED_MODULES, "brk": brk}
    done = subprocess.run(
        [sys.executable, "-c", code],
        cwd=REPO,
        capture_output=True,
        text=True,
        timeout=300,
        check=False,
    )
    assert done.returncode == 0, done.stderr
    result: dict[str, Any] = json.loads(done.stdout.strip().splitlines()[-1])
    assert result["file"] == str(REPO / "lizyml" / "__init__.py"), result["file"]
    return result


def _assert_sealed_names(seen: dict[str, Any]) -> None:
    names = {name: set(found) for name, found in seen["names"].items()}
    assert names == EXPECTED_NAMES
    for function, attrs in seen["attrs"].items():
        assert attrs == [], f"{function} carries attributes {attrs}"


def test_the_five_modules_hold_only_the_declared_names() -> None:
    _assert_sealed_names(_probe())


@pytest.mark.parametrize(
    "brk",
    [
        # a handle added to a helper under a new name
        "import lizyml.metrics.registry as r; r.classes_by_key = {}",
        # a table added to a package under a new name
        "import lizyml.calibration as c; c.calibrator_classes = {}",
        # an attribute hung on a helper function
        "import lizyml.metrics.registry as r; r.get_metric.lookup = {}",
        "import lizyml.calibration.registry as r; r._build.lookup = {}",
    ],
)
def test_control_a_new_handle_is_caught(brk: str) -> None:
    seen = _probe(brk)
    with pytest.raises(AssertionError):
        _assert_sealed_names(seen)


def _real_schema_inputs() -> list[tuple[str, Any, tuple[types.ModuleType, ...], type]]:
    from lizyml.calibration.base import BaseCalibratorAdapter
    from lizyml.metrics.base import BaseMetric

    out = []
    for category, path, base in (
        ("metrics", METRIC_HELPER, BaseMetric),
        ("calibration", CALIBRATION_HELPER, BaseCalibratorAdapter),
    ):
        schema = shipped_schema(path)
        modules = tuple(
            importlib.import_module(name) for name in sorted({row[1] for row in schema})
        )
        out.append((category, schema, modules, base))
    return out


def _assert_check_returns_nothing(check: Callable[..., Any]) -> None:
    for category, schema, modules, base in _real_schema_inputs():
        assert check(category, schema, modules=modules, base=base) is None


def test_check_schema_returns_nothing_for_the_shipped_schemas() -> None:
    from lizyml.core import registries

    _assert_check_returns_nothing(registries.check_schema)


def test_control_a_check_returning_its_table_is_caught(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from lizyml.core import registries

    real = registries.check_schema

    def leaking(category: str, schema: Any, **kwargs: Any) -> Any:
        real(category, schema, **kwargs)
        return {row[0]: row for row in schema}

    monkeypatch.setattr(registries, "check_schema", leaking)
    with pytest.raises(AssertionError):
        _assert_check_returns_nothing(registries.check_schema)


# ---------------------------------------------------------------------------
# Acceptance 5: the registrations cannot be rewritten
# ---------------------------------------------------------------------------


def _metric_helper() -> types.ModuleType:
    return importlib.import_module("lizyml.metrics.registry")


def _calibration_helper() -> types.ModuleType:
    return importlib.import_module("lizyml.calibration.registry")


_FOREIGN_SCHEMA = (("rmse", "lizyml.metrics.regression", "RMSE"),)


def _assert_schema_swap_changes_nothing(
    monkeypatch: pytest.MonkeyPatch,
    helper: types.ModuleType,
    names_fn: str,
    build_fn: str,
    probe_key: str,
) -> None:
    names = getattr(helper, names_fn)()
    built = type(getattr(helper, build_fn)(probe_key))
    monkeypatch.setattr(helper, "_SCHEMA", _FOREIGN_SCHEMA)
    assert getattr(helper, names_fn)() == names
    assert type(getattr(helper, build_fn)(probe_key)) is built


def test_swapping_the_metric_schema_after_sealing_changes_nothing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _assert_schema_swap_changes_nothing(
        monkeypatch, _metric_helper(), "metric_names", "get_metric", "logloss"
    )


def test_swapping_the_calibrator_schema_after_sealing_changes_nothing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _assert_schema_swap_changes_nothing(
        monkeypatch, _calibration_helper(), "calibrator_names", "get_calibrator", "beta"
    )


_READS_SCHEMA_PER_CALL = (
    "        return names\n",
    "        return tuple(row[0] for row in _SCHEMA)\n",
)


@pytest.mark.parametrize(
    "path,names_fn,build_fn,probe_key",
    [
        (METRIC_HELPER, "metric_names", "get_metric", "logloss"),
        (CALIBRATION_HELPER, "calibrator_names", "get_calibrator", "beta"),
    ],
)
def test_control_a_helper_reading_the_schema_per_call_is_caught(
    monkeypatch: pytest.MonkeyPatch,
    path: Any,
    names_fn: str,
    build_fn: str,
    probe_key: str,
) -> None:
    copy = load_copy(path, [_READS_SCHEMA_PER_CALL])
    with pytest.raises(AssertionError):
        _assert_schema_swap_changes_nothing(
            monkeypatch, copy, names_fn, build_fn, probe_key
        )


def _assert_metric_tables_sealed(helper: types.ModuleType) -> None:
    cells = closure_cells(helper.get_metric)
    assert type(cells["classes"]) is types.MappingProxyType
    assert type(helper._TASK_METRICS) is types.MappingProxyType
    assert helper._TASK_METRICS, "the task table is empty"
    for task, keys in helper._TASK_METRICS.items():
        assert type(keys) is frozenset, task


def _assert_calibrator_tables_sealed(helper: types.ModuleType) -> None:
    cells = closure_cells(helper.get_calibrator)
    assert type(cells["classes"]) is types.MappingProxyType
    assert type(cells["_NOT_IMPLEMENTED"]) is types.MappingProxyType
    assert "_NOT_IMPLEMENTED" not in vars(helper)


def test_the_metric_tables_are_read_only() -> None:
    _assert_metric_tables_sealed(_metric_helper())


def test_the_calibrator_tables_are_read_only() -> None:
    _assert_calibrator_tables_sealed(_calibration_helper())


@pytest.mark.parametrize(
    "old,new",
    [
        (
            "    classes: MappingProxyType[str, type[BaseMetric]] = "
            "MappingProxyType(\n",
            "    classes: dict[str, type[BaseMetric]] = dict(\n",
        ),
        (
            "_TASK_METRICS: MappingProxyType[TaskType, frozenset[str]] = "
            "MappingProxyType(\n",
            "_TASK_METRICS: dict[TaskType, frozenset[str]] = dict(\n",
        ),
        ('"multiclass": frozenset(', '"multiclass": set('),
    ],
)
def test_control_a_mutable_metric_table_is_caught(old: str, new: str) -> None:
    copy = load_copy(METRIC_HELPER, [(old, new)])
    with pytest.raises(AssertionError):
        _assert_metric_tables_sealed(copy)


@pytest.mark.parametrize(
    "old,new",
    [
        (
            "    classes: MappingProxyType[str, type[BaseCalibratorAdapter]] = "
            "MappingProxyType(\n",
            "    classes: dict[str, type[BaseCalibratorAdapter]] = dict(\n",
        ),
        (
            "_NOT_IMPLEMENTED: MappingProxyType[str, str] = MappingProxyType({})",
            "_NOT_IMPLEMENTED: dict[str, str] = dict({})",
        ),
    ],
)
def test_control_a_mutable_calibrator_table_is_caught(old: str, new: str) -> None:
    copy = load_copy(CALIBRATION_HELPER, [(old, new)])
    with pytest.raises(AssertionError):
        _assert_calibrator_tables_sealed(copy)


def test_control_not_implemented_back_in_the_namespace_is_caught(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    helper = _calibration_helper()
    monkeypatch.setattr(helper, "_NOT_IMPLEMENTED", {}, raising=False)
    with pytest.raises(AssertionError):
        _assert_calibrator_tables_sealed(helper)
