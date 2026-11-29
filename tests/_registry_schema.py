"""Instruments for the H-0131 registry tests: the shipped schemas and broken copies.

The two registries are literal schemas, ``_SCHEMA`` in
``lizyml/metrics/registry.py`` and ``lizyml/calibration/registry.py``. Tests
read them from the source, not from the running module, so a schema built by
an expression is refused instead of evaluated (acceptance 2), and the moved
population tests compare what they iterate against the declaration itself
(acceptance 7).

Negative controls break the implementation in a copy: :func:`patched_source`
applies exact text replacements to a module's source, and :func:`load_copy`
executes the result as a new, unregistered module. A replacement whose target
does not occur exactly once raises :class:`PatchTargetError`, which is not an
``AssertionError``: a control expecting an assertion failure cannot pass
because the code it meant to break has moved.
"""

from __future__ import annotations

import ast
import itertools
import types
from collections.abc import Callable
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[1]
CORE_REGISTRIES = REPO / "lizyml" / "core" / "registries.py"
METRIC_HELPER = REPO / "lizyml" / "metrics" / "registry.py"
CALIBRATION_HELPER = REPO / "lizyml" / "calibration" / "registry.py"

#: The rows each registry held at develop 4b3ca6a, before H-0131, in their
#: registration order (acceptance 2): docs/audits/2026-11-i366/registry_census.out
#: for the rows, helper_reach.out for the order.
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

#: The 23 (task, metric) pairs ``get_metrics_for_task([key], task)`` accepted at
#: develop 4b3ca6a, before H-0131 (docs/audits/2026-11-i366/helper_reach.out).
#: Written out, not derived from ``_TASK_METRICS``, so a change to that table is
#: compared with the baseline instead of with itself.
TASK_PAIRS = frozenset(
    {
        *(
            ("regression", key)
            for key in (
                "huber",
                "mae",
                "mape",
                "mase",
                "r2",
                "rmse",
                "rmsle",
                "smape",
                "wape",
            )
        ),
        *(
            ("binary", key)
            for key in (
                "accuracy",
                "auc",
                "auc_pr",
                "brier",
                "ece",
                "f1",
                "logloss",
                "precision_at_k",
            )
        ),
        *(
            ("multiclass", key)
            for key in ("accuracy", "auc", "auc_pr", "brier", "f1", "logloss")
        ),
    }
)

_copies = itertools.count()


class PatchTargetError(LookupError):
    """A negative control's replacement target is missing or ambiguous."""


def schema_literal(source: str) -> tuple[tuple[str, str, str], ...]:
    """Return the rows of the one module-level ``_SCHEMA`` literal in *source*.

    Raises:
        AssertionError: Unless ``_SCHEMA`` is bound exactly once in the module,
            at the top level, to a tuple literal whose every element is a
            tuple of three string literals.
    """
    tree = ast.parse(source)
    stores = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Name)
        and node.id == "_SCHEMA"
        and isinstance(node.ctx, ast.Store)
    ]
    assert len(stores) == 1, f"_SCHEMA is bound {len(stores)} times"
    top = [
        node
        for node in tree.body
        if isinstance(node, ast.AnnAssign | ast.Assign)
        and any(
            isinstance(target, ast.Name) and target.id == "_SCHEMA"
            for target in (
                [node.target] if isinstance(node, ast.AnnAssign) else node.targets
            )
        )
    ]
    assert len(top) == 1, "_SCHEMA is not bound at the module level"
    value = top[0].value
    assert isinstance(value, ast.Tuple), "_SCHEMA is not a tuple literal"
    rows: list[tuple[str, str, str]] = []
    for element in value.elts:
        assert isinstance(element, ast.Tuple) and len(element.elts) == 3, (
            f"row {ast.unparse(element)} is not a tuple literal of three items"
        )
        items: list[str] = []
        for item in element.elts:
            assert isinstance(item, ast.Constant) and type(item.value) is str, (
                f"item {ast.unparse(item)} is not a string literal"
            )
            items.append(item.value)
        rows.append((items[0], items[1], items[2]))
    return tuple(rows)


def shipped_schema(path: Path) -> tuple[tuple[str, str, str], ...]:
    """The literal ``_SCHEMA`` of the helper at *path*, read from its source."""
    return schema_literal(path.read_text(encoding="utf-8"))


def assert_iterates_schema(names: tuple[str, ...], path: Path, count: int) -> None:
    """A population test iterates every key of *path*'s schema (acceptance 7).

    Raises:
        AssertionError: When *names* is not *count* names or is not exactly the
            key set of the literal ``_SCHEMA``.
    """
    keys = [row[0] for row in shipped_schema(path)]
    assert len(keys) == count, f"the schema has {len(keys)} rows, not {count}"
    assert len(names) == count, f"iterated {len(names)} names, not {count}"
    assert set(names) == set(keys), sorted(set(names) ^ set(keys))


def patched_source(path: Path, replacements: list[tuple[str, str]]) -> str:
    """*path*'s source with each ``(old, new)`` applied; each *old* occurs once."""
    source = path.read_text(encoding="utf-8")
    for old, new in replacements:
        count = source.count(old)
        if count != 1:
            raise PatchTargetError(f"{old!r} occurs {count} times in {path.name}")
        source = source.replace(old, new)
    return source


def load_copy(path: Path, replacements: list[tuple[str, str]]) -> types.ModuleType:
    """Execute a patched copy of *path* as a new module (not in ``sys.modules``)."""
    source = patched_source(path, replacements)
    module = types.ModuleType(f"_h0131_copy_{next(_copies)}_{path.stem}")
    module.__file__ = str(path)
    exec(compile(source, str(path), "exec"), module.__dict__)  # noqa: S102
    return module


def closure_cells(function: Callable[..., Any]) -> dict[str, Any]:
    """Every free variable *function* closes over, through nested closures."""
    found: dict[str, Any] = {}
    pending: list[Any] = [function]
    visited: set[int] = set()
    while pending:
        current = pending.pop()
        if id(current) in visited or not isinstance(current, types.FunctionType):
            continue
        visited.add(id(current))
        for name, cell in zip(
            current.__code__.co_freevars, current.__closure__ or (), strict=True
        ):
            found.setdefault(name, cell.cell_contents)
            pending.append(cell.cell_contents)
    return found
