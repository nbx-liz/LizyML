"""Startup check of the declarative registry schemas (H-0131).

The metric and calibrator registries are declared as literal schemas, one row
``(key, module name, class qualname)`` per implementation, in the helper
modules ``lizyml/metrics/registry.py`` and ``lizyml/calibration/registry.py``.
Each helper calls :func:`check_schema` once when it is imported, then resolves
the rows into a read-only table that only its own public functions close over.

This module holds no registry and returns nothing: passing the shipped schema
and modules in answers only whether they are valid. There is no writer, no raw
lookup and no table of classes outside the helpers (BLUEPRINT §2.1). The
registry objects this module used to hold were removed by H-0131.
"""

from __future__ import annotations

from types import ModuleType


def check_schema(
    category: str,
    schema: tuple[tuple[str, str, str], ...],
    *,
    modules: tuple[ModuleType, ...],
    base: type,
) -> None:
    """Refuse a registry schema any of whose rows is not a sound registration.

    Args:
        category: The category package under ``lizyml`` (``"metrics"``,
            ``"calibration"``); every row's module must be inside it.
        schema: The rows ``(key, module name, class qualname)``.
        modules: The implementation modules the helper imported with static
            ``import`` statements. A row may only name one of these.
        base: The category's boundary interface; every class subclasses it.

    Raises:
        RuntimeError: Naming every refused row and its reasons: a key that
            appears more than once (naming the row that first declared it,
            too), a module outside the category package, a
            module the helper did not import, a qualname the module does not
            define, an alias (the class's ``__module__`` or ``__qualname__``
            differs from the row), or a class that does not subclass *base*.
    """
    package = f"lizyml.{category}."
    by_name = {module.__name__: module for module in modules}
    first: dict[str, tuple[str, str, str]] = {}
    problems: list[str] = []
    for row in schema:
        key, module_name, qualname = row
        if key in first:
            problems.append(
                f"{row!r}: key {key!r} appears more than once, first in {first[key]!r}"
            )
        first.setdefault(key, row)
        if not module_name.startswith(package):
            problems.append(
                f"{row!r}: module {module_name!r} is outside the package {package}"
            )
        module = by_name.get(module_name)
        if module is None:
            problems.append(
                f"{row!r}: module {module_name!r} is not among the modules "
                "the helper imports"
            )
            continue
        if not hasattr(module, qualname):
            problems.append(f"{row!r}: {module_name}.{qualname} does not exist")
            continue
        cls = getattr(module, qualname)
        if (
            getattr(cls, "__module__", None) != module_name
            or getattr(cls, "__qualname__", None) != qualname
        ):
            problems.append(
                f"{row!r}: {module_name}.{qualname} is an alias, not the "
                "definition the row names"
            )
        if not (isinstance(cls, type) and issubclass(cls, base)):
            problems.append(
                f"{row!r}: {module_name}.{qualname} is not a subclass of "
                f"{base.__name__}"
            )
    if problems:
        raise RuntimeError(
            f"the {category} registry schema is refused: " + "; ".join(problems)
        )
