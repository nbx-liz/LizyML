"""Calibrator registry helpers.

The registry is the literal schema ``_SCHEMA`` (H-0131). It is checked once,
when this module is imported, and resolved inside :func:`_build` into a
read-only table that only the public functions close over: nothing in this
module's namespace looks a class up by name or adds a registration.
"""

from __future__ import annotations

from types import MappingProxyType
from typing import TYPE_CHECKING, Any

from lizyml.calibration.base import BaseCalibratorAdapter
from lizyml.core.exceptions import ErrorCode, LizyMLError

if TYPE_CHECKING:
    from collections.abc import Callable
    from typing import Protocol

    class _GetCalibrator(Protocol):
        def __call__(
            self, name: str, params: dict[str, Any] | None = None
        ) -> BaseCalibratorAdapter: ...


#: H-0131: one row ``(key, module, class qualname)`` per calibrator. A literal,
#: checked by ``check_schema``.
_SCHEMA: tuple[tuple[str, str, str], ...] = (
    ("beta", "lizyml.calibration.beta", "BetaCalibrator"),
    ("isotonic", "lizyml.calibration.isotonic", "IsotonicCalibrator"),
    ("platt", "lizyml.calibration.platt", "PlattCalibrator"),
)


def _build() -> tuple[
    _GetCalibrator,
    Callable[[], tuple[str, ...]],
    Callable[[str, dict[str, Any]], None],
]:
    """Check the schema, seal it, and return the three functions that use it."""
    # `import ... as` binds the module itself: `lizyml.calibration` is not yet
    # an attribute of `lizyml` while the package is still being imported.
    import lizyml.calibration.beta as beta
    import lizyml.calibration.isotonic as isotonic
    import lizyml.calibration.platt as platt
    from lizyml.core.registries import check_schema

    modules = (beta, isotonic, platt)
    check_schema("calibration", _SCHEMA, modules=modules, base=BaseCalibratorAdapter)
    by_name = {module.__name__: module for module in modules}
    classes: MappingProxyType[str, type[BaseCalibratorAdapter]] = MappingProxyType(
        {key: getattr(by_name[module], qualname) for key, module, qualname in _SCHEMA}
    )
    names = tuple(classes)
    # Methods the Config may name that are not implemented yet, each with the
    # message refusing it. None today, and never a schema key.
    _NOT_IMPLEMENTED: MappingProxyType[str, str] = MappingProxyType({})
    overlap = sorted(set(_NOT_IMPLEMENTED) & set(classes))
    if overlap:
        raise RuntimeError(
            f"_NOT_IMPLEMENTED names calibrators the schema implements: {overlap}"
        )

    def resolve(name: str) -> type[BaseCalibratorAdapter]:
        if name in _NOT_IMPLEMENTED:
            raise LizyMLError(
                ErrorCode.CALIBRATION_NOT_SUPPORTED,
                user_message=_NOT_IMPLEMENTED[name],
                context={"method": name},
            )
        try:
            return classes[name]
        except KeyError as err:
            raise LizyMLError(
                ErrorCode.CALIBRATION_NOT_SUPPORTED,
                user_message=f"Unknown calibration method: '{name}'.",
                context={"method": name},
            ) from err

    def get_calibrator(
        name: str,
        params: dict[str, Any] | None = None,
    ) -> BaseCalibratorAdapter:
        """Return a fresh calibrator instance by name.

        Args:
            name: Registered calibrator name (e.g. ``"platt"``, ``"isotonic"``).
            params: Optional method-specific parameters (e.g. LGBM params for
                isotonic calibration).

        Returns:
            A new (unfitted) calibrator instance.

        Raises:
            LizyMLError: With ``CALIBRATION_NOT_SUPPORTED`` when *name* is not
                registered or is a known-but-unimplemented method.
        """
        # Every registered calibrator takes `params`; the boundary IF's
        # constructor does not declare it.
        cls: Any = resolve(name)
        instance: BaseCalibratorAdapter = cls(params=params)
        return instance

    def calibrator_names() -> tuple[str, ...]:
        """Return the registered calibrator names, in schema order (H-0131)."""
        return names

    def validate_calibrator_params(name: str, params: dict[str, Any]) -> None:
        """Refuse ``calibration.params`` the calibrator *name* cannot honour.

        Calls the calibrator class's ``validate_params`` (H-0100) without
        building an instance, so the Facade can check before any training.

        Raises:
            LizyMLError: ``CALIBRATION_NOT_SUPPORTED`` for an unknown or
                unimplemented *name*, exactly as :func:`get_calibrator` does;
                ``CONFIG_INVALID`` from the calibrator for params it refuses.
        """
        resolve(name).validate_params(params)

    return get_calibrator, calibrator_names, validate_calibrator_params


get_calibrator, calibrator_names, validate_calibrator_params = _build()
