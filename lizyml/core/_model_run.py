"""Run metadata and directory setup for the Model lifecycle."""

from __future__ import annotations

import sys
from datetime import datetime, timezone
from importlib.metadata import version as pkg_version
from pathlib import Path
from typing import Protocol

from lizyml._version import __version__
from lizyml.config.schema import LizyMLConfig
from lizyml.core.exceptions import ErrorCode, LizyMLError
from lizyml.core.logging import generate_run_id
from lizyml.core.types.artifacts import RunMeta
from lizyml.estimators.provider import EstimatorProvider


class _RunModel(Protocol):
    _cfg: LizyMLConfig
    _provider: EstimatorProvider | None
    _output_dir: str | Path | None
    _run_dir: Path | None


def build_run_meta(model: _RunModel, run_id: str) -> RunMeta:
    def _ver(pkg: str) -> str:
        try:
            return pkg_version(pkg)
        except Exception:
            return "unknown"

    # Common deps + estimator-specific deps via provider (H-0054)
    deps: dict[str, str] = {
        "pandas": _ver("pandas"),
        "numpy": _ver("numpy"),
        "scikit-learn": _ver("scikit-learn"),
    }
    if model._provider is not None:
        deps.update(model._provider.runtime_deps())

    return RunMeta(
        lizyml_version=__version__,
        python_version=sys.version,
        deps_versions=deps,
        config_normalized=model._cfg.model_dump(),
        config_version=model._cfg.config_version,
        run_id=run_id,
        timestamp=datetime.now(tz=timezone.utc).isoformat(),
    )


def ensure_run_dir(model: _RunModel, run_id: str) -> None:
    """Set up the output directory for a run if configured."""
    if model._output_dir is not None:
        from lizyml.core.logging import setup_output_dir

        model._run_dir = setup_output_dir(model._output_dir, run_id)


def resolve_export_path(model: _RunModel, path: str | Path | None) -> Path:
    """Resolve the export destination directory (H-0077: moved from Mixin).

    Path resolution (first match wins):

    1. Explicit *path* argument.
    2. ``{run_dir}/export`` when a run directory exists from
       ``fit()`` / ``tune()``.
    3. New run directory under ``output_dir`` if configured.
    4. Error — no destination available.

    The helper writes to ``model._run_dir`` when allocating a new run
    directory in case 3. The persistence mixin delegates through
    ``Model._resolve_export_path()`` to keep using frozen state.

    Raises:
        :class:`~lizyml.core.exceptions.LizyMLError` with
        ``SERIALIZATION_FAILED`` when no destination can be resolved.
    """
    if path is not None:
        return Path(path)
    if model._run_dir is not None:
        return Path(model._run_dir) / "export"
    if model._output_dir is not None:
        from lizyml.core.logging import setup_output_dir

        export_run_id = generate_run_id()
        model._run_dir = setup_output_dir(model._output_dir, export_run_id)
        return Path(model._run_dir) / "export"
    raise LizyMLError(
        ErrorCode.SERIALIZATION_FAILED,
        user_message=(
            "No export path provided and no output_dir configured. "
            "Pass an explicit path or set output_dir in Config / constructor."
        ),
    )
