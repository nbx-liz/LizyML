"""DESERIALIZATION_FAILED names the failing file in its context (#435)."""

from __future__ import annotations

import tempfile
from pathlib import Path

import joblib
import pytest

from lizyml.core.exceptions import ErrorCode, LizyMLError
from lizyml.persistence.loader import load
from tests.test_persistence.test_export_load_errors import _write_signed_metadata

_NAMES = ("fit_result.pkl", "refit_model.pkl", "analysis_context.pkl")


@pytest.mark.parametrize("bad", _NAMES)
def test_unreadable_pickle_names_file(bad: str) -> None:
    with tempfile.TemporaryDirectory() as tmpdir:
        d = Path(tmpdir)
        for name in _NAMES:
            if name == bad:
                (d / name).write_bytes(b"corrupt data")
            else:
                joblib.dump({"dummy": True}, d / name)
        _write_signed_metadata(d)
        with pytest.raises(LizyMLError) as exc_info:
            load(tmpdir)
    err = exc_info.value
    assert err.code == ErrorCode.DESERIALIZATION_FAILED
    assert err.context["file"] == bad
    assert err.context["reason"] == "unreadable_pickle"
    assert err.context["path"] == str(tmpdir)
    assert err.__cause__ is not None
    prefix = (
        "Failed to load analysis_context: "
        if bad == _NAMES[2]
        else ("Failed to load model artifacts: ")
    )
    assert err.user_message.startswith(prefix)


def test_missing_required_artifact_names_file() -> None:
    with tempfile.TemporaryDirectory() as tmpdir:
        d = Path(tmpdir)
        joblib.dump({"dummy": True}, d / "fit_result.pkl")
        joblib.dump({"dummy": True}, d / "refit_model.pkl")
        _write_signed_metadata(d)  # declares both, then one goes missing
        (d / "refit_model.pkl").unlink()
        with pytest.raises(LizyMLError) as exc_info:
            load(tmpdir)
    err = exc_info.value
    assert err.code == ErrorCode.DESERIALIZATION_FAILED
    assert err.context["file"] == "refit_model.pkl"
    assert err.context["reason"] == "missing_artifact"
    assert err.context["path"].endswith("refit_model.pkl")
    assert err.user_message.startswith("Required artifact not found: 'refit_model.pkl'")
