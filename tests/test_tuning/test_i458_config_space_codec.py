"""#458: a resumed config space that cannot be written is CONFIG_INVALID.

The config space of a resume is compared with the study's origin space through
``dim_signature``, which writes the encoded dim as JSON. An ``int`` above
Python's integer string digit limit cannot be written: before #458 the
comparison let ``json.dumps``'s bare ``ValueError`` escape. The codec raises
``LineageCodecError`` for it, and since H-0153 ``tune`` refuses any ``int``
above 640 digits on entry (``reason: "int_too_long"``), before the comparison
and any write.
"""

from __future__ import annotations

import sys
from typing import Any

import optuna
import pytest

from lizyml import Model
from lizyml.core.exceptions import ErrorCode, LizyMLError
from lizyml.core.tuning_codec import LineageCodecError, dim_signature
from lizyml.core.types.search_dim import CategoricalDim
from tests._train_spy import record_lightgbm_calls
from tests.test_tuning._resume_helpers import (
    fast_config,
    frame,
    snapshot_model,
    snapshot_study,
)

#: Python 3.10.0 to 3.10.6 have no digit limit, so ``json.dumps`` writes any
#: int there; the codec failure exists only where the limit does.
HAS_DIGIT_LIMIT = hasattr(sys, "get_int_max_str_digits")
#: The limit the tests pin (Python's default), so ``PYTHONINTMAXSTRDIGITS=0``
#: (no limit) in the environment cannot turn them vacuous.
LIMIT = 4300


@pytest.fixture
def needs_limit() -> Any:
    """Pin a positive digit limit for the test, and restore the caller's."""
    if not HAS_DIGIT_LIMIT:
        pytest.skip("this Python has no integer string digit limit")
    before = sys.get_int_max_str_digits()
    sys.set_int_max_str_digits(LIMIT)
    try:
        yield
    finally:
        sys.set_int_max_str_digits(before)


def _huge() -> int:
    return 10 ** (LIMIT + 1)


def _config_with_huge_choice(n_trials: int = 1) -> dict[str, Any]:
    cfg = fast_config(n_trials=n_trials)
    cfg["tuning"]["optuna"]["space"]["max_depth"] = {
        "type": "categorical",
        "choices": [_huge(), 3],
    }
    return cfg


@pytest.mark.usefixtures("needs_limit")
def test_dim_signature_raises_the_codec_error_for_a_huge_int() -> None:
    dim = CategoricalDim(name="max_depth", choices=(_huge(), 3), category="model")
    with pytest.raises(LineageCodecError, match="not strict JSON"):
        dim_signature(dim)


@pytest.mark.usefixtures("needs_limit")
def test_a_resumed_config_space_with_a_huge_int_is_config_invalid() -> None:
    # Since H-0153 the tune entry check refuses the int before the comparison.
    storage = optuna.storages.InMemoryStorage()
    Model(fast_config(n_trials=1), data=frame()).tune(storage=storage, study_name="s")
    study = optuna.load_study(study_name="s", storage=storage)
    model = Model(_config_with_huge_choice(), data=frame())
    before = (snapshot_study(study), snapshot_model(model))
    with record_lightgbm_calls() as calls, pytest.raises(LizyMLError) as caught:
        model.tune(resume=True, storage=storage, study_name="s", n_trials=1)
    exc = caught.value
    assert exc.code is ErrorCode.CONFIG_INVALID
    assert exc.context["surface"] == "Model.tune"
    assert exc.context["root"] == "config"
    assert exc.context["reason"] == "int_too_long"
    assert exc.context["path"][-3:] == ["max_depth", "choices", 0]
    assert calls["train_params"] == []
    assert (snapshot_study(study), snapshot_model(model)) == before


def test_a_resumed_config_space_that_differs_is_still_refused_as_a_change() -> None:
    # Control: a writable change keeps the existing refusal, so only the
    # unwritable value takes the codec path.
    storage = optuna.storages.InMemoryStorage()
    Model(fast_config(n_trials=1), data=frame()).tune(storage=storage, study_name="s")
    cfg = fast_config(n_trials=1)
    cfg["tuning"]["optuna"]["space"]["max_depth"] = {
        "type": "categorical",
        "choices": [2, 3],
    }
    with pytest.raises(LizyMLError) as caught:
        Model(cfg, data=frame()).tune(
            resume=True, storage=storage, study_name="s", n_trials=1
        )
    assert caught.value.code is ErrorCode.CONFIG_INVALID
    assert caught.value.context["surface"] == "tuning.optuna.space"
    assert "differs from the space study" in caught.value.user_message
