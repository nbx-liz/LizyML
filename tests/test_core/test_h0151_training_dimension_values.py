"""H-0151: a tune refuses training-dimension choices no trial can be built from.

``check_round_space`` now refuses, when the round runs trials, the categorical
choices of ``early_stopping_rounds`` and ``validation_ratio`` that trial
assembly cannot use (``None``; a ``str`` or non-finite ``float`` patience; a
ratio whose ``float()`` raises or falls outside (0, 1)), before any study
write (INV-R4). Acceptance 1, 2 and 4 of H-0151; acceptance 3 lives in the
H-0150 tests whose fixtures it replaces.
"""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any
from unittest.mock import patch

import numpy as np
import optuna
import pytest

from lizyml import Model
from lizyml.core import _tune_planning, _tuning_training_values
from lizyml.core._tune_budget import value_text
from lizyml.core._tuning_training_values import check_training_dimension_values
from lizyml.core.exceptions import ErrorCode, LizyMLError
from lizyml.core.types.search_dim import CategoricalDim
from lizyml.tuning.lineage import end_key, round_key
from tests.test_core.test_h0150_estimate_tune_memory import (
    _cfg,
    _crashing_close,
    _df,
    _Recorder,
    _space,
    train_stub,  # noqa: F401 -- a fixture, used by name
)
from tests.test_tuning._resume_helpers import (
    lizyml_attrs,
    load,
    snapshot_model,
    snapshot_study,
)

CI = ErrorCode.CONFIG_INVALID
INF = float("inf")
NAN = float("nan")
BIG = 10**400

ESR = "early_stopping_rounds"
VR = "validation_ratio"

#: ``(dimension, choices, the first refused choice, rule)``.
REFUSED: list[tuple[str, list[Any], Any, str]] = [
    (ESR, [None], None, "none"),
    (ESR, [None, 5], None, "none"),
    (ESR, [INF], INF, "not_finite"),
    (ESR, [NAN], NAN, "not_finite"),
    (ESR, [-INF], -INF, "not_finite"),
    (ESR, ["5"], "5", "str"),
    (ESR, ["05"], "05", "str"),
    (VR, [None], None, "none"),
    (VR, [0.0], 0.0, "open_unit_interval"),
    (VR, [1.0], 1.0, "open_unit_interval"),
    (VR, [True], True, "open_unit_interval"),
    (VR, [-0.1], -0.1, "open_unit_interval"),
    (VR, [NAN], NAN, "open_unit_interval"),
    (VR, ["x"], "x", "open_unit_interval"),
    (VR, [BIG], BIG, "open_unit_interval"),
    (VR, [0.5, 0.0], 0.0, "open_unit_interval"),
]
IDS = [f"{r[0]}-{r[1]!r}"[:48] for r in REFUSED]


def _training(name: str, choices: list[Any]) -> dict[str, Any]:
    return {
        name: {
            "type": "categorical",
            "choices": list(choices),
            "category": "training",
        }
    }


def _cfg_with(name: str, choices: list[Any], n_trials: int = 2) -> dict[str, Any]:
    return _cfg(space=_space(**_training(name, choices)), n_trials=n_trials)


def _assert_refused(
    error: LizyMLError, *, surface: str, name: str, value: Any, rule: str
) -> None:
    assert error.code == CI
    ctx = error.context
    assert ctx["reason"] == "training_dimension_value"
    assert ctx["surface"] == surface
    assert ctx["dim"] == name
    assert ctx["value"] == value_text(value)
    assert ctx["rule"] == rule


def _no_study(url: str) -> None:
    assert optuna.get_all_study_summaries(storage=url) == []


def _url(tmp_path: Path) -> str:
    return f"sqlite:///{tmp_path / 'study.db'}"


# --- acceptance 1(a): a new study ---


@pytest.mark.parametrize(("name", "choices", "value", "rule"), REFUSED, ids=IDS)
def test_a_new_study_is_refused_before_any_write(
    name: str,
    choices: list[Any],
    value: Any,
    rule: str,
    tmp_path: Path,
    train_stub: _Recorder,  # noqa: F811
) -> None:
    url = _url(tmp_path)
    model = Model(_cfg_with(name, choices))
    with (
        patch("optuna.create_study", wraps=optuna.create_study) as created,
        pytest.raises(LizyMLError) as caught,
    ):
        model.tune(data=_df("regression"), storage=url, study_name="s")
    created.assert_not_called()
    _assert_refused(
        caught.value, surface="tuning.optuna.space", name=name, value=value, rule=rule
    )
    _no_study(url)
    assert train_stub.calls == []
    assert model._study is None


@pytest.mark.parametrize(("name", "choices", "value", "rule"), REFUSED, ids=IDS)
def test_the_estimate_refuses_the_same_space(
    name: str, choices: list[Any], value: Any, rule: str
) -> None:
    with pytest.raises(LizyMLError) as caught:
        Model(_cfg_with(name, choices)).estimate_tune_memory(data=_df("regression"))
    _assert_refused(
        caught.value, surface="tuning.optuna.space", name=name, value=value, rule=rule
    )


# --- acceptance 1(b): the next round's space= ---


@pytest.mark.parametrize(("name", "choices", "value", "rule"), REFUSED, ids=IDS)
def test_a_space_argument_is_refused_without_a_write(
    name: str,
    choices: list[Any],
    value: Any,
    rule: str,
    tmp_path: Path,
    train_stub: _Recorder,  # noqa: F811
) -> None:
    url = _url(tmp_path)
    df = _df("regression")
    model = Model(_cfg(space=_space(), n_trials=2))
    model.tune(data=df, storage=url, study_name="s", expand_boundary=False)
    before = (
        snapshot_study(url, "s"),
        snapshot_model(model),
        model._tuning_history_available,
    )
    calls = len(train_stub.calls)
    with pytest.raises(LizyMLError) as caught:
        model.tune(
            data=df,
            resume=True,
            storage=url,
            study_name="s",
            expand_boundary=False,
            space=_space(**_training(name, choices)),
        )
    _assert_refused(
        caught.value, surface="tune(space=)", name=name, value=value, rule=rule
    )
    assert len(train_stub.calls) == calls
    assert (
        snapshot_study(url, "s"),
        snapshot_model(model),
        model._tuning_history_available,
    ) == before


# --- acceptance 1(c), (d): a stored round ---

# The stored round's refused choice comes from a ``space=`` of round 2. The
# study's origin config, which a resume must repeat (H-0128), has no training
# dimension at all, so only the stored effective space can carry the choice.


def _usable_patience(real: Any) -> Any:
    def patience(cfg: Any, overrides: Any) -> Any:
        try:
            return real(cfg, overrides)
        except (TypeError, ValueError, OverflowError):
            return 5

    return patience


def _usable_ratio(real: Any) -> Any:
    def ratio(overrides: Any) -> Any:
        try:
            value = real(overrides)
        except (TypeError, ValueError, OverflowError):
            return 0.5
        return value if value is None or 0.0 < value < 1.0 else 0.5

    return ratio


def _seed_unchecked(patched: pytest.MonkeyPatch) -> None:
    """Seed a study the way a release before H-0151 did: no training check.

    The trial assembly is also made to tolerate the refused choices (a
    ``None`` patience aborted such a tune, a ratio of 0 failed its trial), so
    a seeded round can record COMPLETE trials whatever its space holds. The
    resume under test runs with neither patch.
    """
    from lizyml.core import _model_param_checks as _model_factories
    from lizyml.core import model

    patched.setattr(_tune_planning, "check_round_space", lambda *a, **k: None)
    real_patience = _model_factories.effective_early_stopping_rounds
    for module in (model, _model_factories):
        patched.setattr(
            module,
            "effective_early_stopping_rounds",
            _usable_patience(real_patience),
        )
    patched.setattr(
        _model_factories,
        "tuned_validation_ratio",
        _usable_ratio(_model_factories.tuned_validation_ratio),
    )


def _study_text(url: str) -> str:
    """The study snapshot as text, so a stored ``nan`` choice compares equal."""
    return repr(snapshot_study(url, "s"))


def _assert_resume_refused(
    model: Model,
    url: str,
    recorder: _Recorder,
    *,
    name: str,
    value: Any,
    rule: str,
    surface: str,
    **kw: Any,
) -> None:
    """The resume is refused and changes neither the study nor the Model.

    *surface* is the one the round's other admission checks name: the
    recorded source of a continued open round, and the config's surface for
    a round that inherits its space.
    """
    before = (_study_text(url), snapshot_model(model), model._tuning_history_available)
    calls = len(recorder.calls)
    with pytest.raises(LizyMLError) as caught:
        model.tune(
            data=_df("regression"), resume=True, storage=url, study_name="s", **kw
        )
    _assert_refused(caught.value, surface=surface, name=name, value=value, rule=rule)
    assert len(recorder.calls) == calls
    assert (
        _study_text(url),
        snapshot_model(model),
        model._tuning_history_available,
    ) == before


def _seed_round_2(
    url: str,
    name: str,
    choices: list[Any],
    patched: pytest.MonkeyPatch,
    *,
    crash: bool,
) -> dict[str, Any]:
    """A study whose round 1 ran a config space with no training dimension
    and whose round 2 added *name* with *choices* through ``space=``,
    unchecked. Round 2 is left open with no trial when *crash*, else it runs
    and closes. Returns the config, the study's origin, which a resume must
    repeat."""
    cfg = _cfg(space=_space(), n_trials=2)
    df = _df("regression")
    resume = {"resume": True, "storage": url, "study_name": "s"}
    Model(cfg).tune(data=df, storage=url, study_name="s", expand_boundary=False)
    _seed_unchecked(patched)
    if crash:
        patched.setattr(
            "lizyml.core._model_tuning.ModelTuningMixin._run_tune_round",
            lambda self, *a, **k: (_ for _ in ()).throw(RuntimeError("died at once")),
        )
    # Optuna itself cannot sample a 10**400 choice (its float() overflows):
    # the first trial ends the tune TUNING_FAILED and leaves the round open.
    # With a budget of that one trial, a later resume closes the round
    # without running a trial -- the way such a round came to be closed.
    unsampleable = choices == [BIG]
    try:
        Model(cfg).tune(
            data=df,
            expand_boundary=False,
            space=_space(**_training(name, choices)),
            n_trials=1 if unsampleable else None,
            **resume,
        )
    except RuntimeError:
        assert crash
    except LizyMLError as exc:
        assert not crash and unsampleable and exc.code == ErrorCode.TUNING_FAILED
        with pytest.raises(LizyMLError) as closing:
            Model(cfg).tune(data=df, expand_boundary=False, **resume)
        assert closing.value.code == ErrorCode.TUNING_FAILED
    attrs = lizyml_attrs(load(url, "s"))
    assert round_key(2) in attrs and (end_key(2) in attrs) is not crash
    return cfg


@pytest.mark.parametrize(("name", "choices", "value", "rule"), REFUSED, ids=IDS)
def test_an_open_round_is_refused_on_resume(
    name: str,
    choices: list[Any],
    value: Any,
    rule: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    train_stub: _Recorder,  # noqa: F811
) -> None:
    """The open round 2 recorded the refused choice; the resume declares no
    ``space=`` and its config is the usable origin."""
    url = _url(tmp_path)
    with monkeypatch.context() as patched:
        cfg = _seed_round_2(url, name, choices, patched, crash=True)
    _assert_resume_refused(
        Model(cfg),
        url,
        train_stub,
        name=name,
        value=value,
        rule=rule,
        surface="tune(space=)",
        expand_boundary=False,
    )


@pytest.mark.parametrize(("name", "choices", "value", "rule"), REFUSED, ids=IDS)
def test_a_round_inheriting_a_stored_space_is_refused(
    name: str,
    choices: list[Any],
    value: Any,
    rule: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    train_stub: _Recorder,  # noqa: F811
) -> None:
    """The closed round 2 recorded the refused choice; round 3 inherits it
    and is refused, though the resume declares no ``space=`` and its config
    is the usable origin."""
    url = _url(tmp_path)
    with monkeypatch.context() as patched:
        cfg = _seed_round_2(url, name, choices, patched, crash=False)
    _assert_resume_refused(
        Model(cfg),
        url,
        train_stub,
        name=name,
        value=value,
        rule=rule,
        surface="tuning.optuna.space",
        expand_boundary=False,
    )


def test_a_round_inheriting_a_config_origin_space_is_refused(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    train_stub: _Recorder,  # noqa: F811
) -> None:
    """The case a release before H-0151 left behind: a study created from a
    config with ``early_stopping_rounds: ["5"]``, whose round 1 trained and
    closed. Its resume repeats that config (H-0128), and round 2 is refused."""
    url = _url(tmp_path)
    cfg = _cfg_with(ESR, ["5"], n_trials=2)
    with monkeypatch.context() as patched:
        patched.setattr(_tune_planning, "check_round_space", lambda *a, **k: None)
        Model(cfg).tune(
            data=_df("regression"),
            storage=url,
            study_name="s",
            expand_boundary=False,
        )
    assert end_key(1) in lizyml_attrs(load(url, "s"))
    _assert_resume_refused(
        Model(cfg),
        url,
        train_stub,
        name=ESR,
        value="5",
        rule="str",
        surface="tuning.optuna.space",
        expand_boundary=False,
    )


# --- acceptance 2: what still trains ---

ACCEPTED: list[tuple[str, dict[str, Any]]] = [
    (ESR, {"type": "categorical", "choices": [True]}),
    (ESR, {"type": "categorical", "choices": [0]}),
    (ESR, {"type": "categorical", "choices": [-1]}),
    (ESR, {"type": "categorical", "choices": [5.5]}),
    (ESR, {"type": "int", "low": 0, "high": 5}),
    (VR, {"type": "categorical", "choices": [1e-9]}),
    (VR, {"type": "categorical", "choices": [0.6]}),
    (VR, {"type": "categorical", "choices": ["0.2"]}),
    (VR, {"type": "float", "low": 0.0, "high": 0.3}),
]


@pytest.mark.parametrize(
    ("name", "spec"), ACCEPTED, ids=[f"{n}-{s['type']}" for n, s in ACCEPTED]
)
def test_a_usable_choice_or_range_is_accepted(
    name: str,
    spec: dict[str, Any],
    train_stub: _Recorder,  # noqa: F811
) -> None:
    space = _space(**{name: {**copy.deepcopy(spec), "category": "training"}})
    result = Model(_cfg(space=space, n_trials=2)).tune(data=_df("regression"))
    assert result.trials


def test_the_provider_default_space_is_accepted(
    train_stub: _Recorder,  # noqa: F811
) -> None:
    cfg = _cfg(n_trials=2)
    result = Model(cfg).tune(data=_df("regression"))
    assert result.trials


@pytest.mark.parametrize("name", [ESR, VR])
def test_a_round_that_runs_no_trial_is_not_checked(
    name: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    train_stub: _Recorder,  # noqa: F811
) -> None:
    """An open round with every trial done closes as it did, though its
    recorded space has a ``[None]`` dimension, and adds no trial."""
    url = _url(tmp_path)
    cfg = _cfg_with(name, [None], n_trials=2)
    with monkeypatch.context() as patched:
        _seed_unchecked(patched)
        _crashing_close(patched)
        with pytest.raises(RuntimeError):
            Model(cfg).tune(data=_df("regression"), storage=url, study_name="s")
    stored = load(url, "s")
    assert [t.state.name for t in stored.trials] == ["COMPLETE", "COMPLETE"]
    assert [t.params[name] for t in stored.trials] == [None, None]
    assert end_key(1) not in lizyml_attrs(stored)
    est = Model(cfg).estimate_tune_memory(
        _df("regression"), resume=True, storage=url, study_name="s"
    )
    assert est.status == "complete" and est.envelope is None
    calls = len(train_stub.calls)
    result = Model(cfg).tune(
        data=_df("regression"), resume=True, storage=url, study_name="s"
    )
    closed = load(url, "s")
    assert len(closed.trials) == 2 and len(result.trials) == 2
    assert end_key(1) in lizyml_attrs(closed)
    assert len(train_stub.calls) == calls


# --- a provider's choice cannot escape CONFIG_INVALID ---
# Provider default dimensions reach the check without parse_space, so their
# choices are not held to H-0095's closed set of types.


class _Death(BaseException):
    """Neither an ``Exception`` nor a ``KeyboardInterrupt``: must propagate."""


class _FloatRaises:
    def __init__(self, error: BaseException) -> None:
        self.error = error

    def __float__(self) -> float:
        raise self.error

    def __repr__(self) -> str:
        return "_FloatRaises()"


class _SliceRaises(str):
    """A ``repr`` result whose slicing raises."""

    def __getitem__(self, key: Any) -> str:
        raise RuntimeError("no slicing")


class _HostileRepr:
    """``float()`` raises TypeError; ``repr`` returns a :class:`_SliceRaises`."""

    def __repr__(self) -> str:
        return _SliceRaises("hostile")


class _ReprRaises:
    def __init__(self, error: BaseException) -> None:
        self.error = error

    def __repr__(self) -> str:
        raise self.error


def _ratio_dim(*choices: Any) -> list[Any]:
    return [CategoricalDim(name=VR, choices=tuple(choices), category="training")]


def test_a_choice_of_another_type_is_refused_before_float_runs() -> None:
    # float() is never called on a choice whose type is not exact
    choice = _FloatRaises(RuntimeError("no float"))
    with pytest.raises(LizyMLError) as caught:
        check_training_dimension_values(_ratio_dim(choice), surface="s")
    _assert_refused(
        caught.value, surface="s", name=VR, value=choice, rule="unsupported_type"
    )


def test_a_repr_whose_slicing_raises_is_copied_to_an_exact_str() -> None:
    # the exact-str copy never calls the subclass's raising __getitem__
    assert value_text(_HostileRepr()) == "hostile (_HostileRepr)"
    with pytest.raises(LizyMLError) as caught:
        check_training_dimension_values(_ratio_dim(_HostileRepr()), surface="s")
    assert caught.value.context["value"] == "hostile (_HostileRepr)"
    assert caught.value.context["rule"] == "unsupported_type"


class _HostileName:
    """A type whose ``__name__`` is a :class:`_SliceRaises`."""


_HostileName.__name__ = _SliceRaises("hostile")


class _HostileStr(str):
    """A ``str`` subclass whose slicing returns itself and whose other
    methods raise: only an exact ``str`` copy is safe to use."""

    def __getitem__(self, key: Any) -> str:
        return self

    def __format__(self, spec: str) -> str:
        raise RuntimeError("no format")

    def __str__(self) -> str:
        raise RuntimeError("no str")

    def startswith(self, *args: Any) -> bool:  # type: ignore[override]
        raise RuntimeError("no startswith")

    def __add__(self, other: Any) -> str:
        raise RuntimeError("no add")


class _HostileNameFormat:
    """A type whose ``__name__`` slices to itself and cannot be formatted."""


_HostileNameFormat.__name__ = _HostileStr("hostile")


class _HostileReprFormat:
    def __float__(self) -> float:
        raise TypeError("no float")

    def __repr__(self) -> str:
        return _HostileStr("hostile repr")


class _HostileInt(int):
    def __str__(self) -> str:
        return _HostileStr("5")

    def __repr__(self) -> str:
        return _HostileStr("5")

    def bit_length(self) -> int:
        raise RuntimeError("no bit_length")


class _FakeStr:
    """An object that claims to be a ``str`` through ``__class__``."""

    @property  # type: ignore[misc]
    def __class__(self) -> type:
        return str


class _FakeStrRepr:
    def __repr__(self) -> Any:
        return _FakeStr()


@pytest.mark.parametrize("choice_type", [_HostileName, _HostileNameFormat])
def test_a_hostile_type_name_is_copied_to_an_exact_str(choice_type: type) -> None:
    choice = choice_type()
    text = value_text(choice)
    assert type(text) is str
    assert text.endswith(" (hostile)")
    with pytest.raises(LizyMLError) as caught:
        check_training_dimension_values(_ratio_dim(choice), surface="s")
    assert caught.value.context["value"] == text
    assert caught.value.context["rule"] == "unsupported_type"


def test_a_hostile_repr_result_is_copied_to_an_exact_str() -> None:
    choice = _HostileReprFormat()
    text = value_text(choice)
    assert type(text) is str
    assert text == "hostile repr (_HostileReprFormat)"
    with pytest.raises(LizyMLError) as caught:
        check_training_dimension_values(_ratio_dim(choice), surface="s")
    assert caught.value.context["value"] == text


def test_an_int_subclass_is_rendered_as_an_exact_int() -> None:
    text = value_text(_HostileInt(5))
    assert type(text) is str
    assert text == "5 (_HostileInt)"


def test_an_object_only_claiming_to_be_a_str_is_unprintable() -> None:
    text = value_text(_FakeStrRepr())
    assert type(text) is str
    assert text == "<unprintable _FakeStrRepr>"


def test_a_base_exception_from_repr_propagates() -> None:
    with pytest.raises(_Death):
        check_training_dimension_values(_ratio_dim(_ReprRaises(_Death())), surface="s")
    with pytest.raises(_Death):
        value_text(_ReprRaises(_Death()))


class _ClassRaises(float):
    """A float subclass whose ``__class__`` raises (an isinstance trap)."""

    @property  # type: ignore[misc]
    def __class__(self) -> type:
        raise RuntimeError("no class")


class _HostileDimName(str):
    def __format__(self, spec: str) -> str:
        raise RuntimeError("no format")

    def __eq__(self, other: object) -> bool:
        raise RuntimeError("no eq")

    def __hash__(self) -> int:
        raise RuntimeError("no hash")


@pytest.mark.parametrize("name", [ESR, VR])
def test_a_float_subclass_whose_class_raises_is_unsupported(name: str) -> None:
    choice = _ClassRaises(float("inf"))
    dims = [CategoricalDim(name=name, choices=(choice,), category="training")]
    with pytest.raises(LizyMLError) as caught:
        check_training_dimension_values(dims, surface="s")
    assert caught.value.context["rule"] == "unsupported_type"
    assert caught.value.context["dim"] == name


@pytest.mark.parametrize(
    "choice",
    [np.float64(0.5), np.int64(5), np.str_("5"), np.bool_(True), _HostileInt(5)],
    ids=["np.float64", "np.int64", "np.str_", "np.bool_", "int subclass"],
)
@pytest.mark.parametrize("name", [ESR, VR])
def test_a_subclass_or_numpy_choice_is_unsupported(name: str, choice: Any) -> None:
    dims = [CategoricalDim(name=name, choices=(choice,), category="training")]
    with pytest.raises(LizyMLError) as caught:
        check_training_dimension_values(dims, surface="s")
    _assert_refused(
        caught.value, surface="s", name=name, value=choice, rule="unsupported_type"
    )


@pytest.mark.parametrize("name", [ESR, VR])
def test_a_str_subclass_name_is_not_handled_and_runs_no_method(name: str) -> None:
    # owner ruling #434 issuecomment-7251155821: only an exact str matches; the
    # subclass's __eq__, __hash__ and __format__ raise, so any call would show
    dims = [
        CategoricalDim(name=_HostileDimName(name), choices=(None,), category="training")
    ]
    check_training_dimension_values(dims, surface="s")


@pytest.mark.parametrize("name", [ESR, VR])
def test_the_refusal_names_the_dimension_by_the_constant(name: str) -> None:
    # An equal but distinct str, so returning the input would be caught: the
    # refusal names the module's constant itself, in context and message.
    given = "".join(list(name))
    assert given == name and given is not name
    constant = getattr(_tuning_training_values, "ESR" if name == ESR else "VR")
    dims = [CategoricalDim(name=given, choices=(None,), category="training")]
    with pytest.raises(LizyMLError) as caught:
        check_training_dimension_values(dims, surface="s")
    assert type(caught.value.context["dim"]) is str
    assert caught.value.context["dim"] is constant
    assert caught.value.context["rule"] == "none"
    assert f"category: training dimension '{name}' has the choice None" in (
        caught.value.user_message
    )
