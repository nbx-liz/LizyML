"""H-0153 (#461): the tune entry points refuse an ``int`` above 640 digits.

``Model.tune``, ``Model.estimate_tune_memory`` and ``Model.restore_tuning``
walk their config and arguments first and refuse such an ``int`` with
``CONFIG_INVALID`` (``reason: "int_too_long"``). The numbers in the test names
and comments are H-0153's acceptance criteria.

The new names are imported inside the tests that need them, so the controls
also run on a tree without the check.
"""

from __future__ import annotations

import ast
import inspect
import re
import sys
import types
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import optuna
import pytest

from lizyml import Model
from lizyml.config import schema
from lizyml.config.loader import load_config
from lizyml.core import (
    _model_memory,
    _model_tune_memory,
    _model_tuning,
    _tune_planning,
)
from lizyml.core.exceptions import ErrorCode, LizyMLError
from lizyml.tuning.search_space import parse_space
from tests._train_spy import record_lightgbm_calls
from tests.test_tuning._resume_helpers import fast_config, frame, url

HAS_DIGIT_LIMIT = hasattr(sys, "get_int_max_str_digits")

#: 641 decimal digits (refused) and the largest of 640 (accepted). Built here,
#: never as a parametrize value: a test id would render them.
HUGE = 10**640
EDGE = 10**640 - 1

METHODS = ("tune", "estimate_tune_memory", "restore_tuning")
#: H-0153 policy 2: the closed set of parameters that are not checked.
EXCLUDED = frozenset({"self", "data", "memory_budget_bytes"})
ARGUMENTS = [
    (method, name)
    for method in METHODS
    for name in inspect.signature(getattr(Model, method)).parameters
    if name not in EXCLUDED
]


@pytest.fixture(params=[4300, 0, 640], ids=["limit4300", "limit0", "limit640"])
def digit_limit(request: pytest.FixtureRequest) -> Iterator[int]:
    """Pin the digit limit; a Python without one behaves as limit 0."""
    limit: int = request.param
    if not HAS_DIGIT_LIMIT:
        if limit:
            pytest.skip("this Python has no integer string digit limit")
        yield limit
        return
    before = sys.get_int_max_str_digits()
    sys.set_int_max_str_digits(limit)
    try:
        yield limit
    finally:
        sys.set_int_max_str_digits(before)


class _Reached(Exception):
    """The call got past the point a refused call must not reach."""


def _raise_reached(what: str) -> Callable[..., Any]:
    def spy(*args: Any, **kwargs: Any) -> Any:
        raise _Reached(what)

    return spy


def _forbid_work(monkeypatch: pytest.MonkeyPatch) -> None:
    """Provider resolution, storage opening and run directory creation raise."""
    for module in (_model_tuning, _tune_planning, _model_tune_memory, _model_memory):
        monkeypatch.setattr(module, "get_provider", _raise_reached("provider"))
    for name in ("create_study", "load_study"):
        monkeypatch.setattr(optuna, name, _raise_reached("storage"))
    monkeypatch.setattr(Model, "_ensure_run_dir", _raise_reached("run_dir"))


def _model(tmp_path: Path, cfg: Any = None) -> Model:
    return Model(
        fast_config(n_trials=1) if cfg is None else cfg,
        data=frame(),
        output_dir=tmp_path / "out",
    )


def _call(model: Model, method: str, tmp_path: Path, **kwargs: Any) -> Any:
    kwargs.setdefault("storage", url(tmp_path))
    kwargs.setdefault("study_name", "s")
    return getattr(model, method)(**kwargs)


def _assert_refused(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    model: Model,
    method: str,
    root: str,
    path: list[Any],
    value: int = HUGE,
    **kwargs: Any,
) -> LizyMLError:
    """The refusal of acceptance 1, with nothing resolved, opened or trained."""
    _forbid_work(monkeypatch)
    with record_lightgbm_calls() as calls, pytest.raises(LizyMLError) as caught:
        _call(model, method, tmp_path, **kwargs)
    exc = caught.value
    assert exc.code is ErrorCode.CONFIG_INVALID
    assert exc.context == {
        "surface": f"Model.{method}",
        "root": root,
        "reason": "int_too_long",
        "path": path,
        "max_digits": 640,
        "value": _bits(value),
    }
    assert calls == {"train_params": [], "dataset_kwargs": []}
    assert list(tmp_path.iterdir()) == []
    return exc


def _bits(value: int) -> str:
    sign = "-" if value < 0 else ""
    return f"<{sign}int of {value.bit_length()} bits>"


# --- acceptance 1: the positions ----------------------------------------------------


def _params_dict(tmp_path: Path) -> Model:
    cfg = fast_config(n_trials=1)
    cfg["model"]["params"]["max_depth"] = HUGE
    return _model(tmp_path, cfg)


def _params_instance(tmp_path: Path) -> Model:
    cfg = fast_config(n_trials=1)
    cfg["model"]["params"]["max_depth"] = HUGE
    return _model(tmp_path, load_config(cfg))


def _config_space(tmp_path: Path) -> Model:
    cfg = fast_config(n_trials=1)
    cfg["tuning"]["optuna"]["space"]["max_depth"] = {
        "type": "categorical",
        "choices": [3, HUGE],
    }
    return _model(tmp_path, cfg)


def _assigned_seed(tmp_path: Path) -> Model:
    model = _model(tmp_path)
    model._cfg.training.seed = HUGE
    return model


def _assigned_inner_valid(tmp_path: Path) -> Model:
    model = _model(tmp_path)
    model._cfg.training.early_stopping.inner_valid = HUGE  # type: ignore[assignment]
    # The case the walk over raw fields exists for.
    with pytest.raises(AttributeError):
        model._cfg.model_dump()
    return model


def _without_init(tmp_path: Path) -> Model:
    model = Model.__new__(Model)
    model.__dict__.update(_params_dict(tmp_path).__dict__)
    return model


CONFIG_POSITIONS: dict[str, tuple[Callable[[Path], Model], list[Any]]] = {
    "params_dict": (_params_dict, ["model", "params", "max_depth"]),
    "params_instance": (_params_instance, ["model", "params", "max_depth"]),
    "space": (_config_space, ["tuning", "optuna", "space", "max_depth", "choices", 1]),
    "assigned_seed": (_assigned_seed, ["training", "seed"]),
    "assigned_inner_valid": (
        _assigned_inner_valid,
        ["training", "early_stopping", "inner_valid"],
    ),
    "without_init": (_without_init, ["model", "params", "max_depth"]),
}


@pytest.mark.parametrize("position", CONFIG_POSITIONS)
@pytest.mark.parametrize("method", METHODS)
def test_a_long_int_in_the_config_is_refused(
    method: str,
    position: str,
    digit_limit: int,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    build, path = CONFIG_POSITIONS[position]
    model = build(tmp_path)
    _assert_refused(monkeypatch, tmp_path, model, method, "config", path)


@pytest.mark.parametrize(("method", "argument"), ARGUMENTS)
def test_a_long_int_in_any_argument_is_refused(
    method: str,
    argument: str,
    digit_limit: int,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    model = _model(tmp_path)
    _assert_refused(
        monkeypatch, tmp_path, model, method, argument, [], **{argument: HUGE}
    )


@pytest.mark.parametrize("method", ["tune", "estimate_tune_memory"])
def test_a_long_int_inside_the_space_argument_is_refused(
    method: str,
    digit_limit: int,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    space = {"max_depth": {"type": "int", "low": 1, "high": -HUGE}}
    _assert_refused(
        monkeypatch,
        tmp_path,
        _model(tmp_path),
        method,
        "space",
        ["max_depth", "high"],
        value=-HUGE,
        space=space,
    )


def test_the_check_runs_before_the_budget_is_validated(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _assert_refused(
        monkeypatch,
        tmp_path,
        _model(tmp_path),
        "tune",
        "n_trials",
        [],
        n_trials=HUGE,
        memory_budget_bytes=0,
    )


# --- acceptance 2: every parameter of the signature is checked ----------------------


def _assert_all_arguments_checked(
    monkeypatch: pytest.MonkeyPatch, func: Callable[..., Any], module: Any
) -> None:
    """Each parameter of *func* outside ``EXCLUDED`` reaches the check as is."""
    seen: list[tuple[Any, dict[str, Any]]] = []

    def spy(surface: str, cfg: Any, arguments: dict[str, Any]) -> None:
        seen.append((cfg, arguments))
        raise _Reached("check")

    monkeypatch.setattr(module, "refuse_long_ints", spy)
    names = list(inspect.signature(func).parameters)
    expected = {name: object() for name in names if name not in EXCLUDED}
    passed = dict(expected)
    passed.update({name: None for name in EXCLUDED & set(names) if name != "self"})
    receiver = Model.__new__(Model)
    receiver._cfg = object()  # type: ignore[assignment]
    with pytest.raises(_Reached):
        func(receiver, **passed)
    ((cfg, arguments),) = seen
    assert cfg is receiver._cfg
    assert list(arguments) == list(expected)
    assert all(arguments[name] is expected[name] for name in expected)


@pytest.mark.parametrize(
    ("method", "module"),
    [
        ("tune", _model_tuning),
        ("estimate_tune_memory", _model_tune_memory),
        ("restore_tuning", _model_tuning),
    ],
    ids=METHODS,
)
def test_every_argument_of_the_signature_is_checked(
    method: str, module: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    _assert_all_arguments_checked(monkeypatch, getattr(Model, method), module)


def test_the_signature_check_fails_for_a_parameter_that_is_not_passed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    module = types.SimpleNamespace(refuse_long_ints=None)

    def stub(self: Any, data: Any = None, *, old: Any = None, new: Any = None) -> None:
        module.refuse_long_ints("Model.stub", self._cfg, {"old": old})

    with pytest.raises(AssertionError):
        _assert_all_arguments_checked(monkeypatch, stub, module)


# --- acceptance 3: the walk ---------------------------------------------------------


class _Name(str):
    """A ``str`` subclass key none of whose methods may run."""

    def __repr__(self) -> str:
        raise AssertionError("__repr__ ran")

    def __str__(self) -> str:
        raise AssertionError("__str__ ran")

    def __format__(self, spec: str) -> str:
        raise AssertionError("__format__ ran")


def _shared() -> dict[str, Any]:
    shared = [HUGE]
    return {"a": shared, "b": shared}


#: id -> (the ``space=`` argument, the reported path, the reported value).
WALK: dict[str, Callable[[], tuple[Any, list[Any], int]]] = {
    "dict_value": lambda: ({"a": HUGE}, ["a"], HUGE),
    "dict_key": lambda: ({HUGE: 0}, [_bits(HUGE)], HUGE),
    "int_key": lambda: ({5: HUGE}, ["5"], HUGE),
    "list": lambda: ([0, HUGE], [1], HUGE),
    "tuple": lambda: ((0, HUGE), [1], HUGE),
    "set": lambda: ({HUGE}, ["<set member>"], HUGE),
    "frozenset": lambda: (frozenset({HUGE}), ["<set member>"], HUGE),
    "deep": lambda: ({"a": [({"b": [0, HUGE]},)]}, ["a", 0, 0, "b", 1], HUGE),
    "tuple_key": lambda: ({(HUGE,): 0}, ["<key of type tuple>"], HUGE),
    "frozenset_key": lambda: (
        {frozenset({HUGE}): 0},
        ["<key of type frozenset>"],
        HUGE,
    ),
    "float_key": lambda: ({0.5: HUGE}, ["<key of type float>"], HUGE),
    "bool_key": lambda: ({True: HUGE}, ["<key of type bool>"], HUGE),
    "none_key": lambda: ({None: HUGE}, ["<key of type NoneType>"], HUGE),
    "bytes_key": lambda: ({b"key": HUGE}, ["<key of another type>"], HUGE),
    "str_subclass_key": lambda: (
        {_Name("key"): HUGE},
        ["<key of another type>"],
        HUGE,
    ),
    # Order: a key before its value, then each container's own order, depth
    # first, and the first violation ends the walk.
    "key_before_value": lambda: ({HUGE: 10**700}, [_bits(HUGE)], HUGE),
    "first_entry_first": lambda: (
        {"a": [[HUGE]], "b": 10**700},
        ["a", 0, 0],
        HUGE,
    ),
    "value_before_next_key": lambda: ({"a": HUGE, 10**700: 0}, ["a"], HUGE),
    "first_item_first": lambda: ([HUGE, 10**700], [0], HUGE),
    "shared_container": lambda: (_shared(), ["a", 0], HUGE),
    "negative": lambda: ([-HUGE], [0], -HUGE),
}


@pytest.mark.parametrize("case", WALK)
def test_the_walk_reports_the_position(
    case: str, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    space, path, value = WALK[case]()
    _assert_refused(
        monkeypatch,
        tmp_path,
        _model(tmp_path),
        "tune",
        "space",
        path,
        value=value,
        space=space,
    )


def test_the_walk_does_not_recurse(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    depth = sys.getrecursionlimit() * 3
    space: Any = HUGE
    for _ in range(depth):
        space = [space]
    _assert_refused(
        monkeypatch,
        tmp_path,
        _model(tmp_path),
        "tune",
        "space",
        [0] * depth,
        space=space,
    )


def test_the_config_is_walked_before_the_arguments(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _assert_refused(
        monkeypatch,
        tmp_path,
        _params_dict(tmp_path),
        "tune",
        "config",
        ["model", "params", "max_depth"],
        n_trials=10**700,
    )


def test_the_arguments_are_walked_in_signature_order(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _assert_refused(
        monkeypatch,
        tmp_path,
        _model(tmp_path),
        "tune",
        "n_trials",
        [],
        space=[10**700],
        n_trials=HUGE,
    )


def test_the_config_models_are_the_models_of_the_schema_module() -> None:
    from lizyml.core._tune_budget import CONFIG_MODELS

    tree = ast.parse(Path(schema.__file__).read_text(encoding="utf-8"))
    declared = [node for node in tree.body if isinstance(node, ast.ClassDef)]
    # Every class of the module is a pydantic model, read from the source.
    assert all(
        any(isinstance(b, ast.Name) and b.id == "BaseModel" for b in node.bases)
        for node in declared
    )
    assert [c.__name__ for c in CONFIG_MODELS] == [node.name for node in declared]
    assert len(CONFIG_MODELS) == 24
    for model in CONFIG_MODELS:
        assert model is getattr(schema, model.__name__)
        assert model.model_config.get("extra") == "forbid", model
        assert "__getattr__" not in vars(model), model
        assert "__dict__" not in vars(model), model


# --- acceptance 4 (controls): what the walk does not enter --------------------------
# ``memory_budget_bytes=0`` is refused by the statement after the check, so that
# refusal shows the check neither refused the value nor raised on it.

_HOSTILE_METHODS = (
    "__getattribute__",
    "__repr__",
    "__str__",
    "__format__",
    "__eq__",
    "__hash__",
    "__bool__",
    "__len__",
    "__iter__",
    "__getitem__",
    "__contains__",
    "__abs__",
    "__ge__",
    "__index__",
    "__int__",
)


def _ran(*args: Any, **kwargs: Any) -> Any:
    raise AssertionError("a method of a caller's object ran")


def _hostile(base: type, *args: Any) -> Any:
    namespace = {name: _ran for name in _HOSTILE_METHODS}
    return type("Hostile", (base,), namespace)(*args)


class _ClaimsInt:
    @property  # type: ignore[misc]
    def __class__(self) -> type:
        return int


class _HostileMeta(type):
    __hash__ = _ran
    __getattribute__ = _ran
    __eq__ = _ran


class _OfHostileMeta(metaclass=_HostileMeta):
    pass


def _cycle_list() -> Any:
    items: list[Any] = [1]
    items.append(items)
    return items


def _cycle_dict() -> Any:
    items: dict[str, Any] = {}
    items["self"] = items
    return items


NOT_ENTERED: dict[str, Callable[[], Any]] = {
    "int_subclass": lambda: _hostile(int, HUGE),
    "dict_subclass": lambda: _hostile(dict, {"a": HUGE}),
    "list_subclass": lambda: _hostile(list, [HUGE]),
    "claims_int": _ClaimsInt,
    "mappingproxy": lambda: types.MappingProxyType({"a": HUGE}),
    "hostile_metaclass": _OfHostileMeta,
    "bool": lambda: [True, False],
    "edge": lambda: {EDGE: [EDGE, -EDGE]},
    "cycle_list": _cycle_list,
    "cycle_dict": _cycle_dict,
}


def _assert_passes_the_check(model: Model, **kwargs: Any) -> None:
    with pytest.raises(LizyMLError) as caught:
        model.tune(memory_budget_bytes=0, **kwargs)
    assert caught.value.context["reason"] == "invalid_memory_budget"


@pytest.mark.parametrize("case", NOT_ENTERED)
def test_the_walk_does_not_enter_other_types(case: str, tmp_path: Path) -> None:
    _assert_passes_the_check(_model(tmp_path), space=[NOT_ENTERED[case]()])


def test_a_config_subclass_is_not_walked(tmp_path: Path) -> None:
    class _Sub(schema.LizyMLConfig):
        pass

    cfg = fast_config(n_trials=1)
    cfg["model"]["params"]["max_depth"] = HUGE
    model = _model(tmp_path, _Sub.model_validate(cfg))
    _assert_passes_the_check(model)


class _ReprRaises:
    __repr__ = _ran


def test_a_tuple_key_is_not_rendered(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _assert_refused(
        monkeypatch,
        tmp_path,
        _model(tmp_path),
        "tune",
        "space",
        ["<key of type tuple>"],
        space={(_ReprRaises(),): HUGE},
    )


@pytest.mark.parametrize("how", ["assigned", "model_construct"])
def test_a_private_attribute_is_not_walked(how: str, tmp_path: Path) -> None:
    model = _model(tmp_path)
    if how == "assigned":
        model._cfg.training.early_stopping._inner_valid_explicit = HUGE  # type: ignore[assignment]
    else:
        model._cfg.training.early_stopping = schema.EarlyStoppingConfig.model_construct(
            _inner_valid_explicit=HUGE
        )
    assert model._cfg.training.early_stopping._inner_valid_explicit is HUGE
    _assert_passes_the_check(model)


def _early_stopping_with(tmp_path: Path, name: str) -> Model:
    """*name* holding ``HUGE`` in the raw ``__dict__`` of the config model.

    pydantic 2.1 leaves a private name given to ``model_construct`` there;
    later versions do not, so the layout is built by hand.
    """
    model = _model(tmp_path)
    vars(model._cfg.training.early_stopping)[name] = HUGE
    return model


def test_a_private_attribute_in_the_raw_fields_is_not_walked(tmp_path: Path) -> None:
    _assert_passes_the_check(_early_stopping_with(tmp_path, "_inner_valid_explicit"))


def test_a_field_beside_a_private_attribute_is_refused(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    model = _early_stopping_with(tmp_path, "_inner_valid_explicit")
    model._cfg.training.early_stopping.rounds = HUGE
    path = ["training", "early_stopping", "rounds"]
    _assert_refused(monkeypatch, tmp_path, model, "tune", "config", path)


class _PrivateTwin(str):
    """Hashes as the private name, and must not be compared with it."""

    __hash__ = str.__hash__
    __eq__ = _ran


def test_a_raw_field_name_is_not_compared_by_its_own_method(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    model = _early_stopping_with(tmp_path, _PrivateTwin("_inner_valid_explicit"))
    path = ["training", "early_stopping", "<key of another type>"]
    _assert_refused(monkeypatch, tmp_path, model, "tune", "config", path)


# --- acceptance 5: the refusal never writes the value -------------------------------


@pytest.mark.parametrize("case", ["dict_key", "dict_value", "negative"])
def test_the_refusal_does_not_write_the_value(
    case: str,
    digit_limit: int,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    space, path, value = WALK[case]()
    exc = _assert_refused(
        monkeypatch,
        tmp_path,
        _model(tmp_path),
        "tune",
        "space",
        path,
        value=value,
        space=space,
    )
    for text in (str(exc), repr(exc), exc.user_message, repr(exc.context)):
        assert re.search(r"\d{30}", text) is None
    assert _bits(value) in exc.user_message


# --- acceptance 6: the categorical choice refusal -----------------------------------


def _choice_refusal(choice: Any) -> LizyMLError:
    space = {"max_depth": {"type": "categorical", "choices": [choice]}}
    with pytest.raises(LizyMLError) as caught:
        parse_space(space)
    assert caught.value.code is ErrorCode.CONFIG_INVALID
    assert caught.value.context["reason"] == "invalid_choice"
    return caught.value


def test_an_unprintable_choice_is_still_config_invalid(digit_limit: int) -> None:
    # A limit of 0 prints any int, so the case needs a positive one.
    if digit_limit != 640:
        pytest.skip("the choice is unprintable at limit 640")
    exc = _choice_refusal(types.MappingProxyType({"a": HUGE}))
    assert exc.context["bad_value"] == "<unprintable mappingproxy>"
    assert "got <unprintable mappingproxy>." in exc.user_message
    repr(exc)


@pytest.mark.parametrize(
    "choice", [[1, 2], (3,), {"a": 1}, b"ab"], ids=["list", "tuple", "dict", "bytes"]
)
def test_an_ordinary_bad_choice_keeps_its_bad_value(choice: Any) -> None:
    assert _choice_refusal(choice).context["bad_value"] == str(choice)


def test_a_bad_choice_is_written_with_its_type() -> None:
    exc = _choice_refusal([1, 2])
    assert "got [1, 2] (list)." in exc.user_message


# --- acceptance 7 (controls): 640 digits behave as before ---------------------------


def _set_params(cfg: dict[str, Any]) -> None:
    cfg["model"]["params"]["max_depth"] = EDGE


def _set_choice(cfg: dict[str, Any]) -> None:
    cfg["tuning"]["optuna"]["space"]["max_depth"] = {
        "type": "categorical",
        "choices": [EDGE],
    }


def _optuna_takes(choice: int) -> bool:
    """Whether the installed Optuna can sample *choice* as a categorical one.

    The operation ``suggest_categorical`` does on it: Optuna 3.1 compares the
    choices through ``float()``, which overflows for a wide ``int``.
    """
    distribution = optuna.distributions.CategoricalDistribution([choice])
    try:
        distribution.to_internal_repr(choice)
    except OverflowError:
        return False
    return True


@pytest.mark.parametrize("edit", [_set_params, _set_choice], ids=["params", "choice"])
def test_640_digits_in_the_config_still_train(
    edit: Callable[[dict[str, Any]], None], digit_limit: int, tmp_path: Path
) -> None:
    cfg = fast_config(n_trials=1)
    edit(cfg)
    model = _model(tmp_path, cfg)
    if edit is _set_choice and not _optuna_takes(EDGE):
        # The check lets it through; Optuna itself fails on it, as before.
        with pytest.raises(LizyMLError) as caught:
            model.tune()
        assert caught.value.code is ErrorCode.TUNING_FAILED
        assert type(caught.value.__cause__) is OverflowError
        assert "reason" not in caught.value.context
        return
    assert len(model.tune().trials) == 1


@pytest.mark.parametrize(("key", "sign"), [("high", 1), ("low", -1)])
def test_640_digits_on_a_numeric_end_keep_the_space_refusal(
    key: str, sign: int, digit_limit: int, tmp_path: Path
) -> None:
    dim: dict[str, Any] = {"type": "int", "low": 1, "high": 3}
    if key == "low":
        dim = {"type": "float", "low": 0.1, "high": 0.3}
    dim[key] = sign * EDGE
    cfg = fast_config(n_trials=1)
    cfg["tuning"]["optuna"]["space"]["max_depth"] = dim
    with pytest.raises(LizyMLError) as caught:
        _model(tmp_path, cfg).tune()
    assert caught.value.code is ErrorCode.CONFIG_INVALID
    assert caught.value.context["surface"] == "tuning.optuna.space"


def test_640_digits_of_n_trials_are_planned(
    digit_limit: int, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    # The real planning runs; the sentinel is the first step after it.
    seen: list[Any] = []

    def after_planning(plan: Any, trials: Any) -> None:
        seen.append(plan.run_n_trials)
        raise _Reached("planned")

    monkeypatch.setattr(_model_tuning, "refuse_waiting_trials", after_planning)
    with pytest.raises(_Reached):
        _model(tmp_path).tune(n_trials=EDGE)
    assert seen == [EDGE]


# --- the "nothing happened" detectors of acceptance 1 do fire -----------------------


def test_an_accepted_call_opens_the_storage_through_the_spied_names(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    for name in ("create_study", "load_study"):
        monkeypatch.setattr(optuna, name, _raise_reached("storage"))
    with pytest.raises(_Reached, match="storage"):
        _call(_model(tmp_path), "tune", tmp_path)


def test_an_accepted_call_creates_the_run_directory_through_the_spied_name(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(Model, "_ensure_run_dir", _raise_reached("run_dir"))
    with pytest.raises(_Reached, match="run_dir"):
        _call(_model(tmp_path), "tune", tmp_path)


def test_an_accepted_call_leaves_files_and_trains(tmp_path: Path) -> None:
    with record_lightgbm_calls() as calls:
        _call(_model(tmp_path), "tune", tmp_path)
    assert calls["train_params"]
    assert {entry.name for entry in tmp_path.iterdir()} == {"s.db", "out"}
