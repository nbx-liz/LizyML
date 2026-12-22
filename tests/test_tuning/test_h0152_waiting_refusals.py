"""H-0152 (#432) acceptance 7: the refusals before any write.

When the round runs trials, ``Model.tune`` raises ``CONFIG_INVALID`` before
it writes anything (the H-0128 RUNNING-to-FAIL write and the replaced round's
end record included):

* ``reason: "waiting_trial_unattributable"`` (b) for a WAITING row numbered
  below the round's start ``S``, judged first;
* ``reason: "waiting_trial_outside_round"`` (a) for a row a new round claims
  that is a template (``params`` / ``distributions``), carries a malformed
  ``fixed_params``, or fixes a name outside the round's effective space or a
  value outside its dimension (by exact type; a NaN matches a NaN choice).

Invariants pinned here:

* INV-W5: a refusal changes no trial (state, params, distributions, system
  and user attributes) and no study attribute, writes no ``lizyml:`` record,
  FAILs no RUNNING row and trains nothing.
* INV-W6: (b) is judged before (a).
* INV-W7: the diagnostic names parameters only; it never renders a value.
"""

from __future__ import annotations

import types
from collections import OrderedDict, UserDict
from pathlib import Path
from typing import Any

import optuna
import pytest
from optuna.distributions import CategoricalDistribution, IntDistribution
from optuna.trial import FrozenTrial, TrialState

from lizyml import Model
from lizyml.core import _tune_waiting
from lizyml.core.exceptions import ErrorCode, LizyMLError
from lizyml.core.types.search_dim import CategoricalDim, FloatDim, IntDim
from lizyml.tuning.lineage import end_key, round_key
from tests._train_spy import record_lightgbm_calls
from tests.test_tuning._resume_helpers import (
    ProcessDeath,
    die_in_objective,
    fast_config,
    frame,
    space_of,
    url,
)
from tests.test_tuning._waiting_helpers import (
    DISTRIBUTIONS,
    GOOD,
    add_finished,
    add_waiting,
    count_writes,
    full_snapshot,
    lineage_of,
    owner,
    resume,
    round_1,
    starts,
    study_of,
    without_claim,
)

UNATTRIBUTABLE = "waiting_trial_unattributable"
OUTSIDE = "waiting_trial_outside_round"
NAN = float("nan")


def _refused(
    storage: Any,
    cfg: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
    *,
    reason: str,
    trial: int,
    **kw: Any,
) -> LizyMLError:
    """Resume, expect the refusal, and check that nothing changed."""
    before = full_snapshot(storage)
    with monkeypatch.context() as m:
        writes = count_writes(m)
        with record_lightgbm_calls() as calls, pytest.raises(LizyMLError) as info:
            resume(storage, cfg, **{"n_trials": 1, **kw})
    exc = info.value
    assert exc.code is ErrorCode.CONFIG_INVALID
    assert exc.context["reason"] == reason
    assert exc.context["trial"] == trial
    assert exc.context["surface"] == "tuning.study"
    assert writes == {"attrs": [], "fail_running": []}
    assert calls["train_params"] == [] and calls["dataset_kwargs"] == []
    assert full_snapshot(storage) == before
    return exc


# ---------------------------------------------------------------------------
# (b): a WAITING row below the round's start
# ---------------------------------------------------------------------------


def test_the_damaged_study_of_case_c_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    storage, cfg = round_1(tmp_path)
    for lr in (0.07, 0.08, 0.09):
        study_of(storage).enqueue_trial({"num_leaves": 5, "learning_rate": lr})
    with monkeypatch.context() as m:
        without_claim(m)  # the two resumes the code before H-0152 ran
        for _ in range(2):
            with pytest.raises(LizyMLError):
                resume(storage, cfg, n_trials=1)
    lineage, trials = lineage_of(storage)
    assert starts(lineage) == [0, 5, 5]
    assert trials[4].state is TrialState.WAITING
    _refused(storage, cfg, monkeypatch, reason=UNATTRIBUTABLE, trial=4)


def test_an_open_round_stopped_before_optimize_by_the_old_code_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    storage, cfg = round_1(tmp_path)
    study_of(storage).enqueue_trial(dict(GOOD))

    def die(self: Any, *args: Any, **kwargs: Any) -> None:
        raise ProcessDeath("died after the round record")

    with monkeypatch.context() as m:
        without_claim(m)
        m.setattr(Model, "_run_tune_round", die)
        with pytest.raises(ProcessDeath):
            resume(storage, cfg, n_trials=1)
    lineage, _ = lineage_of(storage)
    assert lineage.state == "open" and starts(lineage) == [0, 3]
    _refused(storage, cfg, monkeypatch, reason=UNATTRIBUTABLE, trial=2, n_trials=None)


def test_a_waiting_row_followed_by_a_finished_row_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    storage, cfg = round_1(tmp_path)
    study_of(storage).enqueue_trial(dict(GOOD))
    add_finished(storage)
    _refused(storage, cfg, monkeypatch, reason=UNATTRIBUTABLE, trial=2)


def test_a_waiting_row_left_by_a_round_that_ran_no_trial_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    storage, cfg = round_1(tmp_path)
    study_of(storage).enqueue_trial(dict(GOOD))
    with pytest.raises(LizyMLError) as zero:
        resume(storage, cfg, n_trials=0)
    assert zero.value.code is ErrorCode.TUNING_FAILED
    _refused(storage, cfg, monkeypatch, reason=UNATTRIBUTABLE, trial=2)


def test_b_is_judged_before_a(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    storage, cfg = round_1(tmp_path)
    study_of(storage).enqueue_trial(dict(GOOD))  # #2, below S
    add_finished(storage)  # #3
    study_of(storage).enqueue_trial(
        {**GOOD, "num_leaves": 50}, skip_if_exists=False
    )  # #4, claimed and outside the space
    _refused(storage, cfg, monkeypatch, reason=UNATTRIBUTABLE, trial=2)


# ---------------------------------------------------------------------------
# (a): a claimed row outside the new round -- after a closed round and on the
# H-0128 replacement path
# ---------------------------------------------------------------------------


def _max_depth(choices: list[Any] | None = None) -> dict[str, Any]:
    if choices is None:
        return {"type": "int", "low": 3, "high": 5}
    return {"type": "categorical", "choices": choices}


def _enqueue(fixed: dict[str, Any]) -> Any:
    def add(storage: Any) -> None:
        study_of(storage).enqueue_trial(fixed, skip_if_exists=False)

    return add


def _system(fixed: Any) -> Any:
    def add(storage: Any) -> None:
        add_waiting(storage, system_attrs={"fixed_params": fixed})

    return add


class _Name(str):
    """A ``str`` subclass with nothing overridden."""


def _subkeyed(fixed: dict[str, Any]) -> dict[str, Any]:
    return {_Name(name): value for name, value in fixed.items()}


def _template(storage: Any) -> None:
    add_waiting(
        storage,
        params={"num_leaves": 5},
        distributions={"num_leaves": DISTRIBUTIONS["num_leaves"]},
    )


def _template_unsortable(storage: Any) -> None:
    """A template whose ``params`` keys cannot be sorted (an ``int`` beside a
    ``str``), which the strict lineage reading would sort."""
    add_waiting(
        storage,
        params={7: 1, "unrouted": 2},
        distributions={7: IntDistribution(0, 9), "unrouted": IntDistribution(0, 9)},
    )


def _system_key(key: Any, value: Any) -> Any:
    def add(storage: Any) -> None:
        add_waiting(storage, system_attrs={key: value})

    return add


#: (id, how the row is added, the max_depth declaration or None, names,
#: needs an in-memory storage). SQLite JSON-encodes system attributes: a
#: non-str key comes back as a str, and an int above Python's digit limit
#: cannot be encoded, so those two rows use an in-memory storage.
NL, LR, MD, FP = "num_leaves", "learning_rate", "max_depth", "fixed_params"
OUTSIDE_CASES: list[tuple[str, Any, Any, list[str], bool]] = [
    ("int_out_of_range", _enqueue({**GOOD, NL: 50}), None, [NL], False),
    ("float_out_of_range", _enqueue({**GOOD, LR: 0.9}), None, [LR], False),
    ("huge_int_on_float", _enqueue({**GOOD, LR: 10**400}), None, [LR], False),
    ("int_above_digit_limit", _system({**GOOD, LR: 10**5000}), None, [LR], True),
    ("unknown_name", _enqueue({**GOOD, "zzz": 1}), None, ["zzz"], False),
    ("float_on_int", _enqueue({**GOOD, NL: 5.0}), None, [NL], False),
    ("bool_on_float", _enqueue({**GOOD, LR: True}), None, [LR], False),
    ("bool_on_int", _enqueue({**GOOD, NL: True}), None, [NL], False),
    ("zero_on_log", _enqueue({**GOOD, LR: 0}), None, [LR], False),
    ("cat_true_vs_1", _enqueue({**GOOD, MD: True}), [1], [MD], False),
    ("cat_float_vs_int", _enqueue({**GOOD, MD: 3.0}), [3], [MD], False),
    ("template", _template, None, ["params"], False),
    ("fixed_params_list", _system([1, 2]), None, [FP], False),
    ("fixed_params_none", _system(None), None, [FP], False),
    ("fixed_params_int_key", _system({1: 5, LR: 0.1}), None, [FP], True),
    # Exact types (#432 issuecomment-7252470425): exactly a `dict` with
    # exactly-`str` keys; SQLite would turn both back into plain ones.
    ("fixed_params_ordered_dict", _system(OrderedDict(GOOD)), None, [FP], True),
    ("fixed_params_str_subclass_key", _system(_subkeyed(GOOD)), None, [FP], True),
    # #432 issuecomment-7254057093: a `str`-subclass system key whose plain
    # value is "fixed_params" is a malformed `fixed_params`.
    ("system_key_str_subclass", _system_key(_Name(FP), dict(GOOD)), None, [FP], True),
    # A template the strict lineage reading cannot sort is still (a).
    ("template_unsortable_keys", _template_unsortable, None, ["params"], True),
]


def _space(cfg: dict[str, Any], choices: Any, replacing: bool) -> Any:
    """The resume's ``space=``: a max_depth declaration, or none after a
    closed round; a replacement needs a different space either way."""
    if choices is None and not replacing:
        return None
    space = space_of(cfg)
    space["max_depth"] = _max_depth(choices)
    return space


def _open_round_with_running_row(storage: Any, cfg: dict[str, Any]) -> None:
    """Round 1 closed; round 2 open, #2 left RUNNING, no COMPLETE."""
    model = Model(cfg, data=frame())
    model.tune(storage=storage, study_name="s")
    with pytest.MonkeyPatch.context() as m:
        die_in_objective(m, model, at_call=1)
        with pytest.raises(ProcessDeath):
            model.tune(resume=True, n_trials=1)


@pytest.mark.parametrize("replacing", [False, True], ids=["closed", "replacement"])
@pytest.mark.parametrize(
    ("add_row", "choices", "names", "in_memory"),
    [case[1:] for case in OUTSIDE_CASES],
    ids=[case[0] for case in OUTSIDE_CASES],
)
def test_a_claimed_row_outside_the_round_is_refused(
    add_row: Any,
    choices: Any,
    names: list[str],
    in_memory: bool,
    replacing: bool,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    storage: Any = optuna.storages.InMemoryStorage() if in_memory else url(tmp_path)
    cfg = fast_config(n_trials=2)
    if replacing:
        _open_round_with_running_row(storage, cfg)
    else:
        round_1(tmp_path, cfg=cfg, storage=storage)
    add_row(storage)
    claimed = len(study_of(storage).trials) - 1
    exc = _refused(
        storage,
        cfg,
        monkeypatch,
        reason=OUTSIDE,
        trial=claimed,
        space=_space(cfg, choices, replacing),
    )
    assert exc.context["names"] == names
    # A wrong row shape cannot be fixed by a space=; a name or value may be.
    fixable = names not in (["params"], ["fixed_params"])
    assert ("space=" in exc.user_message) is fixable
    assert "new study" in exc.user_message
    # Names only: no value is rendered (10**5000 cannot be).
    assert "0000000000" not in exc.user_message
    assert all(type(v) in (str, int, list) for v in exc.context.values())
    if replacing:
        study = study_of(storage)
        assert study.trials[2].state is TrialState.RUNNING
        assert end_key(2) not in study.user_attrs
        assert round_key(3) not in study.user_attrs


class _HashesLikeFixedParams(str):
    """A system-attribute key that collides with ``"fixed_params"`` and whose
    equality raises once armed (a lookup would run it)."""

    armed = False

    def __hash__(self) -> int:
        return hash(FP)

    def __eq__(self, other: object) -> bool:
        if _HashesLikeFixedParams.armed:
            raise RuntimeError("a key's __eq__ ran")
        return str.__eq__(self, other)


def test_a_hostile_system_key_spelling_fixed_params_is_refused_unrun(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A ``str``-subclass key whose plain value is ``"fixed_params"`` makes
    the row malformed, and LizyML's scan runs none of its methods: (a) names
    ``fixed_params`` and the study is unchanged. (Optuna's own lookup would
    run its ``__eq__`` at run time; that is out of scope, #432
    issuecomment-7254057093, and the refusal comes first.)"""
    storage = optuna.storages.InMemoryStorage()
    cfg = fast_config(n_trials=2)
    round_1(tmp_path, cfg=cfg, storage=storage)
    add_waiting(storage, system_attrs={_HashesLikeFixedParams(FP): dict(GOOD)})
    before = full_snapshot(storage)
    with monkeypatch.context() as m:
        writes = count_writes(m)
        m.setattr(_HashesLikeFixedParams, "armed", True)
        with record_lightgbm_calls() as calls, pytest.raises(LizyMLError) as info:
            resume(storage, cfg, n_trials=1)
    exc = info.value
    assert exc.code is ErrorCode.CONFIG_INVALID
    assert exc.context == {
        "reason": OUTSIDE,
        "trial": 2,
        "names": [FP],
        "surface": "tuning.study",
    }
    assert writes == {"attrs": [], "fail_running": []}
    assert calls["train_params"] == [] and calls["dataset_kwargs"] == []
    assert full_snapshot(storage) == before


def test_the_scan_runs_no_method_of_a_key_beside_fixed_params() -> None:
    """The in-scope promise, checked on the scan itself: a colliding hostile
    key beside a real ``fixed_params`` (a shape on which Optuna's own deep
    copy and lookup would run its ``__eq__``, out of scope) is ignored, and
    the fixed values are judged without running any key's method."""
    # Built before arming: inserting FP beside the colliding key runs its
    # `__eq__` (as Optuna's deep copy would).
    good: dict[Any, Any] = {_HashesLikeFixedParams("zzz"): 1, FP: dict(GOOD)}
    bad: dict[Any, Any] = {_HashesLikeFixedParams("zzz"): 1, FP: {**GOOD, NL: 50}}
    dims = {dim.name: dim for dim in _fast_dims()}

    def row(system: dict[Any, Any]) -> Any:
        return types.SimpleNamespace(params={}, distributions={}, system_attrs=system)

    with pytest.MonkeyPatch.context() as m:
        m.setattr(_HashesLikeFixedParams, "armed", True)
        assert _tune_waiting._outside_names(row(good), dims) == ([], False)
        assert _tune_waiting._outside_names(row(bad), dims) == ([NL], False)


class _SpyKey(str):
    """A system-attribute key whose ``__hash__`` and ``__eq__`` raise once
    armed: the scan must run neither, whatever mapping holds it."""

    armed = False

    def __hash__(self) -> int:
        if _SpyKey.armed:
            raise RuntimeError("a key's __hash__ ran")
        return str.__hash__(self)

    def __eq__(self, other: object) -> bool:
        if _SpyKey.armed:
            raise RuntimeError("a key's __eq__ ran")
        return str.__eq__(self, other)


@pytest.mark.parametrize("mapping", [dict, OrderedDict])
def test_the_scan_runs_neither_hash_nor_eq_of_a_key(mapping: type) -> None:
    """#432 issuecomment-7254701423: the scan walks the keys with the base
    ``dict`` iteration, so neither a key's ``__hash__`` nor its ``__eq__``
    runs, also when the system attributes are an ``OrderedDict`` (whose own
    ``items()`` hashes every key)."""
    dims = {dim.name: dim for dim in _fast_dims()}
    # Built before arming: building the mapping hashes the keys.
    good = mapping([(_SpyKey("external_note"), 1), (FP, dict(GOOD))])
    bad = mapping([(_SpyKey("external_note"), 1), (FP, {**GOOD, NL: 50})])
    spelled = mapping([(_SpyKey(FP), dict(GOOD))])

    def row(system: Any) -> Any:
        return types.SimpleNamespace(params={}, distributions={}, system_attrs=system)

    with pytest.MonkeyPatch.context() as m:
        m.setattr(_SpyKey, "armed", True)
        assert _tune_waiting._outside_names(row(good), dims) == ([], False)
        assert _tune_waiting._outside_names(row(bad), dims) == ([NL], False)
        assert _tune_waiting._outside_names(row(spelled), dims) == ([FP], True)


def test_system_attributes_that_are_not_a_dict_are_malformed() -> None:
    """#432 issuecomment-7254701423: system attributes that are not a
    ``dict`` instance make the row malformed (``names: ["fixed_params"]``)."""
    dims = {dim.name: dim for dim in _fast_dims()}
    system = types.MappingProxyType({FP: dict(GOOD)})
    row = types.SimpleNamespace(params={}, distributions={}, system_attrs=system)
    assert _tune_waiting._outside_names(row, dims) == ([FP], True)


class _PosesAsDict(UserDict):  # type: ignore[type-arg]
    """A mapping whose ``__class__`` claims ``dict``: ``isinstance`` passes."""

    @property  # type: ignore[misc]
    def __class__(self) -> type:  # noqa: D401
        return dict


def test_system_attributes_are_judged_by_their_actual_type() -> None:
    """#432 issuecomment-7254903378: a mapping that reports ``dict`` through
    ``__class__`` is judged by ``type()``, so the row is malformed (no raw
    ``TypeError`` from ``dict.items``)."""
    dims = {dim.name: dim for dim in _fast_dims()}
    system = _PosesAsDict({FP: dict(GOOD)})
    assert isinstance(system, dict)  # the disguise works on `isinstance`
    row = types.SimpleNamespace(params={}, distributions={}, system_attrs=system)
    assert _tune_waiting._outside_names(row, dims) == ([FP], True)


def _real_storages(tmp_path: Path) -> list[Any]:
    """In-memory, SQLite and journal storages, as this Optuna provides them."""
    storages: list[Any] = [optuna.storages.InMemoryStorage(), url(tmp_path)]
    journal = getattr(optuna.storages, "journal", None)
    backend = getattr(journal, "JournalFileBackend", None)
    if backend is None:  # Optuna before 4.0
        backend = optuna.storages.JournalFileStorage
    storages.append(
        optuna.storages.JournalStorage(backend(str(tmp_path / "journal.log")))
    )
    return storages


@pytest.mark.parametrize("index", [0, 1, 2], ids=["inmemory", "sqlite", "journal"])
@pytest.mark.parametrize("enqueue", [True, False], ids=["enqueue", "add_trial"])
def test_real_storages_return_plain_system_attributes(
    tmp_path: Path, index: int, enqueue: bool
) -> None:
    """#432 issuecomment-7254903378: the system attributes a real storage
    returns for a WAITING row are exactly a ``dict`` with exactly-``str``
    keys, so the malformed branch never fires on an ordinary row, and the
    row's fixed values are judged."""
    storage = _real_storages(tmp_path)[index]
    study = optuna.create_study(study_name="s", storage=storage)
    if enqueue:
        study.enqueue_trial(dict(GOOD))
    else:
        add_waiting(storage, system_attrs={FP: dict(GOOD)})
    (row,) = optuna.load_study(study_name="s", storage=storage).trials
    assert row.state is TrialState.WAITING
    assert type(row.system_attrs) is dict
    assert all(type(k) is str for k in row.system_attrs)
    dims = {dim.name: dim for dim in _fast_dims()}
    assert _tune_waiting._outside_names(row, dims) == ([], False)


def _fast_dims() -> list[Any]:
    """``fast_config``'s space as LizyML dimensions."""
    return [IntDim(NL, 4, 8), FloatDim(LR, 0.05, 0.3, log=True)]


def test_other_system_metadata_is_ignored_and_the_row_is_sampled(
    tmp_path: Path,
) -> None:
    """Control (#432 issuecomment-7254057093): a row whose only system
    metadata is a plain ``str``-subclass key unrelated to ``fixed_params``
    has no fixed values, completes in the new round and samples every
    dimension."""

    class MetadataKey(str):
        pass

    storage = optuna.storages.InMemoryStorage()
    cfg = fast_config(n_trials=2)
    round_1(tmp_path, cfg=cfg, storage=storage)
    add_waiting(storage, system_attrs={MetadataKey("external_note"): 1})
    resume(storage, cfg, n_trials=1)
    lineage, trials = lineage_of(storage)
    assert lineage.state == "completed", lineage.reason
    assert owner(lineage, 2) == 2
    assert trials[2].state is TrialState.COMPLETE
    assert set(trials[2].params) == {NL, LR}


def test_the_replacement_path_refuses_b_too(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    storage = url(tmp_path)
    cfg = fast_config(n_trials=2)
    _open_round_with_running_row(storage, cfg)
    study_of(storage).enqueue_trial(dict(GOOD))  # #3
    add_finished(storage, TrialState.FAIL)  # #4: #3 is no longer trailing
    _refused(
        storage,
        cfg,
        monkeypatch,
        reason=UNATTRIBUTABLE,
        trial=3,
        space=_space(cfg, None, replacing=True),
    )
    study = study_of(storage)
    assert study.trials[2].state is TrialState.RUNNING
    assert end_key(2) not in study.user_attrs


# ---------------------------------------------------------------------------
# (a) decides a claimed template even when the previous round could not read
# its values: a name the round never declared (the lineage's name checks) or
# a value its recorded grid cannot decode (the smart-value check)
# ---------------------------------------------------------------------------

#: A stepped dimension no trial has sampled yet, so a template may store a
#: categorical value under its name (Optuna refuses a second distribution
#: kind only against an earlier trial's).
FF_STEPPED = {"type": "float", "low": 0.5, "high": 1.0, "step": 0.1}


def _template_new_name(storage: Any) -> None:
    add_waiting(
        storage,
        params={"max_depth": 3},
        distributions={"max_depth": IntDistribution(3, 5)},
    )


def _template_off_grid(storage: Any) -> None:
    add_waiting(
        storage,
        params={"feature_fraction": "bad"},
        distributions={"feature_fraction": CategoricalDistribution(["bad"])},
    )


def _declare_stepped_in_a_no_trial_round(storage: Any, cfg: dict[str, Any]) -> None:
    """A round that runs no trial records ``feature_fraction`` on a step grid."""
    space = space_of(cfg)
    space["feature_fraction"] = dict(FF_STEPPED)
    with pytest.raises(LizyMLError) as zero:
        resume(storage, cfg, n_trials=0, space=space)
    assert zero.value.code is ErrorCode.TUNING_FAILED


def test_a_claimed_template_with_a_name_the_round_never_declared_is_a(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The lineage's name checks read a WAITING template against round 1,
    which never declared ``max_depth``; the new round claims the row, so (a)
    decides it, even though the ``space=`` declares the name."""
    storage, cfg = round_1(tmp_path)
    _template_new_name(storage)
    space = space_of(cfg)
    space["max_depth"] = _max_depth()
    exc = _refused(storage, cfg, monkeypatch, reason=OUTSIDE, trial=2, space=space)
    assert exc.context["names"] == ["params"]


def test_a_replaced_rounds_template_with_a_name_it_never_declared_is_a(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    storage = url(tmp_path)
    cfg = fast_config(n_trials=2)
    _open_round_with_running_row(storage, cfg)
    _template_new_name(storage)  # #3, behind the RUNNING #2
    space = space_of(cfg)
    space["max_depth"] = _max_depth()
    exc = _refused(storage, cfg, monkeypatch, reason=OUTSIDE, trial=3, space=space)
    assert exc.context["names"] == ["params"]
    study = study_of(storage)
    assert study.trials[2].state is TrialState.RUNNING
    assert end_key(2) not in study.user_attrs


def test_a_claimed_template_off_the_recorded_grid_is_a(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The smart-value check decodes a template's value on the grid of the
    round it falls in; "bad" is not a number, and the new round claims the
    row, so (a) decides it instead of a raw ``ValueError``."""
    storage, cfg = round_1(tmp_path)
    _declare_stepped_in_a_no_trial_round(storage, cfg)
    _template_off_grid(storage)  # #2, in the no-trial round 2's range
    assert lineage_of(storage)[0].state == "inconsistent"  # H-0154
    lineage, _ = lineage_of(storage, without_waiting=True)
    assert lineage.state == "failed" and owner(lineage, 2) == 2
    exc = _refused(storage, cfg, monkeypatch, reason=OUTSIDE, trial=2)
    assert exc.context["names"] == ["params"]


def test_a_template_below_the_start_the_lineage_cannot_read_is_b(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A template the lineage reads as outside round 1, followed by a
    finished row: not claimed, so (b) decides it (not ``inconsistent``)."""
    storage, cfg = round_1(tmp_path)
    _template_new_name(storage)  # #2
    add_finished(storage)  # #3: #2 is no longer trailing
    space = space_of(cfg)
    space["max_depth"] = _max_depth()
    _refused(storage, cfg, monkeypatch, reason=UNATTRIBUTABLE, trial=2, space=space)


def test_the_estimate_and_the_reader_keep_the_strict_verdict(
    tmp_path: Path,
) -> None:
    """Only ``tune`` reads a claimed template as run: ``estimate_tune_memory``
    (H-0150 unchanged) and ``read_study_lineage`` still say ``inconsistent``."""
    from lizyml.tuning import read_study_lineage

    storage, cfg = round_1(tmp_path)
    _template_new_name(storage)
    space = space_of(cfg)
    space["max_depth"] = _max_depth()
    with pytest.raises(LizyMLError) as info:
        Model(cfg, data=frame()).estimate_tune_memory(
            resume=True, storage=storage, study_name="s", n_trials=1, space=space
        )
    assert info.value.code is ErrorCode.CONFIG_INVALID
    assert info.value.context["state"] == "inconsistent"
    assert read_study_lineage(storage, "s").state == "inconsistent"


def test_an_open_rounds_template_with_an_undeclared_name_stays_inconsistent(
    tmp_path: Path,
) -> None:
    """Control: an open round runs the rows in its range, so the lineage's
    name check still refuses a template it could not read (as before)."""
    storage = url(tmp_path)
    cfg = fast_config(n_trials=2)
    _open_round_with_running_row(storage, cfg)
    _template_new_name(storage)  # #3, in round 2's range
    before = full_snapshot(storage)
    with pytest.raises(LizyMLError) as info:
        resume(storage, cfg, n_trials=None)
    assert info.value.code is ErrorCode.CONFIG_INVALID
    assert info.value.context["state"] == "inconsistent"
    assert full_snapshot(storage) == before


def test_a_no_trial_rounds_template_with_an_undeclared_name_stays_inconsistent(
    tmp_path: Path,
) -> None:
    """Control: a round that runs no trial claims no row, so the template stays
    in round 1, whose space never declared its name (as before)."""
    storage, cfg = round_1(tmp_path)
    _template_new_name(storage)
    space = space_of(cfg)
    space["max_depth"] = _max_depth()
    before = full_snapshot(storage)
    with pytest.raises(LizyMLError) as info:
        resume(storage, cfg, n_trials=0, space=space)
    assert info.value.code is ErrorCode.CONFIG_INVALID
    assert info.value.context["state"] == "inconsistent"
    assert full_snapshot(storage) == before


# ---------------------------------------------------------------------------
# Controls: rows (a) does not refuse
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("replacing", [False, True], ids=["closed", "replacement"])
@pytest.mark.parametrize(
    ("choices", "value"), [([3], 3), ([NAN], NAN)], ids=["int_vs_int", "nan_vs_nan"]
)
def test_a_categorical_value_of_the_same_type_is_claimed_and_run(
    choices: list[Any],
    value: Any,
    replacing: bool,
    tmp_path: Path,
) -> None:
    storage = url(tmp_path)
    cfg = fast_config(n_trials=2)
    if replacing:
        _open_round_with_running_row(storage, cfg)
    else:
        round_1(tmp_path, cfg=cfg, storage=storage)
    study_of(storage).enqueue_trial({**GOOD, "max_depth": value}, skip_if_exists=False)
    claimed = len(study_of(storage).trials) - 1
    space = space_of(cfg)
    space["max_depth"] = _max_depth(choices)
    try:
        resume(storage, cfg, n_trials=1, space=space)
    except LizyMLError as exc:
        # A NaN max_depth may fail to train; the row was still admitted.
        assert exc.code is ErrorCode.TUNING_FAILED
    lineage, trials = lineage_of(storage)
    assert lineage.state in ("completed", "failed"), lineage.reason
    assert trials[claimed].state is not TrialState.WAITING
    assert owner(lineage, claimed) == lineage.rounds[-1].round
    assert lineage.rounds[-1].start_trial == claimed
    if value == 3:
        assert trials[claimed].state is TrialState.COMPLETE


def test_a_widened_space_resumes_a_row_refused_for_its_range(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    storage, cfg = round_1(tmp_path)
    study_of(storage).enqueue_trial({**GOOD, "num_leaves": 50}, skip_if_exists=False)
    _refused(storage, cfg, monkeypatch, reason=OUTSIDE, trial=2)
    space = space_of(cfg)
    space["num_leaves"] = {"type": "int", "low": 4, "high": 64}
    resume(storage, cfg, n_trials=1, space=space)
    lineage, trials = lineage_of(storage)
    assert lineage.state == "completed"
    assert trials[2].state is TrialState.COMPLETE
    assert trials[2].params["num_leaves"] == 50
    assert owner(lineage, 2) == 2


@pytest.mark.parametrize(
    ("name", "value", "refused_dim", "retry_dim"),
    [
        (
            "feature_fraction",
            0.5,
            {"type": "categorical", "choices": [0.6, 0.8]},
            {"type": "float", "low": 0.5, "high": 1.0},
        ),
        (
            "lambda_l1",
            0,
            {"type": "float", "low": 0.001, "high": 10.0, "log": True},
            {"type": "float", "low": 0.0, "high": 1.0},
        ),
    ],
    ids=["choices_to_range", "log_to_linear"],
)
def test_a_dimension_first_declared_by_the_refused_call_may_change_kind(
    name: str,
    value: Any,
    refused_dim: dict[str, Any],
    retry_dim: dict[str, Any],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The migration guide's recovery examples, run for real: the refusal
    writes no round, so a dimension the refused call introduced may be
    declared again with another kind or scale, and the estimator trains on
    the fixed value."""
    storage, cfg = round_1(tmp_path)
    study_of(storage).enqueue_trial({**GOOD, name: value}, skip_if_exists=False)
    space = space_of(cfg)
    space[name] = refused_dim
    exc = _refused(storage, cfg, monkeypatch, reason=OUTSIDE, trial=2, space=space)
    assert exc.context["names"] == [name]
    space[name] = retry_dim
    resume(storage, cfg, n_trials=1, space=space)
    lineage, trials = lineage_of(storage)
    assert lineage.state == "completed", lineage.reason
    assert trials[2].state is TrialState.COMPLETE
    assert trials[2].params[name] == value
    assert owner(lineage, 2) == 2


# ---------------------------------------------------------------------------
# The operation table (#432 issuecomment-7255229559): every operation on a
# stored row's objects is (a) a base-type operation after a `type()`
# judgment, or (b) a read of a value Optuna built. Each row is pinned with
# hostile objects whose own methods raise once armed (after the row is
# built: building one runs them, as Optuna's deep copy would).
# ---------------------------------------------------------------------------


class _Arm:
    on = False


def _trap(method: str, fallback: Any) -> Any:
    def run(self: Any, *args: Any, **kwargs: Any) -> Any:
        if _Arm.on:
            raise AssertionError(f"{type(self).__name__}.{method} ran")
        return fallback(self, *args, **kwargs)

    return run


#: The methods of a stored mapping a truth test, a lookup, an iteration, a
#: comparison or a hash would run.
DICT_METHODS = [
    "__bool__",
    "__len__",
    "__iter__",
    "__eq__",
    "__hash__",
    "__getitem__",
    "__contains__",
    "keys",
    "items",
    "values",
    "get",
]
_DICT_FALLBACK: dict[str, Any] = {
    "__bool__": lambda self: dict.__len__(self) != 0,
    "__hash__": lambda self: id(self),
}


def _hostile_dict(method: str) -> type:
    fallback = _DICT_FALLBACK.get(method) or getattr(dict, method)
    return type(f"_Hostile_{method}", (dict,), {method: _trap(method, fallback)})


class _ReportsEmpty(dict):  # type: ignore[type-arg]
    """A non-empty mapping whose truth test and length say empty."""

    def __bool__(self) -> bool:
        return False

    def __len__(self) -> int:
        return 0


#: The methods of a stored scalar a comparison, a hash, a conversion or a
#: formatting would run (those its base type has).
SCALAR_METHODS = [
    "__eq__",
    "__ne__",
    "__lt__",
    "__le__",
    "__gt__",
    "__ge__",
    "__hash__",
    "__bool__",
    "__len__",
    "__index__",
    "__int__",
    "__float__",
    "__str__",
    "__repr__",
    "__format__",
]


def _hostile_scalar(base: type) -> type:
    methods = {
        m: _trap(m, getattr(base, m)) for m in SCALAR_METHODS if hasattr(base, m)
    }
    return type(f"_Hostile_{base.__name__}", (base,), methods)


class _MetaTrap(type):
    """A metaclass whose class equality raises once armed."""

    def __eq__(cls, other: object) -> bool:
        if _Arm.on:
            raise AssertionError("a metaclass __eq__ ran")
        return type.__eq__(cls, other)

    __hash__ = type.__hash__


class _OddValue(metaclass=_MetaTrap):
    pass


BOOSTING = "boosting"
#: ``fast_config``'s space plus a categorical dimension of ``str`` choices.
TABLE_DIMS = (*_fast_dims(), CategoricalDim(BOOSTING, ("gbdt", "dart")))
TABLE_PLAN = types.SimpleNamespace(
    kind="next",
    round_number=2,
    start_trial=2,
    effective=TABLE_DIMS,
    runs_optimize=True,
)


def _row(**fields: Any) -> FrozenTrial:
    """WAITING trial #2, built directly (no deep copy runs its objects)."""
    values: dict[str, Any] = {"params": {}, "distributions": {}, "system_attrs": {}}
    values.update(fields)
    return FrozenTrial(
        number=2,
        state=TrialState.WAITING,
        value=None,
        datetime_start=None,
        datetime_complete=None,
        user_attrs={},
        intermediate_values={},
        trial_id=2,
        **values,
    )


def _verdict(row: FrozenTrial) -> Any:
    """The refusal's context for *row* with every trap armed (None: admitted)."""
    with pytest.MonkeyPatch.context() as m:
        m.setattr(_Arm, "on", True)
        try:
            _tune_waiting.refuse_waiting_trials(TABLE_PLAN, [row])
        except LizyMLError as exc:
            assert exc.code is ErrorCode.CONFIG_INVALID
            return exc.context
    return None


def _outside(names: list[str]) -> dict[str, Any]:
    return {"reason": OUTSIDE, "trial": 2, "names": names, "surface": "tuning.study"}


TEMPLATE_VALUES = {
    "params": {NL: 5},
    "distributions": {NL: DISTRIBUTIONS[NL]},
}


@pytest.mark.parametrize("method", DICT_METHODS)
@pytest.mark.parametrize("field", ["params", "distributions"])
def test_a_template_field_is_judged_by_its_base_length(field: str, method: str) -> None:
    """Table rows 1-2: ``params`` / ``distributions`` are judged by
    ``issubclass(type(x), dict)`` and ``dict.__len__``; none of the
    mapping's own methods runs. Non-empty: a template (``["params"]``);
    empty: no template, and the row is judged on (no fixed values)."""
    cls = _hostile_dict(method)
    full = _row(**{field: cls(TEMPLATE_VALUES[field])})
    assert type(getattr(full, field)) is cls and dict.__len__(getattr(full, field))
    assert _verdict(full) == _outside(["params"])
    assert _verdict(_row(**{field: cls()})) is None


@pytest.mark.parametrize("field", ["params", "distributions"])
def test_a_template_that_reports_empty_is_still_a_template(field: str) -> None:
    """The defect of loop round 5 (#432 issuecomment-7255229559): a
    non-empty template whose ``__bool__`` and ``__len__`` say empty."""
    value = _ReportsEmpty(TEMPLATE_VALUES[field])
    assert not value and dict.__len__(value) == 1
    assert _verdict(_row(**{field: value})) == _outside(["params"])


@pytest.mark.parametrize(
    "value",
    [types.MappingProxyType({}), [], (), None, _PosesAsDict()],
    ids=["mappingproxy", "list", "tuple", "none", "poses_as_dict"],
)
@pytest.mark.parametrize("field", ["params", "distributions"])
def test_a_template_field_that_is_not_a_dict_is_a_template(
    field: str, value: Any
) -> None:
    """A ``params`` / ``distributions`` whose actual type is not a ``dict``
    (or a subclass) is a template, empty or not: no length is asked of it."""
    assert _verdict(_row(**{field: value})) == _outside(["params"])


@pytest.mark.parametrize("method", DICT_METHODS)
def test_system_attributes_of_a_hostile_subclass_are_read_by_base_operations(
    method: str,
) -> None:
    """Table row 3: the system attributes are walked with ``dict.items``
    after ``issubclass(type(x), dict)``; none of their own methods runs."""
    cls = _hostile_dict(method)
    assert _verdict(_row(system_attrs=cls({FP: dict(GOOD)}))) is None
    assert _verdict(_row(system_attrs=cls({FP: {**GOOD, NL: 50}}))) == _outside([NL])
    assert _verdict(_row(system_attrs=cls({"external_note": 1}))) is None


@pytest.mark.parametrize("method", DICT_METHODS)
def test_a_fixed_params_value_of_a_dict_subclass_is_malformed_unrun(
    method: str,
) -> None:
    """Table row 6: the ``fixed_params`` value is exactly a ``dict`` or the
    row is malformed (``["fixed_params"]``); its own methods never run."""
    row = _row(system_attrs={FP: _hostile_dict(method)(GOOD)})
    assert _verdict(row) == _outside([FP])


@pytest.mark.parametrize("method", ["__hash__", "__eq__", "__str__", "__len__"])
def test_a_fixed_name_of_a_str_subclass_is_malformed_unrun(method: str) -> None:
    """Table row 7: a fixed name is exactly a ``str`` or the row is
    malformed; the name's own methods never run."""
    methods = {"__hash__": str.__hash__, method: _trap(method, getattr(str, method))}
    name = type("_Name", (str,), methods)(NL)
    fixed = {name: 5, LR: 0.1}  # built before arming: building hashes the key
    assert _verdict(_row(system_attrs={FP: fixed})) == _outside([FP])


@pytest.mark.parametrize(
    ("name", "value"),
    [
        (NL, _hostile_scalar(int)(5)),
        (LR, _hostile_scalar(float)(0.1)),
        (LR, _hostile_scalar(int)(0)),
        (BOOSTING, _hostile_scalar(str)("gbdt")),
        (BOOSTING, _OddValue()),
        (NL, _OddValue()),
    ],
    ids=[
        "int_on_int",
        "float_on_float",
        "int_on_float",
        "str_on_cat",
        "odd_cat",
        "odd_int",
    ],
)
def test_a_fixed_value_of_a_subclass_is_outside_unrun(name: str, value: Any) -> None:
    """Table rows 8-9: a fixed value is judged by ``type()`` identity before
    any comparison, so a subclass of ``int`` / ``float`` / ``str`` (or a
    class whose metaclass has its own ``__eq__``) is outside its dimension
    and none of its methods runs; the comparisons that do run are between
    exact builtins (the dimension's bounds and choices are LizyML's own)."""
    fixed = {**GOOD, name: value}
    assert _verdict(_row(system_attrs={FP: fixed})) == _outside([name])


@pytest.mark.parametrize(
    ("name", "value"),
    [(NL, 5), (LR, 0.1), (LR, 0), (BOOSTING, "dart")],
    ids=["int_on_int", "float_on_float", "int_on_float", "str_on_cat"],
)
def test_a_fixed_value_of_the_exact_type_is_admitted(name: str, value: Any) -> None:
    """Control for rows 8-9: the same values of the exact types fit
    (``0`` on the log-scaled ``learning_rate`` aside, which is below it)."""
    fixed = {**GOOD, name: value}
    expected = _outside([LR]) if (name, value) == (LR, 0) else None
    assert _verdict(_row(system_attrs={FP: fixed})) == expected


@pytest.mark.parametrize("index", [0, 1, 2], ids=["inmemory", "sqlite", "journal"])
@pytest.mark.parametrize("enqueue", [True, False], ids=["enqueue", "add_trial"])
def test_real_storages_build_the_trial_its_number_and_state(
    tmp_path: Path, index: int, enqueue: bool
) -> None:
    """Table rows 10-12, form (b): for a row made by ``enqueue_trial`` or by
    ``add_trial(create_trial(...))``, ``study.trials`` gives exactly a
    ``FrozenTrial`` whose ``number`` is exactly an ``int`` Optuna assigned
    and whose ``state`` is the ``TrialState.WAITING`` member, and exact
    ``dict`` mappings."""
    storage = _real_storages(tmp_path)[index]
    study = optuna.create_study(study_name="s", storage=storage)
    study.enqueue_trial(dict(GOOD))
    if enqueue:
        study.enqueue_trial(dict(GOOD), skip_if_exists=False)
    else:
        add_waiting(storage, system_attrs={FP: dict(GOOD)})
    row = optuna.load_study(study_name="s", storage=storage).trials[1]
    assert type(row) is FrozenTrial
    assert type(row.number) is int and row.number == 1
    assert row.state is TrialState.WAITING and type(row.state.name) is str
    assert type(row.params) is dict and type(row.distributions) is dict
