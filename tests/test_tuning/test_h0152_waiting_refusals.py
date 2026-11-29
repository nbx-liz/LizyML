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
from optuna.trial import TrialState

from lizyml import Model
from lizyml.core import _tune_waiting
from lizyml.core.exceptions import ErrorCode, LizyMLError
from lizyml.core.types.search_dim import FloatDim, IntDim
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
    lineage, _ = lineage_of(storage)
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
