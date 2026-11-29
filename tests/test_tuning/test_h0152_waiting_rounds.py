"""H-0152 (#432): a WAITING row left after a closed round belongs to the round
that runs it.

Acceptance 1 to 6 and 8 of H-0152. A new round that runs trials starts at the
smallest trailing WAITING row numbered at or above the last recorded round's
start (``L``), so every reader that counts from ``start_trial`` (``round_of``,
``close_round``, ``round_trial_states``, ``Tuner.run``'s progress) attributes
the row to the round that ran it. A round that runs no trial claims no row.

Invariants pinned here (round membership):

* INV-W1: every trial a round runs belongs to that round (``round_of``); no
  number is in two rounds' ranges or in none.
* INV-W2: recorded starts never decrease and a new start is at least ``L``.
* INV-W3: a finished (non-WAITING) trial never changes round when a later
  round is recorded; a closed round's finished count only changes as the
  H-0152 compatibility section declares (its range loses the WAITING rows a
  trial-running round claims).
* INV-W4: a round that runs no trial claims no row (``start_trial`` is
  ``len(trials)``).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from optuna.trial import TrialState

from lizyml import Model
from lizyml.core.exceptions import ErrorCode, LizyMLError
from lizyml.tuning.lineage import trials_of_round
from tests.test_tuning._resume_helpers import (
    ProcessDeath,
    die_in_objective,
    fast_config,
    frame,
    round_record,
    space_of,
    url,
)
from tests.test_tuning._waiting_helpers import (
    DISTRIBUTIONS,
    GOOD,
    add_waiting,
    clock_runs_out,
    finished_in,
    lineage_of,
    owner,
    resume,
    round_1,
    starts,
    steer_scores,
    study_of,
)

#: Round 1: a log grid of step 0.2 (raw 0.70 reads 0.80).
LR_LOG_02 = {"type": "float", "low": 0.2, "high": 1.0, "log": True, "step": 0.2}
#: Round 2: the same dimension with step 0.25 (raw 0.70 reads 0.75).
LR_LOG_025 = {"type": "float", "low": 0.25, "high": 1.0, "log": True, "step": 0.25}
LEAVES = {"type": "int", "low": 4, "high": 8}


def _states(trials: list[Any]) -> list[str]:
    return [t.state.name for t in trials]


# ---------------------------------------------------------------------------
# Acceptance 1: measured case (a)
# ---------------------------------------------------------------------------


def test_a_trailing_waiting_row_belongs_to_the_round_that_runs_it(
    tmp_path: Path,
) -> None:
    storage, cfg = round_1(tmp_path)
    study_of(storage).enqueue_trial(dict(GOOD))
    before, trials_before = lineage_of(storage)
    assert len(trials_of_round(before, 1, trials_before)) == 3  # #2 in range
    progress: list[Any] = []
    result = resume(storage, cfg, n_trials=1, progress_callback=progress.append)
    # The previous round's range loses the claimed row (compatibility).
    assert [(s.round, s.n_trials) for s in result.rounds] == [(1, 2), (2, 1)]
    lineage, trials = lineage_of(storage)
    assert lineage.state == "completed"
    assert round_record(storage, 2).start_trial == 2
    assert _states(trials) == ["COMPLETE", "COMPLETE", "COMPLETE"]
    assert owner(lineage, 2) == 2
    assert finished_in(lineage, trials, 2) == 1
    assert [t.round for t in result.trials] == [1, 1, 2]
    assert [info.current_trial for info in progress] == [1]
    assert [info.round for info in progress] == [2]


def test_the_next_plan_reads_the_claimed_best_with_its_own_rounds_grid(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Raw 0.70 is 0.80 on round 1's grid and 0.75 on round 2's."""
    cfg = fast_config(n_trials=2)
    cfg["tuning"]["optuna"]["space"] = {
        "num_leaves": dict(LEAVES),
        "learning_rate": dict(LR_LOG_02),
    }
    steer_scores(monkeypatch, lambda params: params.get("learning_rate") == 0.70)
    storage, _ = round_1(tmp_path, cfg=cfg)
    study_of(storage).enqueue_trial({"num_leaves": 5, "learning_rate": 0.70})
    space = {"num_leaves": dict(LEAVES), "learning_rate": dict(LR_LOG_025)}
    try:
        resume(storage, cfg, n_trials=1, space=space, expand_boundary=False)
    except LizyMLError as exc:
        # The code before H-0152 stores #2 and then fails round 2; the
        # criterion reads the next plan either way.
        assert exc.code is ErrorCode.TUNING_FAILED
    study = study_of(storage)
    assert study.best_trial.number == 2
    assert study.best_trial.params["learning_rate"] == 0.70  # the raw value
    ctx = Model(cfg, data=frame())._plan_tune(
        None,
        resume=True,
        n_trials=1,
        expand_boundary=True,
        boundary_threshold=0.05,
        storage=storage,
        study_name="s",
        space=None,
    )
    report = ctx.plan.boundary_report
    assert report is not None
    best_values = {status.name: status.best_value for status in report.dims}
    assert best_values["learning_rate"] == 0.75


# ---------------------------------------------------------------------------
# Acceptance 2: measured case (b)
# ---------------------------------------------------------------------------


def test_a_claimed_row_samples_a_dimension_the_new_round_adds(tmp_path: Path) -> None:
    storage, cfg = round_1(tmp_path)
    study_of(storage).enqueue_trial(dict(GOOD))
    space = space_of(cfg)
    space["max_depth"] = {"type": "int", "low": 3, "high": 5}
    resume(storage, cfg, n_trials=1, space=space)
    lineage, trials = lineage_of(storage)
    assert lineage.state == "completed", lineage.reason
    assert owner(lineage, 2) == 2
    assert "max_depth" in trials[2].params
    assert trials[2].params["num_leaves"] == GOOD["num_leaves"]


# ---------------------------------------------------------------------------
# Acceptance 3: measured case (c)
# ---------------------------------------------------------------------------


def test_three_waiting_rows_are_claimed_round_by_round(tmp_path: Path) -> None:
    storage, cfg = round_1(tmp_path)
    for lr in (0.07, 0.08, 0.09):
        study_of(storage).enqueue_trial({"num_leaves": 5, "learning_rate": lr})
    resume(storage, cfg, n_trials=1)
    lineage, trials = lineage_of(storage)
    assert starts(lineage) == [0, 2]
    assert owner(lineage, 2) == 2
    assert _states(trials)[2:] == ["COMPLETE", "WAITING", "WAITING"]
    assert trials[2].params["learning_rate"] == 0.07

    resume(storage, cfg, n_trials=1)
    lineage, trials = lineage_of(storage)
    assert lineage.state == "completed", lineage.reason
    assert starts(lineage) == [0, 2, 3]
    assert owner(lineage, 3) == 3
    assert trials[3].params["learning_rate"] == 0.08
    assert _states(trials)[4] == "WAITING"  # still in round 3's range
    assert finished_in(lineage, trials, 1) == 2  # round 1 keeps its budget
    assert finished_in(lineage, trials, 2) == 1
    assert finished_in(lineage, trials, 3) == 1


# ---------------------------------------------------------------------------
# Acceptance 4: measured case (d)
# ---------------------------------------------------------------------------


def test_a_row_enqueued_inside_round_1_belongs_to_round_2(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    real_build = Model._build_tune_objective

    def build(self: Model, **kwargs: Any) -> Any:
        objective = real_build(self, **kwargs)

        def enqueuing(trial: Any) -> float:
            if trial.number == 0:
                trial.study.enqueue_trial(dict(GOOD))
            return objective(trial)

        return enqueuing

    with monkeypatch.context() as m:
        m.setattr(Model, "_build_tune_objective", build)
        storage, cfg = round_1(tmp_path, n_trials=1)
    _, trials = lineage_of(storage)
    assert _states(trials) == ["COMPLETE", "WAITING"]
    resume(storage, cfg, n_trials=2)
    lineage, trials = lineage_of(storage)
    assert lineage.state == "completed"
    assert round_record(storage, 2).start_trial == 1
    assert owner(lineage, 1) == 2
    assert finished_in(lineage, trials, 1) == 1  # the budget of 1
    assert finished_in(lineage, trials, 2) == 2  # both of the budget of 2


# ---------------------------------------------------------------------------
# Acceptance 5: a WAITING row with no fixed values
# ---------------------------------------------------------------------------


def test_a_waiting_row_without_fixed_values_is_sampled_in_the_next_round(
    tmp_path: Path,
) -> None:
    storage, cfg = round_1(tmp_path)
    add_waiting(storage)
    assert "fixed_params" not in study_of(storage).trials[2].system_attrs
    resume(storage, cfg, n_trials=1)
    lineage, trials = lineage_of(storage)
    assert lineage.state == "completed"
    assert owner(lineage, 2) == 2
    assert trials[2].state is TrialState.COMPLETE
    assert set(trials[2].params) == {"num_leaves", "learning_rate"}


# ---------------------------------------------------------------------------
# Acceptance 6: the H-0128 replacement, and a round in which no trial starts
# ---------------------------------------------------------------------------


def _open_round_2_with_a_running_row(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> tuple[str, dict[str, Any]]:
    """Round 1 closed; round 2 open with #2 left RUNNING and no COMPLETE."""
    storage = url(tmp_path)
    cfg = fast_config(n_trials=2)
    model = Model(cfg, data=frame())
    model.tune(storage=storage, study_name="s")
    with monkeypatch.context() as m:
        die_in_objective(m, model, at_call=1)
        with pytest.raises(ProcessDeath):
            model.tune(resume=True, n_trials=1)
    _, trials = lineage_of(storage)
    assert _states(trials) == ["COMPLETE", "COMPLETE", "RUNNING"]
    return storage, cfg


def test_a_replacement_starts_at_the_trailing_waiting_row(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    storage, cfg = _open_round_2_with_a_running_row(tmp_path, monkeypatch)
    study_of(storage).enqueue_trial(dict(GOOD))  # #3, behind the RUNNING #2
    space = space_of(cfg)
    space["max_depth"] = {"type": "int", "low": 3, "high": 5}
    with pytest.warns(UserWarning, match="closed failed"):
        resume(storage, cfg, n_trials=1, space=space)
    lineage, trials = lineage_of(storage)
    assert lineage.state == "completed", lineage.reason
    assert starts(lineage) == [0, 2, 3]
    assert trials[2].state is TrialState.FAIL and owner(lineage, 2) == 2
    assert lineage.ends[1] is not None and lineage.ends[1].status == "failed"
    assert trials[3].state is TrialState.COMPLETE and owner(lineage, 3) == 3
    assert len(trials) == 4


def test_a_replacement_samples_every_dimension_of_a_row_without_fixed_values(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Acceptance 7's no-fixed-values control on the replacement path (and
    acceptance 5 there): the claimed row has no ``fixed_params``, completes
    in the new round, and every dimension of its space is sampled."""
    storage, cfg = _open_round_2_with_a_running_row(tmp_path, monkeypatch)
    add_waiting(storage)  # #3, behind the RUNNING #2
    assert "fixed_params" not in study_of(storage).trials[3].system_attrs
    space = space_of(cfg)
    space["max_depth"] = {"type": "int", "low": 3, "high": 5}
    with pytest.warns(UserWarning, match="closed failed"):
        resume(storage, cfg, n_trials=1, space=space)
    lineage, trials = lineage_of(storage)
    assert lineage.state == "completed", lineage.reason
    assert starts(lineage) == [0, 2, 3]
    assert trials[3].state is TrialState.COMPLETE and owner(lineage, 3) == 3
    assert set(trials[3].params) == {"num_leaves", "learning_rate", "max_depth"}
    assert len(trials) == 4


def _timed(cfg: dict[str, Any]) -> dict[str, Any]:
    timed = {**cfg, "tuning": {**cfg["tuning"]}}
    timed["tuning"]["optuna"] = {**cfg["tuning"]["optuna"]}
    timed["tuning"]["optuna"]["params"] = {
        **cfg["tuning"]["optuna"]["params"],
        "timeout": 30.0,
    }
    return timed


def _no_trial_starts(
    storage: str, cfg: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> LizyMLError:
    """Resume with a positive budget whose time limit expires before trial 1."""
    with monkeypatch.context() as m:
        clock = clock_runs_out(m)
        with pytest.raises(LizyMLError) as info:
            resume(storage, _timed(cfg), n_trials=1)
    assert clock["n"] > 0  # Optuna's loop read the clock and stopped
    return info.value


def test_a_round_in_which_no_trial_starts_keeps_its_claimed_row(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    storage, cfg = round_1(tmp_path)
    study_of(storage).enqueue_trial(dict(GOOD))
    exc = _no_trial_starts(storage, cfg, monkeypatch)
    assert exc.code is ErrorCode.TUNING_FAILED
    assert exc.context["trial_states"] == {
        "trials": 1,
        "FAIL": 0,
        "PRUNED": 0,
        "interrupted": 0,
    }
    assert "1 trial(s): 0 FAIL, 0 PRUNED" in exc.user_message
    lineage, trials = lineage_of(storage)
    assert lineage.state == "failed"
    assert starts(lineage) == [0, 2]
    assert trials[2].state is TrialState.WAITING
    assert [t.number for t in trials_of_round(lineage, 2, trials)] == [2]

    # The next round that runs trials claims the same row at the same start.
    resume(storage, cfg, n_trials=1)
    lineage, trials = lineage_of(storage)
    assert lineage.state == "completed", lineage.reason
    assert starts(lineage) == [0, 2, 2]
    assert trials[2].state is TrialState.COMPLETE and owner(lineage, 2) == 3
    assert trials_of_round(lineage, 2, trials) == []


def test_a_replacement_in_which_no_trial_starts_keeps_its_claimed_row(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    storage, cfg = _open_round_2_with_a_running_row(tmp_path, monkeypatch)
    study_of(storage).enqueue_trial(dict(GOOD))  # #3, behind the RUNNING #2
    space = space_of(cfg)
    space["max_depth"] = {"type": "int", "low": 3, "high": 5}
    with monkeypatch.context() as m:
        clock = clock_runs_out(m)
        with (
            pytest.warns(UserWarning, match="closed failed"),
            pytest.raises(LizyMLError) as info,
        ):
            resume(storage, _timed(cfg), n_trials=1, space=space)
    assert clock["n"] > 0
    assert info.value.code is ErrorCode.TUNING_FAILED
    assert "1 trial(s): 0 FAIL, 0 PRUNED" in info.value.user_message
    lineage, trials = lineage_of(storage)
    assert lineage.state == "failed", lineage.reason
    assert starts(lineage) == [0, 2, 3]
    assert trials[2].state is TrialState.FAIL and owner(lineage, 2) == 2
    assert trials[3].state is TrialState.WAITING
    assert [t.number for t in trials_of_round(lineage, 3, trials)] == [3]

    # The next round that runs trials takes the same row at the same start.
    resume(storage, cfg, n_trials=1)
    lineage, trials = lineage_of(storage)
    assert lineage.state == "completed", lineage.reason
    assert starts(lineage) == [0, 2, 3, 3]
    assert trials[3].state is TrialState.COMPLETE and owner(lineage, 3) == 4


def test_a_round_that_runs_no_trial_in_between_makes_the_row_unattributable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    storage, cfg = round_1(tmp_path)
    study_of(storage).enqueue_trial(dict(GOOD))
    _no_trial_starts(storage, cfg, monkeypatch)  # round 2 claims #2, runs none
    with pytest.raises(LizyMLError) as zero:
        resume(storage, cfg, n_trials=0)  # round 3 runs no trial: no claim
    assert zero.value.code is ErrorCode.TUNING_FAILED
    lineage, _ = lineage_of(storage)
    assert starts(lineage) == [0, 2, 3]
    with pytest.raises(LizyMLError) as info:
        resume(storage, cfg, n_trials=1)
    assert info.value.code is ErrorCode.CONFIG_INVALID
    assert info.value.context["reason"] == "waiting_trial_unattributable"
    assert info.value.context["trial"] == 2


# ---------------------------------------------------------------------------
# Acceptance 8: what does not change
# ---------------------------------------------------------------------------


def test_a_study_without_waiting_rows_starts_at_its_size(tmp_path: Path) -> None:
    storage, cfg = round_1(tmp_path)
    resume(storage, cfg, n_trials=1)
    lineage, trials = lineage_of(storage)
    assert lineage.state == "completed"
    assert starts(lineage) == [0, 2]
    assert len(trials) == 3 and owner(lineage, 2) == 2


def test_an_open_rounds_waiting_row_at_its_start_runs_in_that_round(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    storage = url(tmp_path)
    cfg = fast_config(n_trials=2)
    model = Model(cfg, data=frame())
    model.tune(storage=storage, study_name="s")
    with monkeypatch.context() as m:
        die_in_objective(m, model, at_call=1)
        with pytest.raises(ProcessDeath):
            model.tune(resume=True, n_trials=2)
    study_of(storage).enqueue_trial(dict(GOOD))  # #3, above round 2's start
    resume(storage, cfg, n_trials=None)
    lineage, trials = lineage_of(storage)
    assert lineage.state == "completed"
    assert starts(lineage) == [0, 2]
    assert trials[2].state is TrialState.FAIL
    assert trials[3].state is TrialState.COMPLETE and owner(lineage, 3) == 2
    assert len(trials) == 4  # the remaining budget of 1 ran the WAITING row


def test_a_round_that_runs_no_trial_claims_no_row(tmp_path: Path) -> None:
    storage, cfg = round_1(tmp_path)
    study_of(storage).enqueue_trial(dict(GOOD))
    with pytest.raises(LizyMLError) as info:
        resume(storage, cfg, n_trials=0)
    assert info.value.code is ErrorCode.TUNING_FAILED
    assert info.value.context["trial_states"]["trials"] == 0
    assert "no trial ran (n_trials=0" in info.value.user_message
    lineage, trials = lineage_of(storage)
    assert lineage.state == "failed"
    assert starts(lineage) == [0, 3]
    assert trials[2].state is TrialState.WAITING and owner(lineage, 2) == 1


def test_a_template_row_behind_a_no_trial_round_keeps_the_lineage_consistent(
    tmp_path: Path,
) -> None:
    storage, cfg = round_1(tmp_path)
    add_waiting(
        storage,
        params={"num_leaves": 5},
        distributions={"num_leaves": DISTRIBUTIONS["num_leaves"]},
    )
    space = {"learning_rate": space_of(cfg)["learning_rate"]}  # drops num_leaves
    with pytest.raises(LizyMLError) as info:
        resume(storage, cfg, n_trials=0, space=space)
    assert info.value.code is ErrorCode.TUNING_FAILED
    lineage, trials = lineage_of(storage)
    assert lineage.state == "failed", lineage.reason
    assert starts(lineage) == [0, 3]
    assert trials[2].state is TrialState.WAITING and owner(lineage, 2) == 1
