# #432 probe: WAITING trials after a closed round (measured on develop 9b638fd)

These measurements were taken with Optuna 5.0.0 and LightGBM 4.7.0. Every case uses a SQLite storage written next to the script. The `.db` files are not committed.

## The cases (`probe.py`)

Rerun each case from the repository root, one at a time, through heavy.sh:

    bash docs/audits/2026-09-defect-discovery/instruments/heavy.sh i432-<case> 900 env PYTHONPATH=$PWD .venv/bin/python docs/audits/2026-11-i432/probe.py <case>

The output of each case is `<case>.out`. Round 1 runs `n_trials=2` in every case except `q5a`, which runs `n_trials=1`. Each resume reattaches with a new Model.

- **`q1a`**: one WAITING row (#2) is left after round 1, then a resume runs `n_trials=1`.
  - Round 2 is recorded with `start_trial=3`.
  - #2 runs and ends COMPLETE but is attributed to round 1.
  - Round 2 is `failed`, and the call raises `TUNING_FAILED`.
- **`q1b`**: the same, with `space=` adding `max_depth` 3..5. Lineage becomes `inconsistent`.
- **`q2m_*`**: the same, but with fixed values outside the space.
  - `outside` and `lroutside`: a numeric value out of range runs with Optuna's "out of range" warning.
  - `unknown`: an unknown name is dropped.
  - `missing`: a name absent from the fixed values is sampled.
- **`q4`**: three WAITING rows (#2 to #4).
  - Each resume runs one of them.
  - Round 1's finished trials grow past its budget.
  - Rounds 2 and 3 are `failed`.
- **`q5a`**: a row enqueued inside round 1's objective survives the round. The next resume runs it.
  - Round 1 shows 2 finished trials against its budget of 1.
  - Round 2 counts 1 of 2.
  - The call succeeds.
- **`q5b`, `q5c`**: they try to create a WAITING row numbered below a finished trial of the same round through public APIs.
  - `Tuner.tune(n_trials=0, enqueue_params=...)` leaves a WAITING row numbered last.
  - `add_trial(create_trial(state=WAITING))` also leaves a row numbered last, with no fixed values.

## Pure Optuna (`q2_optuna.py`, `q2_optuna.out`)

`optimize` takes WAITING rows first. A row's fixed values are stored in `trial.system_attrs["fixed_params"]`, and `trial.params` and `trial.distributions` stay empty until the row runs.

| Fixed value | Result |
|---|---|
| Numeric value out of range | Kept, with a warning; the trial ends COMPLETE |
| Unknown name | Ignored silently |
| Categorical value not in the choices | `ValueError` from `suggest_categorical`, which propagates out of `optimize` |
| Missing name | Sampled |

## Firing rate v1 (`firing_plugin` as of v1, `firing_rate.v1.json`) -- planner calls

The plugin wraps `lizyml.core._tuning_plan._plan_after_closed` and calls it through unchanged. For each call it records:

- the WAITING rows in the study;
- the planned `start_trial`;
- whether the proposed pre-write refusal would fire.

The refusal fires when a WAITING row's fixed value has a name outside the round's effective space, or a value outside that dimension.

    bash docs/audits/2026-09-defect-discovery/instruments/heavy.sh i432-firing 3600 env PYTHONPATH=docs/audits/2026-11-i432 .venv/bin/python -m pytest -q -m "" -p firing_plugin -p no:cacheprovider --maxfail=100000 tests/test_tuning tests/test_core tests/test_e2e tests/test_calibration tests/test_codegen tests/test_config tests/test_docs tests/test_estimators tests/test_features tests/test_notebooks tests/test_persistence tests/test_plots tests/test_splitters

**Run summary.** 1 failed, 23459 passed, 264 skipped. The failure is `tests/test_e2e/test_version.py`, from stale editable-install metadata, so it is environmental.

**Results.**
- `_plan_after_closed` ran 193 times.
- 2 of those calls had a WAITING row: `test_a_waiting_trial_makes_a_running_round_incomplete` and `test_the_study_is_not_written`, both in `tests/test_core/test_h0150_estimate_tune_memory.py`. Each had one row, #2, in a 3-row study.
- The refusal would fire 0 times.

**Production.** `Model.tune` never enqueues. The only producer of WAITING rows in `lizyml/` is `Tuner.tune(enqueue_params=...)` at `lizyml/tuning/tuner.py:388`. LizyStudio uses neither.

## Firing rate v2 (`firing_plugin.py`, `predicate.py`, `firing_rate.json`) -- the admission population

v1 above measured planner calls (`_plan_after_closed`), a population that includes `estimate_tune_memory`. v2 measures the population the revised predicate applies to: calls of `Model.tune` (the plugin wraps `ModelTuningMixin.tune` to set a flag, and `TunePlanningMixin._plan_tune` to read `ctx`; estimate calls are excluded). A planning exception is counted as "planning raised". `predicate.py` holds the predicate as a pure function: kind (open, new; `first` is a plan with no earlier round, evaluated as new with L=0), L, S, claimed rows, refusal (b before a).

    bash docs/audits/2026-09-defect-discovery/instruments/heavy.sh i432-firing2 3600 env PYTHONPATH=docs/audits/2026-11-i432 .venv/bin/python -m pytest -q -m "" -p firing_plugin -p no:cacheprovider --maxfail=100000 tests/test_tuning tests/test_core tests/test_e2e tests/test_calibration tests/test_codegen tests/test_config tests/test_docs tests/test_estimators tests/test_features tests/test_notebooks tests/test_persistence tests/test_plots tests/test_splitters

**Run summary.** 6 failed, 23455 passed, 264 skipped. Five failures are caused by the plugin wrapping `tune` (a changed warning stacklevel in two `test_h0150_tune_memory_resume.py` tests, and signature/docstring checks in `test_resume_docs.py` x2 and `test_index_recording.py`); the sixth is the environmental `test_version.py`. v1 had only the environmental failure.

**Results.**
- `Model.tune` calls: 1496. Planning raised: 632 (refusal tests). Reached the predicate: 864.
- By kind: first 653, new 168, open 43. `runs_optimize` false: 15 open, 1 first.
- Calls with any WAITING row: 0. Refusals (a) or (b): 0. No measurement errors.

So in the test suite the predicate never has a WAITING row to judge on the `Model.tune` path (v1's 2 WAITING planner calls came from `estimate_tune_memory` tests).

## Positive controls (`positive_controls.py`, `positive_controls.out`)

Each case builds a fresh SQLite study (the `.db` files stay in the scratchpad, not committed), runs `Model._plan_tune` (no writes) and the predicate. All 13 cases match their expectation:

| Case | Verdict |
|---|---|
| q1a, one trailing WAITING | claimed, S=2 (today's start 3), no refusal |
| q4 initial, #2 to #4 | S=2 (today 5), no refusal |
| q4 final damaged, starts [0,5,5], #4 WAITING | (b) |
| interrupted O, round 2 start 3, #2 WAITING (`_run_tune_round` patched to raise) | open, (b) on resume |
| WAITING then COMPLETE via `add_trial` | (b) |
| WAITING template with params and distributions | (a) |
| fixed num_leaves=50, learning_rate=0.9, unknown name | (a) each |
| categorical `True` vs choices `[3]` (via `space=` max_depth) | (a); negative control `3` vs `[3]`: no refusal |
| `fixed_params` a list (set through the storage's system-attr setter) | (a) |
| zero-budget new round, trailing WAITING | `runs_optimize` false, no refusal |

Notes: choices `[3]` replace the `[1]` of the brief because `max_depth` is the parameter used. In the q4-final case the two earlier resumes raised `LizyMLError` (as in `q4.out`).
