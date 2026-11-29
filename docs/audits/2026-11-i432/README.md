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

v1 above measured planner calls (`_plan_after_closed`), a population that includes `estimate_tune_memory`. v2 measures the population the revised predicate applies to. The plugin wraps `ModelTuningMixin.tune` to set a flag, and `TunePlanningMixin._plan_tune` to read `ctx`, so it records every entry into `_plan_tune` from inside `Model.tune` and excludes estimate calls. `Model.tune` calls refused before planning (for example by the memory-budget validation, which `tests/test_core/test_h0150_tune_budget.py` asserts never reaches planning) are not recorded. A planning exception is counted as "planning raised". `predicate.py` holds the predicate as a pure function: kind (open, new; `first` is a plan with no earlier round, evaluated as new with L=0), L, S, claimed rows (only when the plan runs trials), refusal (b before a).

The numbers below are from the rerun after review round 2 (label `i432-firing3`), with the round-2 predicate: a round that runs no trial claims no row, an explicit `fixed_params: None` is malformed, a plain int on a float dimension is compared without conversion, and a categorical NaN matches a NaN choice of the same type.

    bash docs/audits/2026-09-defect-discovery/instruments/heavy.sh i432-firing3 3600 env PYTHONPATH=docs/audits/2026-11-i432 .venv/bin/python -m pytest -q -m "" -p firing_plugin -p no:cacheprovider --maxfail=100000 tests/test_tuning tests/test_core tests/test_e2e tests/test_calibration tests/test_codegen tests/test_config tests/test_docs tests/test_estimators tests/test_features tests/test_notebooks tests/test_persistence tests/test_plots tests/test_splitters

After review round 3 the predicate's diagnostic names the offending parameter and its type instead of rendering the value, so an int above Python's digit limit cannot raise. That change touches only the diagnostic text, and no replayed plan had a WAITING row, so the replay was not rerun and its numbers stand.

**Run summary.** 6 failed, 23455 passed, 264 skipped. Five failures are caused by the plugin wrapping `tune` (a changed warning stacklevel in two `test_h0150_tune_memory_resume.py` tests, and signature/docstring checks in `test_resume_docs.py` x2 and `test_index_recording.py`); the sixth is the environmental `test_version.py`. v1 had only the environmental failure.

**Results.**
- `_plan_tune` entries inside `Model.tune`: 1496. Planning raised: 632 (refusal tests). Plans returned: 864.
- By kind: first 653, new 168, open 43. `runs_optimize` false: 15 open, 1 first. So 848 returned plans run trials, 168 of them new rounds.
- Plans with any WAITING row: 0. Start moved (a new round claimed a row): 0 of 168. Refusals (a) or (b): 0 of 848. No measurement errors.

So in the test suite neither the start change nor the refusal has a WAITING row to act on along the `Model.tune` path (v1's 2 WAITING planner calls came from `estimate_tune_memory` tests).

## Positive controls (`positive_controls.py`, `positive_controls.out`)

Each case builds a fresh SQLite study (the `.db` files stay in the scratchpad, not committed), runs `Model._plan_tune` (no writes) and the predicate. All 25 cases match their expectation. The controls stop at planning and predicate evaluation: they show what the proposed rule decides, not what today's `Model.tune` objective does with the row.

| Case | Verdict |
|---|---|
| q1a, one trailing WAITING | claimed, S=2 (today's start 3), no refusal |
| q4 initial, #2 to #4 | S=2 (today 5), no refusal |
| q4 final damaged, starts [0,5,5], #4 WAITING | (b) |
| interrupted O, round 2 start 3, #2 WAITING (`_run_tune_round` patched to raise) | open, (b) on resume |
| WAITING then COMPLETE via `add_trial` | (b) |
| WAITING template with params and distributions | (a) |
| fixed num_leaves=50, learning_rate=0.9, unknown name | (a) each |
| fixed learning_rate=`10**400` | (a), no exception |
| fixed learning_rate=`10**5000`, above the digit limit (in memory: SQLite's `json.dumps` refuses it) | (a), no exception |
| fixed num_leaves=5.0 (float on an int dimension), learning_rate=True (bool), learning_rate=0 (zero on the log dimension) | (a) each |
| `fixed_params` with a non-str key (in memory: SQLite would turn the key into a str) | (a) |
| categorical `True` vs `[3]`, `True` vs `[1]`, `3.0` vs `[3]` (via `space=` max_depth) | (a) each |
| categorical `3` vs `[3]`, NaN vs `[NaN]` (negative controls) | no refusal |
| `fixed_params` a list, and an explicit `None` (set through the storage's system-attr setter) | (a) each |
| zero-budget new round, trailing WAITING | no claim, S=3 (= today), no refusal |
| optimizing resume after that zero-budget round | (b): L=3, #2 below S |
| precedence: #2 WAITING below S, #3 COMPLETE, #4 WAITING with num_leaves=50 | (b), not (a) |

Notes: in the q4-final case the two earlier resumes raised `LizyMLError` (as in `q4.out`).
