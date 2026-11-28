# #432 probe: WAITING trials after a closed round (measured on develop 9b638fd)

These measurements were taken with Optuna 5.0.0 and LightGBM 4.7.0. Every case uses a SQLite storage written next to the script. The `.db` files are not committed.

## The cases (`probe.py`)

Rerun each case from the repository root, one at a time, through heavy.sh:

    bash docs/audits/2026-09-defect-discovery/instruments/heavy.sh i432-<case> 900 env PYTHONPATH=$PWD .venv/bin/python docs/audits/2026-11-i432/probe.py <case>

The output of each case is `<case>.out`. In every case, round 1 runs `n_trials=2`, and each resume reattaches with a new Model.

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

## Firing rate (`firing_plugin.py`, `firing_rate.json`)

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
