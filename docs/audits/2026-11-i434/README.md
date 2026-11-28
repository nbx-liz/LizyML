# #434 probe: training-dimension values at tune (measured on develop 9b638fd)

Rerun, from the repo root, one env at a time through heavy.sh:

    bash docs/audits/2026-09-defect-discovery/instruments/heavy.sh i434 1500 env PYTHONPATH=$PWD <python> docs/audits/2026-11-i434/probe_training_dims.py docs/audits/2026-11-i434/probe_training_dims.<env>.json

`summarize.py <json>` prints a compact table. Envs: `locked` (LightGBM 4.7.0, Optuna 5.0.0) and `lgbm44` (LightGBM 4.4.0, Optuna 5.1.0; fresh uv venv, python 3.12.3). All 61 cells classify identically in both envs.

Summary (n_trials=4, 2 folds, regression, 80 rows; each single-choice cell draws only that value):

- early_stopping_rounds: None -> aborts (TypeError); inf -> aborts (OverflowError); nan -> round_failed (ValueError, all FAIL). Everything else trains: True, False, 0, -1, 1, 5, 5.0, 5.5, 0.5, "5" (no refusal for negatives, bools, strings). All six ranges train.
- validation_ratio: None -> aborts (TypeError); 0, 0.0, 1, 1.0, True, -0.1, nan, inf, 0.99 (kfold/time) -> round_failed; 1e-9, 0.05, 0.5, 0.6, "0.2" train. Range 0.1..1.0 -> trial_fail (3 COMPLETE, 1 FAIL, LightGBMError num_data>0 on 0.967). Other ranges train.
- Inner-valid class: 0.0/1.0 refused by every class (round_failed). 0.99: kfold HoldoutInnerValid and TimeHoldoutInnerValid fail, GroupHoldoutInnerValid trains. 0.6 and 0.05 train under all three.

## Firing rate (H-0151 predicate replay)

Predicate: refuse a `training` dim when `early_stopping_rounds` is categorical and `int(v)` raises for some choice, or `validation_ratio` is categorical with a choice where `float(v)` raises or is outside the open interval (0, 1), or numeric with `not (0 < low and high < 1)`. Verdicts are recorded only; the real `check_round_space` is called through unchanged.

Commands (from the repo root):

    bash docs/audits/2026-09-defect-discovery/instruments/heavy.sh i434-firing 3600 env PYTHONPATH=docs/audits/2026-11-i434 .venv/bin/python -m pytest -q -m "" -p firing_rate_plugin -p no:cacheprovider --maxfail=100000 tests/test_tuning tests/test_core tests/test_e2e tests/test_calibration tests/test_codegen tests/test_config tests/test_docs tests/test_estimators tests/test_features tests/test_notebooks tests/test_persistence tests/test_plots tests/test_splitters
    .venv/bin/python docs/audits/2026-11-i434/static_spaces.py

Dynamic replay (`firing_rate.json`): 1 failed, 23458 passed, 264 skipped in 1466s. The one failure is `tests/test_e2e/test_version.py::TestVersion::test_version_matches_package_metadata` (stale editable-install metadata, environmental). 1034 `check_round_space` calls; 650 training dims seen (525 distinct by test id and dim); 5 refused (5 distinct). Refused rate: 5/650 raw, 5/525 distinct.

All 5 refused records are intentional bad-value fixtures from H-0150 tests; none is a real declared space:

- `tests/test_core/test_h0150_estimate_tune_memory.py::test_an_unevaluable_choice_is_recorded_and_the_rest_evaluated`: `early_stopping_rounds` choices `[None, 40]`.
- `tests/test_core/test_h0150_estimate_tune_memory.py::test_the_device_is_decided_before_candidates_are_assembled`: `validation_ratio` range 0.0..0.3.
- `tests/test_core/test_h0150_tune_budget_admission.py::test_a_fixed_gpu_is_refused_even_when_a_candidate_cannot_be_assembled`: `validation_ratio` range 0.0..0.3.
- `tests/test_core/test_h0150_tune_memory_candidates.py::test_each_failed_point_is_its_own_failure`: `early_stopping_rounds` choices `[None]`.
- `tests/test_core/test_h0150_tune_memory_candidates.py::test_a_failing_single_choice_is_unresolved`: `early_stopping_rounds` choices `[None]`.

The 645 other training dims (all test files) pass the predicate.

Static replay (`static_spaces.json`): no refusal anywhere.

- LightGBM provider defaults (regression, binary, multiclass): early_stopping_rounds 40..240, validation_ratio 0.1..0.3; not refused.
- Notebooks: only `tutorial_regression_tuning_lgbm.ipynb` declares training dims (same 40..240 and 0.1..0.3); not refused.
- docs/*.md python blocks: no training dim declaration found. Many blocks are not valid Python (listed under `skipped` in the JSON), so this is a lower bound.
- LizyStudio catalog defaults (50..200, 0.1..0.3): not refused. Bound extremes from `parameter_bounds` (early_stopping_rounds 1..5000, validation_ratio 0.05..0.5, all three tasks): not refused.
