# #434 probe: training-dimension values at tune (measured on develop 9b638fd)

## Outcome matrix

Rerun from the repo root, one environment at a time, through heavy.sh:

    bash docs/audits/2026-09-defect-discovery/instruments/heavy.sh i434 1500 env PYTHONPATH=$PWD <python> docs/audits/2026-11-i434/probe_training_dims.py docs/audits/2026-11-i434/probe_training_dims.<env>.json

`summarize.py <json>` prints a compact table.

**Environments.**
- `locked`: LightGBM 4.7.0, Optuna 5.0.0, Python 3.12.3.
- `lgbm44`: LightGBM 4.4.0, Optuna 5.1.0, Python 3.12.3, in a fresh uv venv.

**Cells.** Each JSON holds 54 cells: 28 single choices, 11 ranges and 15 inner-valid cases. All 54 classify identically in both environments, and admission refuses none of them.

**Setup.** n_trials=4, 2 folds, regression, 80 rows. Each single-choice cell draws only its value.

### early_stopping_rounds

- `None` aborts with `TypeError`, and `inf` aborts with `OverflowError`.
- `nan` gives round_failed (`ValueError`, every trial FAIL).
- Everything else trains: `True`, `False`, `0`, `-1`, `1`, `5`, `5.0`, `5.5`, `0.5` and `"5"`.
- All six ranges train.

### validation_ratio

- `None` aborts with `TypeError`.
- These give round_failed: `0`, `0.0`, `1`, `1.0`, `True`, `-0.1`, `nan`, `inf`, and `0.99` under kfold or time holdout.
- These train: `1e-9`, `0.05`, `0.5`, `0.6` and `"0.2"`.
- The range 0.1..1.0 gives trial_fail: 3 COMPLETE and 1 FAIL, a `LightGBMError` num_data>0 at a draw of 0.967.
- The other ranges train.

### Inner-valid classes

The matrix drives three classes: the kfold `HoldoutInnerValid`, `GroupHoldoutInnerValid` and `TimeHoldoutInnerValid`.

- `0.0` and `1.0` give round_failed under all three.
- `0.99` fails under the kfold holdout and the time holdout, and trains under the group holdout.
- `0.6` and `0.05` train under all three.

The classes the matrix does not drive, among those that take a ratio, check the same `0.0 < ratio < 1.0` when they are constructed: `BlockedGroupInnerValid` at `lizyml/training/inner_valid.py:301` and `StratifiedTimeHoldoutInnerValid` at `:227`. `NoInnerValid` has no ratio constructor (`lizyml/training/inner_valid.py:47`) and is not among them.

## Fixture replacement (H-0151 acceptance 3)

`fixture_replacement_probe.py` builds candidate replacements for the H-0150 `None`-choice fixtures with the H-0150 test helpers. Its output is in `fixture_replacement_probe.out`.

| Space | status | failures | unresolved | n_candidates | envelope |
|---|---|---|---|---|---|
| `n_estimators` choices `[-1, 40]` | incomplete | 1 | `n_estimators` | 1 | yes |
| `n_estimators` choices `[-1]` | incomplete | 1 | `n_estimators` | 0 | no |
| `[-1]` × `max_bin` `[63, 255]` | incomplete | 2 | `n_estimators`, `max_bin` | 0 | no |

Every failure is the provider's `memory_estimate_unevaluable` `LizyMLError`.

## Firing rate (H-0151 predicate replay)

The predicate is v3, the one H-0151 states after review round 1. `firing_rate_plugin.py`'s docstring defines it and its branches. Verdicts are only recorded; the real `check_round_space` is called through unchanged.

Earlier predicates are kept for reference:
- v1 (choices and ranges, `str` converted): `firing_rate.v1.json`.
- v2 (every `str` refused): `firing_rate.v2.json`.

Commands, from the repo root:

    bash docs/audits/2026-09-defect-discovery/instruments/heavy.sh i434-firing 3600 env PYTHONPATH=docs/audits/2026-11-i434 .venv/bin/python -m pytest -q -m "" -p firing_rate_plugin -p no:cacheprovider --maxfail=100000 tests/test_tuning tests/test_core tests/test_e2e tests/test_calibration tests/test_codegen tests/test_config tests/test_docs tests/test_estimators tests/test_features tests/test_notebooks tests/test_persistence tests/test_plots tests/test_splitters
    .venv/bin/python docs/audits/2026-11-i434/static_spaces.py

### Dynamic replay (v3, `firing_rate.json`)

- The replay made 1034 `check_round_space` calls.
- It saw 636 `early_stopping_rounds` and `validation_ratio` training dims: 511 distinct by test id, name, kind and values, 82 of them categorical.
- Only records from rounds that run trials count as refused.
- `not_running_distinct` is 2: among the distinct records, 2 came from rounds that run no trial.
- The distinct key omits the round state, and each key keeps the state of its last record, so the raw per-state count is not kept.
- The JSON keeps the values of refused records only. A claim that a choice type is absent therefore holds only for dims that would be refused in rounds that run trials.
- 3 dims are refused, 3 distinct, all on the `none` branch. All three are H-0150 fixtures that H-0151 replaces:
  - `tests/test_core/test_h0150_estimate_tune_memory.py::test_an_unevaluable_choice_is_recorded_and_the_rest_evaluated`: `early_stopping_rounds` choices `[None, 40]`.
  - `tests/test_core/test_h0150_tune_memory_candidates.py::test_each_failed_point_is_its_own_failure`: `early_stopping_rounds` choices `[None]`.
  - `tests/test_core/test_h0150_tune_memory_candidates.py::test_a_failing_single_choice_is_unresolved`: `early_stopping_rounds` choices `[None]`.

The `validation_ratio` string choice `"0.45"` in `tests/test_persistence/test_applied_training_params.py` (H-0109) is accepted under v3. v2 refused it.

For comparison, the v1 run's pytest summary was 1 failed, 23458 passed, 264 skipped. The failure was `tests/test_e2e/test_version.py::TestVersion::test_version_matches_package_metadata`, which comes from stale editable-install metadata and is environmental.

### Static replay (`static_spaces.json`)

The static replay saw 16 dimensions and refused 0 of them. All 16 are numeric ranges, so v3 never refuses them.

- **LightGBM provider defaults** (regression, binary and multiclass): early_stopping_rounds 40..240 and validation_ratio 0.1..0.3.
- **Notebooks:** only `tutorial_regression_tuning_lgbm.ipynb` declares training dims, with the same ranges.
- **docs/*.md python blocks:** no training-dim declaration was found. 20 blocks are not valid Python (listed under `skipped`), so this is a lower bound.
- **LizyStudio catalog:** the default ranges are 50..200 and 0.1..0.3. They are written by hand into `static_spaces.py` from LizyStudio `4b171f2` (`src/lizystudio/backends/lizyml_ui_schema.py`).
- **LizyStudio clamp bounds:** Studio clamps ranges to lizyml's `parameter_bounds`, which it reads at runtime. `static_spaces.py` therefore takes the extremes from the audited checkout's lizyml (it prepends the repository root and then the audit directory to `sys.path`, so the audit directory is searched first and the repository root next, ahead of any installed package; the checkout's `lizyml` therefore takes precedence over the installed one): early_stopping_rounds 1..5000 and validation_ratio 0.05..0.5, for all three tasks.
- **How v3 judges these:** v3 judges only categorical choices, so every one of these ranges is recorded with `refused: false` (`static_spaces.json`, `"predicate": "v3"`).
