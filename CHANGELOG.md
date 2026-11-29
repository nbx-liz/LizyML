# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/),
and this project adheres to [Semantic Versioning](https://semver.org/).

## [Unreleased]

### Changed

- **`tune` refuses `category: training` choices that no trial can be built from** (H-0151, [#434](https://github.com/nbx-liz/LizyML/issues/434)). When the round runs trials, `check_round_space` (and so `estimate_tune_memory`) raises `CONFIG_INVALID` with `reason: "training_dimension_value"` before any study write, for a categorical `early_stopping_rounds` choice that is `None`, a `str` (even one `int()` can convert, such as `"5"`) or a non-finite `float`, and for a categorical `validation_ratio` choice that is `None`, or whose `float()` raises or falls outside the open interval (0, 1) (`nan` included), and for a choice of either dimension whose type is not exactly `None`, `bool`, `int`, `float` or `str` (a subclass, a numpy scalar or another object, which only a provider's default space can carry; config spaces already refuse them). The context carries `surface`, `dim`, `value` and `rule` (`none`, `str`, `not_finite`, `open_unit_interval` or `unsupported_type`). Before, most of these choices failed only inside the tune: depending on the choice, the whole tune aborted (`TUNING_FAILED`) or each trial that drew it failed (a budgeted tune recorded `assessment_failed`), and `estimate_tune_memory` reported a `None` patience or an out-of-interval ratio as an unevaluable point (`incomplete`); it now raises for them. The exception is a patience `str` that `int()` converts, such as `"5"`: it trained, and its estimate was evaluated, so refusing it is new. A space that mixes usable and unusable choices is now refused as a whole; numeric ranges, usable choices (numeric `str` ratios such as `"0.2"` included) and rounds that run no trial are unchanged. A resume is refused when it would run trials from a stored round whose effective space still holds such a choice (continuing that open round, or a next round that inherits its space); this release adds no way to run such a round with its recorded choices. The study can be kept only through a `space=` with `space_mode: replace` whose resolved space no longer holds the dimension: after a closed round, as the next round's space, or, for an open round that has no COMPLETE trial, as its H-0128 replacement. Under the default `space_mode: merge`, omitting the dimension brings back the provider's numeric default, which an open round's replacement refuses as a change of kind. To keep the dimension with other choices, start a new study.

## [0.23.0] - 2026-11-29

### Added

- **Public memory estimates: `Model.estimate_memory` and `Model.estimate_tune_memory`** (H-0150 part A, [#423](https://github.com/nbx-liz/LizyML/issues/423), [LizyStudio#729](https://github.com/nbx-liz/LizyStudio/issues/729)). `estimate_memory(data=None, params=None)` returns a `MemoryEstimate` equal to the assessment `fit` makes before it trains (no training, no state change). `estimate_tune_memory(...)` plans the next round through the same code as `tune` and returns a `TuneMemoryEstimate`: the largest estimate over the candidate points of that round's effective ranges (`envelope`), `status` `complete` or `incomplete`, and `unresolved`, `waiting_trials`, `round`, `n_candidates` and `failures`. It writes nothing to the study and leaves the Model unchanged. Both are estimates of extra CPU memory, not a process-RSS bound; an `incomplete` envelope is not an upper bound. They need the new optional provider capability `MemoryEstimateProvider` (the LightGBM provider has it), else `CONFIG_INVALID` with `reason: "memory_estimate_unsupported"`; a point with fewer than 1 round or leaf raises `reason: "memory_estimate_unevaluable"` from the estimate only (`fit` behaves as before). The H-0140 warning, its text and thresholds are unchanged. The opt-in `tune` memory budget ships in the same release (next entry). Internal: `MemoryAssessment` gained `rounds`; `tune()` phases A to D moved to `lizyml.core._tune_planning`. Code or tests that monkeypatch `build_splitter` for `tune` must patch `lizyml.core._tune_planning.build_splitter` (`lizyml.core._model_tuning` no longer imports it), and a patched `get_provider` must cover both `lizyml.core._tune_planning` and `lizyml.core._model_tuning`, which still resolves it for `restore_tuning`; the estimates resolve it in `lizyml.core._model_memory` and `lizyml.core._model_tune_memory`. Warnings raised while planning keep the attribution they had: the library-version and open-round `n_trials` warnings name the caller, and the classification `kfold` warning names `lizyml.core._model_tuning`.
- **Opt-in memory budget for `Model.tune`: `memory_budget_bytes`** (H-0150 part B, [#423](https://github.com/nbx-liz/LizyML/issues/423)). `tune(..., memory_budget_bytes=N)` refuses, before it trains, each trial whose estimate is over `N` (equal passes), whose memory assessment raises, or whose device is not the CPU. A refused trial is recorded as an ordinary FAIL (the reason and the budget are only in the `event='tune.trial.memory_refused'` log line and the trial error text; the device is read from the parameters the trial's adapter passes to LightGBM), and a round with no COMPLETE trial still raises `TUNING_FAILED`, whose context gains `memory_refused_this_call` and `memory_budget_bytes` (this call only; `0` and `None` without a budget). The value must be an `int` with `1 <= memory_budget_bytes <= 2**63 - 1` (a `bool` is not one; `CONFIG_INVALID` with `reason: "invalid_memory_budget"` otherwise, always checked before planning, and the refusal renders any value without raising). A round that runs trials but whose provider lacks either capability below, cannot estimate the adapter any candidate point of the round's envelope builds (the points `estimate_tune_memory` evaluates), or can reach a non-CPU device, is refused with `CONFIG_INVALID` before the round record is written; a foreign adapter that appears only at another sampled point refuses that trial as `assessment_failed`. A round that runs no trial closes as before. The budget is a per-call argument: it is not stored in the study or the round record and may change on resume. `None` (default) changes nothing. The budget also needs the new optional provider capability `TrialDeviceProvider` with `finalized_device(*, estimator_factory)`, the device entries of the parameters the built adapter passes to the library (the LightGBM provider has it); a provider whose `finalized_device` is not callable is refused like one without it. `MemoryEstimateProvider` keeps part A's methods, so both estimates accept a provider without `finalized_device`.

### Changed

- **`DESERIALIZATION_FAILED` from `Model.load` names an unreadable or missing pickle** ([#435](https://github.com/nbx-liz/LizyML/issues/435)). When `fit_result.pkl`, `refit_model.pkl` or `analysis_context.pkl` cannot be unpickled, `context` now also carries `file` (the bare file name) and `reason: "unreadable_pickle"`; the "Required artifact not found" refusal carries `file` and `reason: "missing_artifact"`. `path`, `cause` and the message text are unchanged.

### Fixed

- **`auto_num_leaves` no longer overflows for a large `max_depth`; #433 is fixed** ([#433](https://github.com/nbx-liz/LizyML/issues/433)). From `max_depth=1024` on, deriving `num_leaves` converted `2**max_depth` to `float` and raised a bare `OverflowError` before the cap applied: `Model.fit` failed with no `LizyMLError` code, and `Model.tune` aborted the whole study at the first such trial (`OverflowError` is outside the trial `catch=`). The derivation and the cap are unchanged and now apply without the overflow: such a depth derives 131072 leaves for any ratio the Config admits except a vanishingly small one (`num_leaves_ratio` is in (0, 1]), and every input the old formula could evaluate, including a float depth a search dimension samples, derives exactly the same value as before (the old expression is still evaluated first; only an overflow switches to an exact computation).

## [0.22.0] - 2026-11-20

### Changed

- **Tuning explicitly uses multivariate TPE and constant liar** (H-0149, [#419](https://github.com/nbx-liz/LizyML/issues/419)). Every new or reloaded sampler uses `TPESampler(seed=seed, multivariate=True, constant_liar=True)`. Optuna 4.x and earlier users get different trial sequences from trial 10 onward; Optuna 5.x users keep the same options as its defaults. A study already held by the same Model keeps its sampler. Reproducibility requires the same Config, seed and Optuna version: options cannot restore another version's sequence. Resuming with a different Optuna major still continues, with an additional sentence warning that sampler behavior and subsequent trials may differ even with the same seed. Only Optuna's construction-time `ExperimentalWarning` is suppressed; other warnings remain visible. The dependency range remains `optuna>=3.1`. The golden covers Optuna 3.1 to 5.1.

## [0.21.3] - 2026-11-17

### Fixed

- **Feature names LightGBM refuses are refused before training; #409 is fixed** (H-0148, [#409](https://github.com/nbx-liz/LizyML/issues/409)). `Model.fit` used to pass such names to LightGBM and raise its `LightGBMError` with no `LizyMLError` code, and `Model.tune` failed every trial into `TUNING_FAILED` (writing FAIL trials to a given storage). Both now refuse before any training (tune runs no trial and reads or writes no study) with `DATA_SCHEMA_INVALID`. A name holding one of `" , : [ ] { }` has `reason: "json_special_character_in_feature_name"`; a name that repeats an earlier one in LightGBM's eyes (after `str()`, a NUL cut, and spaces rewritten to `_`: `"a b"` beside `"a_b"`, `0` beside `"0"`) has `reason: "duplicate_feature_name"` with `first_column` and `first_position`. The context also holds `column`, `position` and `estimator_name`. Names with spaces that do not collide still train as before. The rule is the optional provider capability `FeatureNameRuleProvider`; the LightGBM provider has it.
- **Duplicate column names are refused before the data is split** (H-0148). A column label that appears more than once used to crash with `AttributeError` or `ValueError`. `Model.fit` and `Model.tune` now refuse it with `DATA_SCHEMA_INVALID` (`reason: "duplicate_column_name"`, with `column`, `positions` and `role`) when it is a feature or a Config role column (`data.target`, `data.time_col`, `data.group_col`, `split.blocks.col`, `split.groups.col`). A repeated role column is refused even when the split does not read it (for example a duplicated `group_col` with `kfold`, which used to fit), because which copy is meant is undefined. A repeated column that is not a role and is in `features.exclude` is still accepted. Labels repeat as pandas selects them (`0` with `False`, `1` with `1.0`; `None` apart from NaN); where the training-column selection of the installed pandas merges `None` and NaN (pandas 3.0 beside a string label), the LightGBM rule refuses them as `duplicate_feature_name`, and elsewhere they train.

### Changed

- **The lock file and CI moved to newer dependencies** (Dependabot, #413-#418): optuna 5.0.0, pyarrow 25.0.1, pytest 9.2.0, nbconvert 7.17.2, vulture 2.16, and `astral-sh/setup-uv` v10.3.3 in the workflows. The library's dependency ranges are unchanged (`optuna>=3.1` already admitted 5.0). Optuna 5.0 changed the defaults of `TPESampler` (multivariate TPE and constant liar), so a tune with the same seed samples differently under Optuna 4.x and 5.x; whether LizyML pins the sampler options is open in [#419](https://github.com/nbx-liz/LizyML/issues/419).

## [0.21.2] - 2026-11-16

### Fixed

- **A model whose feature names LightGBM's model text cannot hold intact is refused before saving; #406 is fixed** (H-0147, [#406](https://github.com/nbx-liz/LizyML/issues/406)). LightGBM writes the names as one space-separated line and reads it back line by line, splitting at `=` and at spaces. An empty feature name was dropped, so `Model.export` succeeded and `Model.load` then failed with `DESERIALIZATION_FAILED` (`Wrong size of feature_names`). A name holding `\n` or `\r` cut the line, so the model was refused or read back with the name cut short, and the text after the break could change its predictions. A `=` at the start of the first name or the end of the last one was also dropped when no other `=` kept it. `Model.export`, `lizyml.persistence.export` and `export_code` now refuse these models with `SERIALIZATION_FAILED` before writing anything, asking every saved booster (refit and every fold). The context holds `column`, `position`, `state`, `reason` (`empty_feature_name`, `line_break_in_feature_name` or `equals_sign_at_feature_names_edge`) and `surface`. `Model.fit` warns once per such name; fit and predict still work. For an empty name, `export_code` still refuses with its own H-0141 check first. A model saved by 0.21.1 or earlier with an empty name still cannot be loaded. `BaseEstimatorAdapter` gains `unsaveable_feature_names()`, which defaults to `[]`.
- **The two category-save refusals carry `context["reason"]`** (H-0147). A category value outside the saveable set now has `reason: "unsaveable_category_value"`, and a value LightGBM cannot write as JSON has `reason: "lightgbm_unwritable_category"`, beside the existing `column`, `value`, `type` and `state`. The messages are unchanged.

### Changed

- **The release path and CI are hardened, and the branch rulesets are enforced** (H-0146, [#407](https://github.com/nbx-liz/LizyML/issues/407)). The distribution build restores no uv cache and runs only on its own `vX.Y.Z` tag: `auto-release.yml` now dispatches `release.yml --ref <tag>`, where before every publish ran on `main`. Every action in the four workflows is pinned to a commit SHA, no checkout keeps its credentials (the tag push authenticates through `gh` in that step only), each job gets only the token permissions it needs, and every job has a timeout. A newer push cancels the older CI run of the same pull request. A new `Workflow lint` job runs zizmor and actionlint, and a new `CI (gate)` job passes only when the seven blocking jobs succeed; `CI (gate)` and `validate` are the required checks of the `main` and `develop` rulesets. Dependabot updates the uv lock file only, into `develop`, after a 7-day cooldown. CI and release only; the library is unchanged.

## [0.21.1] - 2026-10-24

### Fixed

- **A frozenset category value that does not read back as written is outside the saveable set; #391 is fixed** (H-0145, [#391](https://github.com/nbx-liz/LizyML/issues/391)). The codec writes NumPy scalars as plain values and a frozenset's items in a sorted order, so on the running NumPy some frozensets merge members or fail to compare when read back -- `np.uint64(4)` beside `np.timedelta64(4, "s")` on NumPy 1.24, a hash-colliding large `np.uint64` beside a fixed-unit `np.timedelta64` on NumPy 2.x. Such a value is now outside V, judged on the running NumPy: `fit` warns and returns instead of failing at its end with `DESERIALIZATION_FAILED`, the column takes the pandas path, and `Model.export`, `lizyml.persistence.export` and `export_code` refuse it with `SERIALIZATION_FAILED` before writing. At predict such a value is unseen, even when a saveable value with the same identity key (for example `frozenset({4, timedelta(seconds=4)})`) was fitted; before, it matched that category. The generated `train.py` refuses it before writing `pipeline_state.json`. The written form and saved models are unchanged.

### Changed

- **The latest-deps CI lane compares the H-0138 oracle of the same pandas minor** (H-0144, [#389](https://github.com/nbx-liz/LizyML/issues/389)). The non-blocking `Quality (latest deps)` job failed on every run because the per-version oracle of H-0138 did not exist for the newest pandas. Only that job (named by `LIZYML_H0138_ORACLE_MODE=latest-same-minor` and its `GITHUB_JOB`) now compares the nearest older oracle and H-0139 overlay of the same minor, and skips the model cases, before computing them, when numpy or LightGBM differ; every other lane still fails without its own version's files. The oracle module prints which files it compared. CONTRIBUTING.md describes how a new pandas minor is onboarded; the H-0139 overlay generator now reads a frozen copy of the codec and gains rule T. pandas 3.1.0 is onboarded this way (its oracle from the pre-H-0138 code, its overlay with 72 cases under rule T), so the lane compares pandas 3.1.x again. Test and CI only; the library is unchanged.

## [0.21.0] - 2026-10-22

### Added

- **A warning before LightGBM allocates memory for a large `num_leaves`** (H-0140, [#388](https://github.com/nbx-liz/LizyML/issues/388)). LightGBM sizes its histogram cache and every tree by the configured `num_leaves`, not by the leaves a tree grows: with `auto_num_leaves` and `max_depth=-1`, a 150-row fit asked for 131072 leaves and about 12 GB. `Model.fit` (once for all folds and the refit) and `Model.tune` (once per call; later trials are logged) now emit a `UserWarning` before training when the `num_leaves` LightGBM receives is at least 16384 or the estimated extra memory reaches 1 GiB. The warning names the value, its cause (derived from `max_depth`, set explicitly, or LightGBM's default 31) and an approximate estimate. It changes nothing; turn it into an error with a warnings filter to stop before training. The check is the optional `ResourceWarningProvider` provider capability.

### Changed

- **Saved artifacts are `format_version` 5** (H-0138). A new encoder state records `category_identity_version` and `identity_columns`; LizyML 0.20.0 and earlier refuse v5 artifacts. Artifacts of format 1-4 load and predict as before, with pandas' lookup, and `export_code` on such a model keeps it. `config.json` of `export_code` gains `category_identity_version`. See `docs/migration.md`.
- **The tutorial notebooks run offline** (H-0137, [#385](https://github.com/nbx-liz/LizyML/issues/385)). The five tutorials that downloaded credit-g, vehicle, diamonds and Jena climate on every run now read gzip CSV copies under `notebooks/data/`; `notebooks/data/manifest.toml` records each file's sha256, source, licence (CC BY 4.0, or MIT for diamonds) and how it was made, and `scripts/vendor_notebook_data.py` rebuilds them. The Jena file holds only the 10-minute rows behind the last 5000 hourly rows the tutorial uses, so its prepared data and results are unchanged. When copying a notebook out of `notebooks/`, copy `data/` with it. The sdist grows by about 1.5 MB; the wheel is unchanged.
  - Both notebook test layers refuse `socket.getaddrinfo` and `socket.socket.connect` inside the kernel and fail the run if either was called, so a tutorial that brings a remote load back fails even when it catches the error. The retry (H-0119) and the skip (#197) of network failures are removed.
- **A `np.timedelta64` in `Y` or `M` units is refused at fit** (H-0139). Such a value has no fixed length and so no category identity key; a categorical column holding one (in a row, nested, or declared) raises `DATA_SCHEMA_INVALID` with `reason: "calendar_timedelta64"`. A unitless `np.datetime64` (which NumPy cannot print) is refused the same way with `reason: "unitless_datetime64"`. At predict both are unseen.
- **`max_depth=0` is no limit, as in LightGBM** (H-0140). With `auto_num_leaves`, `max_depth=0` used to derive 8 leaves; it now derives like `-1` (131072 with the default ratio, and the new warning). Saved models keep their fitted parameters.
- **Boundary expansion no longer caps `max_depth` at 30** (H-0140). `parameter_bounds(task)["max_depth"]` is now `{"min": -1}`; an entry of `parameter_bounds` may give one side only. Studies already recorded keep their recorded range.

### Fixed

- **The save check no longer refuses keyed columns the generated code reads correctly** (H-0143). The check `Model.export`, `lizyml.persistence.export` and `export_code` run before writing (H-0136) judged the JSON route by running the runtime encoder on the JSON copy of the state. For a column looked up by identity key (H-0138, H-0139), that encoder also builds `pd.Categorical.from_codes` from the copied categories, which pandas can refuse -- for example `np.uint64(4)` (an `int` after JSON) beside `np.timedelta64(4, 'ps')`, depending on the hash seed -- although the generated `predict.py` looks the codes up by key and never builds it. The JSON route now judges such columns with the generated code's lookup (`keyed_codes`); the joblib route and other columns are judged as before. CI now runs the slow tests on every PR.
- **`export_code` projects with non-string column names predict; #382 is fixed** (H-0141, [#382](https://github.com/nbx-liz/LizyML/issues/382)). A generated project now names every column by the string alias `str(name)` in `config.json`, `pipeline_state.json` and its inputs, so a project fitted with an int-named column (`7`) predicts from the typed frame, a CSV and a parquet file. Admitted names are `str`, `np.str_`, `int`, `float`, `bool`, `None` and `np.float64`; other names, an empty name, and two columns (or a non-string column and a Config role) with one alias are refused with `SERIALIZATION_FAILED` before anything is written, naming the columns. The generated scripts check the header of every CSV and parquet input, and both JSON files carry `column_name_policy: "str_alias_v1"`; projects written before keep their behaviour. The fitted model, Config and saved artifacts are unchanged. See `docs/migration.md`.
- **An int categorical column name no longer makes another column categorical** (H-0142, [#393](https://github.com/nbx-liz/LizyML/issues/393)). LightGBM reads an `int` entry of `categorical_feature` as a position, so a categorical column named `1` made column 1 categorical and one named `7` made none, silently. The LightGBM adapter now passes the declared columns' positions in the training frame. Models with string-named categorical columns train byte-identical boosters; newly fitted models whose int names were read as the wrong position change (they become correct); saved models are unchanged.
- **Date and time categories are matched by instant; #379 is fixed** (H-0139, [#379](https://github.com/nbx-liz/LizyML/issues/379)). The category identity key (`lizyml.core.category_temporal.temporal_key`) covers date and time values: aware `datetime` / `Timestamp` values are one category when they are the same UTC instant, whatever the time zone or fold; naive values when their wall-clock values are exactly equal (sub-ns `np.datetime64` included); durations when their lengths are equal. On pandas 2 a column of pytz `Timestamp`s in one zone no longer reports its own training rows unseen at predict, and every exit saves such a model. Newly fitted models change only where pandas coded temporal values wrongly or took two instants for one; saved models keep their lookup. `format_version` stays 5 and `category_identity_version` stays 1.
- **Category values pandas confused now fit and predict** (H-0138, [#378](https://github.com/nbx-liz/LizyML/issues/378), [#380](https://github.com/nbx-liz/LizyML/issues/380)). Which values are one category is decided by one structural key, `lizyml.core.category_values.category_identity_key`: numbers equal as numbers are one category (`Decimal("1")` and `np.int8(1)`), and a NumPy scalar and a tuple holding the same number are two. A column holding `Decimal("1")` beside a NumPy integer no longer fails in transform with a bare `TypeError`; a column holding a NumPy scalar beside a tuple no longer gets codes that depend on the batch order or calls a learned value unseen; `2**70` beside `np.bool_` no longer fails the cast. Columns pandas already handled correctly keep their categories, mode, codes and trained model. Columns with a date or time value are unchanged (#379 is H-0139). The generated `train.py` / `predict.py` carry a copy of the key.

## [0.20.0] - 2026-10-20

### Added

- **A loaded model keeps its tuning history** (H-0134, [#315](https://github.com/nbx-liz/LizyML/issues/315)). `Model.export` (and `lizyml.persistence.export`) writes the trials, rounds and boundary report to `tuning_history.json`, declared under `tuning.history` in `metadata.json` and listed in `checksums`, so `tuning_table()`, `tuning_plot()` and `boundary_table()` on the loaded model return what they returned before the export. The file is strict JSON (NaN and infinities tagged, parameter order kept) and is read only when declared; a malformed, missing, unlisted or tampered history raises `DESERIALIZATION_FAILED`. The tuning value codecs moved to `lizyml.core.tuning_codec` (re-exported by `lizyml.tuning.lineage_codec`).

- **Models whose category columns hold JSON-unsafe values can be saved** (H-0133, [#357](https://github.com/nbx-liz/LizyML/issues/357)). `bytes`, `Decimal`, dates, datetimes, `Timestamp` (with a timezone too), timedeltas, `complex`, their numpy scalars, and tuples / frozensets of these now go through `Model.export` -> `Model.load` and `export_code` with the same predictions.
  - A column holding a value LightGBM cannot write reaches LightGBM with positions `0..k-1` as its categories (same codes); other columns, and the booster `get_native_model()` returns for them, are unchanged.
  - One closed value set (`lizyml.core.category_values`) decides what `Model.export`, `lizyml.persistence.export` and `export_code` accept; values outside it are refused before anything is written, and `fit` warns.
  - `export_code` writes non-plain feature-category values as tagged JSON that the generated scripts decode, so tuples are no longer refused; target labels keep the plain set.

- **`mase`, the mean absolute scaled error, as a regression metric** (H-0132, [#355](https://github.com/nbx-liz/LizyML/issues/355)). MASE divides the MAE by the MAE of predicting the training mean, so it is defined when the target contains zeros (where `mape` is refused) and can be the tune objective (`evaluation.metrics: [mase]`) or a training metric (`params: {metric: [mase]}`).
  - The scale comes from the training-side targets: each fold's outer-train rows for the OOF and in-fold values, and the rows the booster trains on (inner-train with inner validation) for the learning curve, so the learning curve and `FitResult.metrics` can differ. The pooled OOF value scales each row by the fold that validated it.
  - A constant (or non-finite) training target, or a split that puts a row in two validation folds, raises `UNSUPPORTED_METRIC`; in `tune` the trials fail and the round ends in `TUNING_FAILED`.
  - `BaseMetric` gains `needs_train_target` (default `False`) and `bind_train(y_train)`. Existing subclasses are unaffected; `__call__` keeps its two arguments.
  - The generated `train.py` computes the MASE scale from its own training rows: `build_feval_from_config(y_train)`.

- **Two interface types for the layer rules** (H-0130, [#362](https://github.com/nbx-liz/LizyML/issues/362)): `lizyml.training.results.RefitResultView`, a Protocol with `RefitResult`'s seven fields, and `lizyml.calibration.base.BaseCalibrationResult`, a marker base that `CalibrationResult` now inherits. `RefitResult` and `CalibrationResult` stay where they were, so saved artifacts keep naming the same classes and `format_version` is unchanged.

### Changed

- **`Model.export`, `lizyml.persistence.export` and `export_code` refuse a model a saved copy would answer differently for** (H-0136, [#372](https://github.com/nbx-liz/LizyML/issues/372)). Before writing anything, one shared check passes each saved category state through joblib and through the tagged JSON `export_code` writes. It refuses with `SERIALIZATION_FAILED` (context `serializer`, `kind`) when the learned categories, as one batch in the state's order, would get other codes or become unseen, or an unseen row the mode replaces would get another code; `fit` warns once it has finished.
  - This catches a pytz `Timestamp` at the repeated hour of a daylight-saving change, which pickle restores with another `fold` and which predict then treated as unseen after `Model.load`.
  - It also catches `np.uint64(4)` beside `np.timedelta64(4, 'M')`, for which `export_code` wrote a project whose `predict.py` failed. v0.19.0's `Model.export` saved that model, and the three exits now refuse it alike.
- **`Model.load` reads only the files `metadata.json`'s `checksums` lists** (H-0135, [#373](https://github.com/nbx-liz/LizyML/issues/373), [#374](https://github.com/nbx-liz/LizyML/issues/374)). An unlisted `analysis_context.pkl` left by an earlier export is ignored (logged at INFO), so the diagnostic methods no longer answer with another model's data. `checksums` must be exactly `{"algorithm": "sha256", "files": {...}}` with 64-digit lowercase hex digests and must list `fit_result.pkl` and `refit_model.pkl`; a malformed one (an empty list used to skip verification) is refused with `DESERIALIZATION_FAILED`, as is a format 3-4 artifact without it. Format 1-2 artifacts without checksums load as before. A directory under a payload's name is refused too; `context["reason"]` names each of these refusals. A `format_version` that is not an integer (`true` and `2.0` used to pass as 1 and 2) and a `metadata.json` that is not an object are refused as well, without a `reason` key, like the other version and metadata errors.
- **Exporting into a directory with an earlier export removes that export's `analysis_context.pkl` and `tuning_history.json` first** (H-0135); other files are kept.

- **Saved artifacts are `format_version` 4** (H-0134). LizyML v0.19.0 and earlier refuse them (`DESERIALIZATION_FAILED`), because they would ignore the tuning history and show an empty table.
- **A tuned model loaded from an artifact without a history (`format_version` 1-3) raises `MODEL_NOT_FIT` from `tuning_table()`, `tuning_plot()` and `boundary_table()`** (H-0134), with `context["missing"] == "tuning_history"`, instead of returning an empty DataFrame or a figure with no traces. The tuned parameters still load and `fit()` uses them.

- **Saved artifacts were raised to `format_version` 3** (H-0133). LizyML v0.19.0 and earlier refuse them (`DESERIALIZATION_FAILED`), because they would read a renamed category column as raw values and predict wrongly. v1 and v2 artifacts load and predict as before. `metadata.json` now records `declared_categories` for every column the input held as `category` dtype (tagged when needed) instead of leaving the whole record out when one value was not plain.

- **No import breaks BLUEPRINT §2.1's layer rules any more** (H-0130, [#362](https://github.com/nbx-liz/LizyML/issues/362)). The layer test's exception list of seventeen imports is empty:
  - §2.1 gains a "same-layer references" table that the test reads (`estimators/` may import `features/` and `metrics/`, as the provider and the LightGBM feval bridge do), and declares `metrics/registry.py` and `training/results.py` as interfaces.
  - `compute_oof_valid_mask` moved to `lizyml.core.types.oof_coverage`, and `RatioRange` / `SMART_RATIO_RANGES` to `lizyml.core.types.smart_ratio`. The old names (`lizyml.training.oof_assembly`, `lizyml.config.schema`) still export the same objects.
  - `lizyml.persistence.export` annotates `refit_result` as `RefitResultView`. Its arguments and behaviour are unchanged.
  - The internal `compute_shap_importance` now requires `pipeline_factory`. The facade always passed one.
  - BLUEPRINT §2.2 now says that a provider does not import `config/` and reads `model_cfg` by attribute, as the code does.
  - The layer test's type-dispatch and registry checks (R6) were withdrawn. BLUEPRINT §2.1 now defines concrete assembly and concrete type dispatch. The following are checked by review, not by tests, until H-0131's implementation and the matching architecture tests are merged: (1) concrete assembly, including selection by Config type, `name` or a value derived from them; (2) concrete type dispatch; (3) registry lookups that bypass the registry helpers; (4) rewriting registrations (an implementation module registering its own types is allowed).

### Deprecated

- **`lizyml.persistence.export(categories_checked=True)`** (H-0133). The argument is ignored and warns; the public export always checks the category values before writing anything. Will be removed in v1.0.

## [0.19.0] - 2026-10-14

### Changed -- action may be required

- **A resumed round whose own trials all fail raises `TUNING_FAILED`** (H-0128, [#348](https://github.com/nbx-liz/LizyML/issues/348)). It used to close `completed` and return the previous round's best whenever an earlier round had a COMPLETE trial, so a `space=` with no valid value looked like "nothing better was found". The round is now recorded `failed` and the Model is unchanged; the next `tune(resume=True, space=...)` starts a new round. The error's context adds `trial_states` (FAIL / PRUNED / interrupted counts for the round) and, when the call saw one, `first_error`; each failed trial's exception is now logged in `event='trial.failed'` (it said `reason=unknown`).
- **A LightGBM error fails the trial, not the round** (H-0128, [#349](https://github.com/nbx-liz/LizyML/issues/349)). An invalid value in a search range (for example `max_bin` 0-1) raised `lightgbm.basic.LightGBMError`, which stopped the round at its first trial and left it open; finishing it re-ran the broken space and a corrected `space=` was refused, so the study could only be abandoned. Such trials are now recorded FAIL and the round runs its budget (then closes `failed` if none completed). An open round with no COMPLETE trial can also be replaced: `tune(resume=True, space=<different>)` closes it `failed` with a `UserWarning` and starts a new round. Providers declare such error types through the optional `TrialErrorProvider` capability; the public `Tuner.tune` / `Tuner.run` take `extra_catch`.
- **The generated `train.py` reproduces the LizyML refit again** (H-0120, [#301](https://github.com/nbx-liz/LizyML/issues/301), [#304](https://github.com/nbx-liz/LizyML/issues/304)). H-0059 promised that `export_code`'s `train.py`, run on the same data, retrains the refit model; that had stopped being true. With early stopping it held out its own random rows, it trained in input order where time-ordered and blocked splits sort, it dropped multiclass `balanced` weights, and it numbered categories by their `str` (so `"1"` and `1` shared a code, and declared-but-unused categories were lost on a retrain). Measured on 500 rows, every early-stopping case differed by 0.011 to 0.276. It now rebuilds the refit's inner-validation split, row order, weights and category codes, and on the same data (saved as parquet) its uncalibrated predictions match LizyML's at `rtol=1e-7`. **A retrain of an existing generated project is unchanged**; export again to get the new `train.py`. The calibrator is still rebuilt, not reproduced. See BLUEPRINT §15.4 for the premises (same machine, same library versions) and the CSV condition.
- **`export_code` writes more, and refuses some values.** `config.json` gains `inner_valid`, `sample_weight`, `declared_categories`, `categorical_rule` and `_versions` (the generated `train.py` warns when a library version differs, and keeps training). `pipeline_state.json` holds each categorical column as `{"categories": [...], "mode": ...}` with typed values instead of `category_mappings` / `unseen_codes`. `requirements.txt` lists `pyarrow`. A category, mode or target label that JSON cannot return with its type (a `tuple`, `bytes`, a timestamp, a `Decimal`) now raises `SERIALIZATION_FAILED` before anything is written, instead of being written as `str`.
- **`model.params` naming a parameter a smart parameter manages is refused, in any spelling** (H-0121, [#280](https://github.com/nbx-liz/LizyML/issues/280)). The smart parameters write `num_leaves`, `min_data_in_leaf`, `min_data_in_bin`, `feature_contri`, `feature_pre_filter` and (binary) `scale_pos_weight`; a value for one of these in `model.params`, the provider's default fixed parameters, a tune's `best_model_params` or `fit(params=)` was silently overwritten or sent to LightGBM next to the smart value (12 alias spellings such as `max_leaves`, and `scale_pos_weight=10` trained with 0.951). `fit` and `tune` now refuse it with `CONFIG_INVALID` before training, naming the spelling, the smart parameter that manages it and the layer it came from. The three literal names `num_leaves`, `min_data_in_leaf` and `min_data_in_bin` used to be refused when the config was built; they are now refused at `fit` / `tune`, with the other spellings.
- **A `category: smart` search dimension must reach a smart parameter that is read** (H-0121, [#299](https://github.com/nbx-liz/LizyML/issues/299)). A smart dimension whose name is not a smart parameter (`num_leaves`, a typo) was accepted, recorded in `best_params` and never reached LightGBM; so was `num_leaves_ratio` with `auto_num_leaves: false`. `tune` now refuses, before the study, a smart dimension that names no smart parameter (a native name is pointed to `category: model`) and a dimension you wrote whose owner cannot be true in any trial. A dimension from the default space in that position, such as the default `num_leaves_ratio` with `auto_num_leaves: false`, is dropped instead and logged at INFO (`event='tune.drop_dims'`).
- **A regression config can no longer stratify on the target** (H-0120 amendment 2). `split.method: stratified_kfold` / `stratified_group_kfold`, an explicit `split.groups.stratify: true` or an explicit `inner_valid` with `stratify: true` on a regression task raises `CONFIG_INVALID` before training. Before, a continuous target stopped in scikit-learn with a raw `ValueError`, and an integer-valued one was silently stratified as if its values were classes. Use `kfold`, `group_kfold` or `stratify: false`.
- **`Model.export` records two more facts about the fit** (optional `metadata.json` keys, `format_version` unchanged): `applied_sample_weight`, the row-weight rule the refit used, and `declared_categories`, the features the input frame held as `category`. `export_code` reads them so that a `fit -> tune` model or a loaded one exports what the fit used. Artifacts written earlier load as before; for them those two facts are unknown.
- **`tune(resume=True)` continues a study only with the same objective** (H-0122, [#340](https://github.com/nbx-liz/LizyML/issues/340)). A study now records, in `lizyml:` study attributes, an identity of the objective its trials observe: the data (columns, dtypes, categories, values and row order), the config outside the search space (task, data and feature settings, `model`, the fixed parameters, `training`, `split`) and the first metric. A resume whose identity differs raises `CONFIG_INVALID` and names the parts that changed; before, it continued and mixed scores of different objectives into one study, and its best was compared across them. Library versions are recorded as well, and a different version only warns.
- **A study created before v0.19.0 cannot be continued.** It has no LizyML record, so whether its trials observe the current objective cannot be checked, and `tune(resume=True)` raises `CONFIG_INVALID`. Start again under a new `study_name`. This includes the study of a paused job (for example a paused LizyStudio job): finish paused jobs before upgrading.
- **Reattaching to a stored study takes `resume=True`.** `tune(resume=False, storage=..., study_name=...)` on a name the storage already holds raises `CONFIG_INVALID`; before, it re-attached silently. `tune(resume=True, storage=..., study_name=...)` from a new `Model` reattaches and restores the study's rounds and space, and creates the study when the storage lacks it, so the same call both starts a job and resumes it after a crash. A round left open by a crash is finished with its recorded space and remaining budget, and the trials the dead process left RUNNING are marked FAIL and counted in the budget.
- **A resumed round no longer re-evaluates the previous best, so its trials can differ.** Each resumed round used to start by enqueueing the previous best parameters and training them again. Every trial of a round is now a new TPE sample, so with the same seed a resumed round's trials, and possibly its best, differ from v0.18.0. `best_params` and `best_score` are still the best trial of the whole study.
- **More calls raise `CONFIG_INVALID` instead of being ignored or mixed in**: `study_name` without `storage`; `storage` without `study_name`, now checked before anything else (a `resume=True` on a Model without a study raised `TUNING_FAILED` first); a `resume=True` whose `storage` / `study_name` is not the study the Model holds (the arguments were ignored); `tuning.optuna.space` or `space_mode` edited between rounds (the edit was ignored; change the range with `tune(space=...)`); a `space=` that changes a dimension's distribution kind, `log`, choices or category; finishing an interrupted round with an `n_trials`, `expand_boundary` or `space=` other than the recorded one; a study whose LizyML record cannot be read or disagrees with its trials. Nothing is written to the study and the Model is unchanged. See `docs/migration.md`.
- **A search-space dimension outside the documented format raises `CONFIG_INVALID`** (H-0123, [#344](https://github.com/nbx-liz/LizyML/issues/344)). `tuning.optuna.space` and `tune(space=...)` are checked by one rule when `tune` resolves the space, before a study is created or written and before anything trains; the refusal's `context` names the dimension (`dim`), the `key`, a `reason` and the `surface`. Before, such a spec was silently read as a different search. Newly refused: a `log` that is not `true` / `false` (`log: "false"` searched on a log scale); a key outside the format, such as a misspelt key `lo`, and `low` / `high` on a categorical dimension; an `int` bound that is not a whole number (`1.7` was truncated to `1`; `"1.7"` raised a bare `ValueError`); a `category` other than `model` / `smart` / `training`; `choices` that is not a non-empty list or tuple (a string `"abc"` became three choices; a set, dict, range, numpy array or generator); a bound that is NaN or infinite, a `bool`, `bytes`, `Decimal`, `Fraction` or `None`, or a string that is not a number literal (`"nan"`, `"inf"`, `"0x10"`, `"1,000"`). A config spec that is not a mapping raised a bare `AttributeError`; it is now `CONFIG_INVALID` as well. The accepted format is in docs/config-reference.md and BLUEPRINT §11.1.
- **A search dimension's `step` is honoured** (H-0124, [#350](https://github.com/nbx-liz/LizyML/issues/350)). v0.18.0 silently ignored a `step` on a `float` / `int` dimension and searched the whole range without one, so the range inputs of LizyStudio, which send a `step` with every range, looked stepped but were not. A `step` now makes the dimension a grid with origin 0: the trials sample the multiples of `step` between `low` and `high`, and every trial trains on its grid point. `low` and `high` must both be multiples of `step` (judged in exact decimal arithmetic, so `[0.1, 0.3]` step `0.1` is accepted); a bound off the grid raises `CONFIG_INVALID` (`reason` `bound_off_grid`) with a range on the grid in the message, instead of Optuna's silent truncation, and a `step` that is not a positive finite number (a whole number of at least 1 on an `int` dimension) is refused too (`step_not_positive` for zero or below). A `log` dimension with a `step` is sampled on a log scale and rounded once to the nearest grid point (half to even); its smallest grid point is `step`. The trial list, `tuning_table`, the best parameters, `fit`, `restore_tuning`, export and the next round's boundary analysis report the grid point (`0.3`, not Optuna's `0.30000000000000004`), read with the step of the round each trial belongs to. Boundary expansion keeps the edges on the grid. Within a study, `tune(space=...)` may change a `step`, except an `int` log dimension's switch between a step of 1 (or none) and a larger one, which raises `CONFIG_INVALID`. The public `Tuner.tune`, which runs your own objective, refuses a `log` dimension with a `step` and returns the raw sampled values. `FloatDim` / `IntDim` gain an optional last field `step`. Bounds and steps are limited to what Optuna can sample (H-0124 amendment 1), with or without a `step`: a `float` dimension whose width `high - low` is past the largest float raises `CONFIG_INVALID` (`range_not_finite`; `[-1e308, 1e308]` is refused, `[-8e307, 8e307]` accepted), and an `int` dimension whose `low`, `high` or `step` is past `2**52` in absolute value raises `bound_too_large`. v0.18.0 failed such a range when sampling (`TUNING_FAILED` with an `OverflowError`) or, for `int` bounds from `2**53` to about `2**60`, silently sampled only some of the integers. `Tuner.tune` applies the limits to every numeric dimension, a stored study whose recorded space breaks them is `unreadable` / `inconsistent`, and boundary expansion leaves an edge it would push past them where it is (`expanded=False`, `clamped_to_bound=False`). **LizyStudio**: two of its catalogue's log-scale defaults with a `step` are off the grid and are now refused (`learning_rate` `[0.0001, 0.01]` step `0.001`, `lambda_l2` `[1e-6, 0.01]` step `0.0001`); LizyStudio must align its log defaults to the grid or stop sending `step` for log ranges ([nbx-liz/LizyStudio#688](https://github.com/nbx-liz/LizyStudio/issues/688)).
- **A smart search dimension's values are checked against its smart parameter** (H-0121 amendment 2, [#347](https://github.com/nbx-liz/LizyML/issues/347)). A `category: smart` dimension's value becomes the trial's smart parameter as it is, and v0.18.0 checked none of them: `auto_num_leaves` choices `["false"]` trained with `auto_num_leaves` on (`num_leaves=32`) and recorded `"false"` as the best, a ratio of 0 or below silently became another value (8 leaves, or 1 row), `None` for `num_leaves_ratio` failed with a bare `TypeError` after the study was written, and `balanced: [True]` on regression failed every trial. Each value a smart dimension can take must now be one the parameter can hold, judged by exact type: `auto_num_leaves` takes `true` / `false` in a categorical dimension; `balanced` takes `true` / `false` / `null` in a categorical dimension, without `true` on regression; `num_leaves_ratio` a number in `(0, 1]`; `min_data_in_leaf_ratio` / `min_data_in_bin_ratio` a number in `(0, 1)`, or `null` as a choice; `feature_weights` cannot be a dimension. Strings (`"false"`, `"0.5"`), `0` / `1` for a bool, a `bool` for a number, NaN and infinity are refused. A dimension outside the rule raises `CONFIG_INVALID` (`reason` `smart_value_invalid`, or `smart_value_unsupported_task`) before any study is created or written, whether it comes from `tuning.optuna.space`, `tune(space=...)`, the default space or an expansion. The boundary expansion of `num_leaves_ratio` now stops at `1.0` instead of `2.0` (the config's own range), and reports `clamped_to_bound=True`; with the default space this can change the trials, the best and a finite search's result. **Artifacts**: `Model.load` checks the recorded `best_smart_params` with the same rule and refuses one outside it with `DESERIALIZATION_FAILED`: an artifact exported after tuning with string booleans records a value its booster was not trained on, so tune and export again. Other artifacts load as before. `restore_tuning` refuses such a stored result with `CONFIG_INVALID`. `EstimatorProvider` gains the method `smart_value_rules()`; a third-party provider must implement it. **LizyStudio** sends its boolean smart choices as the strings `"true"` / `"false"`, which are now refused, and its `num_leaves_ratio` range input is bounded by the provider's upper bound, now 1.0 ([nbx-liz/LizyStudio#689](https://github.com/nbx-liz/LizyStudio/issues/689)).
- **The binary objective `cross_entropy_lambda` is refused, and so are artifacts trained with it** (H-0125, [#307](https://github.com/nbx-liz/LizyML/issues/307)). Its output is lambda, not a probability (the probability is `1 - exp(-lambda)`), but LizyML returned it as `predict().proba`: a fit on learnable data stopped in the evaluator with `METRIC_REQUIRES_PROBA`, and a short fit whose outputs stayed below 1 succeeded and returned values that are not probabilities. It now raises `CONFIG_INVALID` with `reason` `not_a_probability` before training, from `model.params` under any LightGBM spelling of `objective`, `fit(params=...)`, a tune result, a search dimension or a directly built `LGBMAdapter`; use `binary` or `cross_entropy`. `LGBMProvider().objective_choices("binary")` is now `("binary", "cross_entropy")`. **Artifacts**: `Model.load` reads the objective LightGBM recorded in every stored booster (each fold model and the refit model) and refuses an artifact trained with `cross_entropy_lambda` with `DESERIALIZATION_FAILED`; fit again and export again. Other artifacts load as before, and `format_version` is unchanged. `cross_entropy_lambda` as a training metric is still accepted. **LizyStudio** and **LizyML-Widget** offer it among their binary objectives. See docs/DEPRECATIONS.md.
- **Parameters on a LightGBM native metric are refused** (H-0125, [#313](https://github.com/nbx-liz/LizyML/issues/313)). In `model.params.metric`, a native metric's `{name: {param: value}}` parameters were silently dropped: `{"huber": {"delta": 9.0}}` trained LightGBM's `huber`, whose threshold is LightGBM's `alpha`, and `{"rmse": {"bogus": 1}}` was never checked. A native metric with non-empty parameters now raises `CONFIG_INVALID` (context `metric` and `params`) from every entry point (fit, a directly built adapter, each tune trial, `export_code`, and tune's pre-study check); a misspelt name is still reported as a misspelt name first. `{"huber": {}}` is the bare name, and custom feval metrics such as `{"precision_at_k": {"k": 5}}` keep their parameters. Put a LizyML metric with parameters in `evaluation.metrics`. **Artifacts** that recorded such parameters still load and predict (training never used them); a re-fit and `export_code` raise `CONFIG_INVALID`.
- **`tune` checks objective and metric values before the study** (H-0125, [#307](https://github.com/nbx-liz/LizyML/issues/307), [#313](https://github.com/nbx-liz/LizyML/issues/313)). The values a trial would train on were checked only inside each trial, where `CONFIG_INVALID` is a failed trial: a bad fixed value failed every trial and ended in `TUNING_FAILED` ("Check parameter ranges"), and a bad choice among good ones silently dropped its trials. `tune` now applies fit's rules, before any study is created or written (with `storage`, no study is created), to `model.params` with the round's fixed parameters laid over it and to every choice of a `category: model` dimension on `objective` or `metric` under any LightGBM spelling, whether from `tuning.optuna.space`, `tune(space=...)`, the default space or a resumed round; this covers any task's objectives, not only the two rules above. Such a dimension must be categorical: a `float` / `int` one raises `CONFIG_INVALID` with `reason` `not_categorical`. A parameter that a `category: model` dimension of the round samples is judged by the dimension's choices, not by the value it overrides, so in `merge` mode a `model.params` objective replaced by the default space's `objective` dimension is not refused. The public `lizyml.tuning.Tuner` does not check parameter values; its objective function owns that check.
- **Minimum dependency versions are raised to the lowest that run** (H-0126, [#295](https://github.com/nbx-liz/LizyML/issues/295)): `pydantic>=2.1` (2.0 could not import LizyML), `lightgbm>=4.4` (4.0-4.3 raise on `early_stopping_round=0` without a validation set), and the `tuning` extra's `optuna>=3.1` (3.0 cannot be installed together with the `calibration` extra's `scipy>=1.10`). Each floor, core and extras, was installed and the suite run on it; the other floors are unchanged.
- **Note for numpy 1.x (the floor is unchanged at 1.24): Platt with `method="TNC"` and `target_smoothing=False` can fail to converge on data where numpy 2 converges** (`CALIBRATION_FAILED`, H-0126). Not a change in LizyML: the optimiser's path differs by about 1e-8 between the numpy lines. The refusal is loud, and the generated `train.py` refuses the same scores.
- **Rounds are the study's.** A new study starts at round 1 (`resume=False` used to keep counting the previous study's rounds), and a reattached Model continues the study's round numbers. A round that ends with no COMPLETE trial in the study is recorded `failed`, still raises `TUNING_FAILED`, and is left out of `TuningResult.rounds`, so `rounds` can start at round 2. `RoundSummary.n_trials` is the number of trials the round ran. `TuneProgressInfo.current_trial` counts within the round and continues at K+1 when a round with K finished trials is resumed.

### Added

- **`BaseEstimatorAdapter.unsaveable_categories(pipeline_state)`** (H-0129, [#360](https://github.com/nbx-liz/LizyML/issues/360)), a non-abstract method returning the category values the estimator cannot write when its model is saved, as `UnsaveableCategory(column, shown, type_name)` (new in `lizyml.estimators.base`). The default is `[]`; `LGBMAdapter` returns the values LightGBM cannot store as JSON (H-0127). `Model.export` and `lizyml.persistence.export` now ask the adapter saved with each pipeline state instead of importing the LightGBM rule into `persistence/`, so a third-party adapter is no longer checked against LightGBM's limits. Their arguments, messages and context are unchanged; a result whose per-fold states and fold models do not pair up is refused with `SERIALIZATION_FAILED` (`fold_states`, `models`) before anything is written.
- **A test of BLUEPRINT §2.1's layer rules** (H-0129): `tests/test_architecture/test_layer_rules.py` reads the §2.1 table (now placing every `lizyml` module, with an interface column; `core/param_domain` and `core/specs` are Layer 0, `codegen/` Layer 3) and checks every import. Seventeen existing imports that break a rule are an exact-count exception list ([#362](https://github.com/nbx-liz/LizyML/issues/362)).
- **`Model.tune(space=...)`** (H-0122): a round's search space, in the form of `tuning.optuna.space`, resolved by the study's `space_mode`. Ranges may move between rounds; trials of the old range stay observations, and their best stays a candidate. A dimension whose declaration changed is not expanded in that round, and a dimension left out is no longer searched.
- **`Model.restore_tuning(storage, study_name, data=None)`** returns a stored study's last result without adding trials, for a process that died after the round closed but before it received the result. `fit()` then trains with the best trial, and `tune(resume=True)` starts the next round.
- **`lizyml.tuning.read_study_lineage(storage, study_name)`** returns a frozen `StudyLineage` (`state`, `rounds`, `open_round`) with one `RoundRecord` per recorded round. It reads only: it writes no attribute and leaves RUNNING trials alone. Use it to choose between `tune(resume=True)`, `restore_tuning` and a new study.
- **`EstimatorProvider.smart_param_owners()`**, a Protocol method (H-0121): for each smart parameter that is read only while another one is true, that owner (`{"num_leaves_ratio": "auto_num_leaves"}` for LightGBM). `tune` uses it to refuse or drop smart dimensions that cannot have an effect. A third-party provider must add it; one without smart parameters returns `{}`.
- **`EstimatorProvider.default_params(task)`**, an optional Protocol method: the defaults a provider lays under the user's parameters. They are part of the objective identity, so a changed default refuses a resume. A third-party provider without it keeps working; its defaults are not checked.

### Fixed

- **A `Tuner` refusal no longer repeats the storage URL.** `Tuner(storage=..., study_name=None)` raised `CONFIG_INVALID` with `str(storage)` in its context, so `repr(error)` and any log of the context showed a database password. The context is now `{"surface": "Tuner(storage=)", "study_name_given": False}`, as in `Model.tune`'s own check.
- **A categorical column with integer categories predicts from `float16` and `longdouble` values** (H-0127, [#309](https://github.com/nbx-liz/LizyML/issues/309)). Both raised a raw pandas error (`NotImplementedError` / `ValueError: Buffer dtype mismatch`) with no `ErrorCode`, while `float32` / `float64` predicted. The values, as a column dtype or as numpy scalars in an `object` column, are now compared as float64. A `longdouble` value that float64 changes matches no category: it is unseen and follows `unseen_policy`, reported with its own text. A missing value stays missing. The generated `train.py` / `predict.py` do the same.
- **`Model.export` names a category value LightGBM cannot save, and writes nothing** (H-0127, [#338](https://github.com/nbx-liz/LizyML/issues/338)). A model whose categorical column holds `bytes`, `Decimal`, a date or timestamp, `Timedelta`, `complex`, `frozenset` or a `tuple` holding one fits and predicts, but LightGBM stores category values as JSON and cannot save it. `export` used to fail with `SERIALIZATION_FAILED: ... Circular reference detected` after writing part of `fit_result.pkl` (overwriting an earlier export in the same directory). It now raises `SERIALIZATION_FAILED` before writing, naming the column, value, type and pipeline state, and `fit` warns about such a column before training (`UserWarning`). Convert the column's values to `str` to save the model.
- **`unseen_policy` replaces a `tuple` category whole** (H-0127). With `mode`, an unseen value in a column whose training mode is a `tuple` raised pandas' `Replacement lists must match in length`; rows are now replaced by position.
- **The `Quality (lowest-direct deps)` CI lane installs the declared floors** (H-0126, [#295](https://github.com/nbx-liz/LizyML/issues/295)). It ran `uv sync --frozen`, which installs the lock, so no floor had been exercised. It now installs LizyML with every extra at `--resolution lowest-direct` without the lock, refuses unless every installed version equals its declared floor (`scripts/check_dependency_floors.py`, which prints the table), and runs the non-slow suite. The `quality` lanes check `uv lock --check` first.
- **Tuning works on optuna 3.1-3.3** (H-0126): the stored-study check used `optuna.get_all_study_names`, added in 3.4, and a restored `tuning_table()` could order its parameter columns differently from the live one. Parameters are now listed in the search space's order.
- **An `int` search dimension accepts a whole-number bound written with a decimal point or an exponent** (H-0123, [#344](https://github.com/nbx-liz/LizyML/issues/344)). `"16.0"` and `"1e2"` are now the bounds 16 and 100; before, they raised a bare `ValueError` from `int()`. YAML 1.1 reads `high: 1e2` as the string `"1e2"`, so such a config file failed. A float dimension's `low: 1e-4` was, and still is, the number 0.0001.
- **Boundary expansion no longer narrows or inverts a range** ([#342](https://github.com/nbx-liz/LizyML/issues/342)). A clamp moved an edge inward when the declared range lay outside the provider's bounds: `n_estimators: [3, 5]` with the lower bound 10 and the best at 3 became `[10, 5]`, and every trial of the round failed. The `IntDim` `max(1, ...)` guard likewise raised `max_depth`'s `-1` and `bagging_freq`'s `0` when only the upper edge expanded. An edge now only moves outward; such a range stays as declared and is reported `expanded=False` (with `clamped_to_bound=True` when a bound stopped it).
- **The best trial's parameters are split by the study's records** ([#340](https://github.com/nbx-liz/LizyML/issues/340)), not by the current space. A best trial holding a dimension that is no longer searched sends it where it was searched: a removed smart dimension such as `num_leaves_ratio` no longer reaches LightGBM as an unknown parameter.
- **Round separators in `tuning_plot` and the `round` column of `tuning_table` follow the trials' rounds** ([#340](https://github.com/nbx-liz/LizyML/issues/340)). They were stacked from `RoundSummary.n_trials`, which put them in the wrong place after a `failed` round or a round a `timeout` cut short.
- **`TuneProgressInfo.current_trial` no longer exceeds `total_trials` after a reattach** ([#340](https://github.com/nbx-liz/LizyML/issues/340)).
- **`tune` refuses a parameter a smart search dimension would overwrite** ([#341](https://github.com/nbx-liz/LizyML/issues/341), H-0121 amendment 1). With `auto_num_leaves: false`, `model.params.max_leaves: 12` and a `category: smart` dimension `auto_num_leaves: [True]`, every trial trained with both `max_leaves=12` and `num_leaves=32` (LightGBM keeps `num_leaves`), and the following `fit` was refused. `model.params`, the round's fixed parameters and `category: model` dimensions are now checked against every state the round's smart dimensions can take, and the tune is refused with `CONFIG_INVALID` before any trial.

### Documentation

- **The learning curve's metric definitions are stated, and its plot titles show them** (H-0125, [#354](https://github.com/nbx-liz/LizyML/issues/354)). `FitResult.history` is LightGBM's evaluation, under LightGBM's names and definitions, while `FitResult.metrics` is LizyML's. Two names mean different things in the two: `huber` (LightGBM's threshold is `alpha`, default 0.9; LizyML's `delta`, default 1.0) and `mape` (LightGBM's ratio `|y-p| / max(1,|y|)`; LizyML's percentage `|y-p| / |y|`). Both are in the default regression training metrics, so the default learning curve always showed them; on one measured fit `mape` was 0.331 in the curve and 154.05 in `FitResult.metrics`. LizyML keeps its definitions, which are the common ones. BLUEPRINT, docs/config-reference.md and docs/api.md now say so, and `plot_learning_curve` titles those subplots with LightGBM's definition, e.g. `valid_0/huber (LightGBM: threshold = alpha)`; the legend, the axes and the `metrics=` filter (by the bare name) are unchanged. A test records every accepted native metric with real LightGBM and pins the annotated names to the ones whose values differ.
- **`docs/examples.md` describes what each notebook does and needs.** The index named methods several notebooks never call (`evaluate()` and `export()` in the regression tutorial, OOF coverage in the binary and time-series tutorials, `oof_per_fold` in the multiclass tutorial, a Beta run in the calibration tutorial) and listed the wrong extras for seven of the eight notebooks: four entries marked `none (base install)` plot (`lizyml[plots]`), three of them also compute SHAP (`lizyml[explain]`), and the tuning, SHAP and calibration entries left out `lizyml[plots]`. The binary tutorial's text said Platt scaling where its config uses isotonic calibration, and the calibration tutorial said Beta needs `lizyml[calibration]`, while scikit-learn already installs scipy. The index is now checked against each notebook's declared examples (see the H-0119 entry below).
- **The codegen tutorial runs its equivalence check.** It ran the generated `test_equivalence.py` through `pytest`, which found no tests in it, and printed the failure instead of stopping; its text described a comparison with OOF predictions at `atol=1e-5`. It now writes `Model.predict()` reference predictions and runs `python test_equivalence.py <data> --reference <file>`, which stops the notebook on a mismatch.
- **The notebook index is a closed contract (H-0119, [#334](https://github.com/nbx-liz/LizyML/issues/334)).** Each notebook declares the `Model` methods it demonstrates and the extras it needs in `metadata.lizyml.index`. Its `index-example` cells hold those examples in a closed grammar (`R.m(...)` or `N = R.m(...)` with plain values as arguments). `docs/examples.md` now opens with a generated table of every notebook, the methods it demonstrates and the extras it needs; the handwritten descriptions follow it. `scripts/examples_index.py --check` compares that table line for line, and `--write` regenerates it. `--write` locates the old table by the row count and SHA-256 recorded in it, refuses a damaged one without touching the file, and replaces the file atomically. The extras are derived from a private method-to-extra registry, `lizyml/_extras.py`. Two CI jobs back it. One calls every registry row without its extra and expects `OPTIONAL_DEP_MISSING`. The other runs each notebook with only its declared extras and records that every tagged example ran on a real `Model`. Both run on every PR to main or develop and every push to main, and a single gate job passes only when both succeed. This replaces the static `ast` check that #335 added. The codegen tutorial now starts its subprocesses with `sys.executable`.

## [0.18.0] - 2026-10-08

Phase 3 of the defect-discovery audit (`docs/audits/2026-09-defect-discovery/`): parameters reach LightGBM under one spelling or are refused, refusals name their source, and checks that answered "clean" without looking now fail loudly. Read *Removed* and *Changed* before upgrading; `docs/migration.md` lists what to change.

### Removed -- breaking

- **Breaking: `ErrorCode.DATA_FINGERPRINT_MISMATCH` is removed** ([#263](https://github.com/nbx-liz/LizyML/issues/263)). Nothing ever raised it: no prediction-time comparison against the recorded fingerprint is satisfiable (row counts differ between valid batches, `file_hash` is `None` for every `fit(df)`, `column_hash` depends on column order). Code that references the member now gets `AttributeError`. `DataFingerprint` is still recorded as provenance. Missing columns raise `DATA_SCHEMA_INVALID`, and a column numeric at fit that arrives with a non-numeric dtype raises `INCOMPATIBLE_COLUMNS` (a numeric arrival of another width, such as `int64` for a `float64` column, still predicts).

- **`feature_weights` in `model.params` is no longer accepted; use `feature_contri`** ([#261](https://github.com/nbx-liz/LizyML/issues/261)). This is the LightGBM parameter dict, not the smart Config field `model.feature_weights`, which stays and now takes effect (see *Changed*). `feature_weights` is not a LightGBM parameter — it is neither a canonical name nor an alias in LightGBM's own `LGBM_DumpParamAliases` — so **it has never had any effect** since it shipped. Measured with the same data and seed, a fit with `feature_weights` set produced an importance ordering and gain identical to one without it, while `feature_contri` changed both. A config carrying `feature_weights` in `model.params` now raises `CONFIG_INVALID` instead of training a model in which it did nothing.

  ```yaml
  model:
    params:
      feature_weights: [0.0, 1.0, 1.0]   # before: accepted, inert
      feature_contri:  [0.0, 1.0, 1.0]   # after:  the same intent, and it applies
  ```

  A run that used `feature_weights` and looked fine was training without per-feature weighting. Renaming the key will change the model it produces — that is the point.

### Changed -- action may be required

- **Changed -- results change: `model.feature_weights` now takes effect** (H-0093, [#261](https://github.com/nbx-liz/LizyML/issues/261)). The smart parameter emitted its weights to LightGBM under the key `feature_weights`, which LightGBM does not define and discarded, so it never had an effect (measured: a byte-identical model). It now emits `feature_contri` (with `feature_pre_filter: false`), and the Config field keeps its name. A config that sets `model.feature_weights` trains a different model from before.

- **One parameter written under two spellings is now refused whatever the two values are** (H-0096, [#264](https://github.com/nbx-liz/LizyML/issues/264)). Until now the pair was allowed through when the two values were *equal*, so `model.params: {"learning_rate": 0.5, "eta": 0.5}` trained and `{"learning_rate": 0.5, "eta": 0.9}` was refused. Both are refused now, on every surface -- `model.params`, `fit(params=...)`, `calibration.params`, a restored tuning result, and the estimator adapter. **Write the parameter once, under one spelling.** The refusal names every spelling you used and the surface it came from. A parameter written under a **single** spelling is untouched, alias or not. Measured over everything this repository's suite constructs: **no pre-existing config or test reaches the behaviour that changed** -- all 37 occurrences of the tolerated case are tests written to exercise the tolerance itself. Restored artifacts are the one place a duplicate can arrive without you writing it: `tune()` has refused duplicate search dimensions since earlier in this release, so only a `best_model_params` written before that can trip this, and re-fitting it is now refused rather than resolved by the library (`Model.load()` still reads the artifact). Why the tolerance went rather than being repaired: deciding whether two arbitrary Python values are "the same" has no closed domain, and it was the source of nine consecutive rounds of review findings. LightGBM itself does not make that judgement either -- it warns about the duplicate whether or not the values agree, and resolves it by a fixed precedence.

- **Parameter values are normalised at the surface they are written on, and values outside the accepted set are refused before training** (H-0095, [#264](https://github.com/nbx-liz/LizyML/issues/264)). A parameter value written in `model.params`, `fit(params=...)`, `calibration.params`, or restored from a tuning artifact must now be `None`, `bool`, `int`, `float`, `str`, `pathlib.Path`, a numpy scalar, a list/tuple/1-D numpy array of those (whose elements may be lists of those, one level deep), or a dict with str keys holding those. Anything else raises `CONFIG_INVALID` naming the parameter and the surface. LightGBM itself is more permissive -- it accepts any object `float()` survives -- so this is deliberately narrower: an object that answers `__format__`, `__str__` or `__eq__` differently in different places trained a model nobody chose. (The set was first closed so that two spellings of a value could be compared; H-0096 removed that comparison, and what still needs it closed is the assertion before training and `export_code`, which writes the same values through `json.dump`.) Values are normalised to plain Python without changing the bytes LightGBM receives; the one exception is a reduced-precision numpy float whose printed form no plain number reproduces (`numpy.float16(1e3)` prints as `1e+03`), which is refused rather than rounded. **Measured over every parameter value this repository's suite constructs: 14 of 1518 are refused, and all 14 are objects the suite builds to exercise the refusal.** Ordinary configs are unaffected. A `numpy` scalar or array you pass still works and now arrives at LightGBM as a plain value, which is visible in `params_table()` -- but only for the numpy types a parameter value can be (integers, floats, booleans, strings). `numpy.timedelta64` is refused, because it is a `numpy.integer` whose printed form is `1 nanoseconds` while the integer it converts to is `1`: it used to train on the second. A **subclass** of `numpy.ndarray` is refused for the same reason: iterating one runs the subclass method, and what a caller method returns is not required to be the same twice. Plain arrays and plain numpy scalars are unaffected. A `pathlib.PurePosixPath` or `PureWindowsPath` is refused -- LightGBM writes flavours of `Path`, and a pure path is not one -- and so is an integer too long for Python to convert to a string (above 4300 digits by default), which LightGBM could not have written either. A `pathlib.Path` you pass is accepted and carried on as its text: LightGBM is sent the same characters either way, and a path that stayed a path made `export_code()` raise `TypeError: Object of type PosixPath is not JSON serializable` after a run that had trained successfully. A metric entry written as a mapping (`metric={"precision_at_k": {"k": 15}}`) is unaffected: the adapter consumes it before serialisation, so it is accepted at the surface and refused only if it somehow survives to the trainer.

- **A `set` is now refused as a parameter value** (H-0095, [#264](https://github.com/nbx-liz/LizyML/issues/264)). LightGBM serialises one, but every sequence parameter it takes is positional -- `feature_contri` reads element *i* as feature *i* -- and a set has no order, so which parameter it becomes is decided by hash order. Writing one now raises `CONFIG_INVALID` at the surface instead of training on an order nobody chose. Measured: **0 of 1518** parameter values this repository's suite constructs is a set. Write a list.

- Identify the winning input and parameter spelling when merged LightGBM
  objective or metric values are invalid, before training starts.

- Reject duplicate seed or verbosity spellings in direct `LGBMAdapter` calls.
  Migration: supply each parameter once; canonical-wins behavior is removed.
  Single-spelling aliases remain supported.

- **Tuning optimises in the metric's direction, and search dimensions nothing consumes are refused** (H-0099, [#258](https://github.com/nbx-liz/LizyML/issues/258), [#279](https://github.com/nbx-liz/LizyML/issues/279), [#282](https://github.com/nbx-liz/LizyML/issues/282)). An omitted or `null` `tuning.optuna.params.direction` is now taken from the first evaluation metric's `greater_is_better`; before, 10 of the 22 task x metric pairs inferred the wrong orientation, so the study could report its worst trial as `best_score`. An explicit `minimize` / `maximize` that contradicts the metric, or an existing study created in the other direction, raises `CONFIG_INVALID` before the study starts. A `category: model` dimension that an active smart parameter would overwrite (for example `num_leaves` or an alias of it under `auto_num_leaves`), and a `category: training` dimension other than `early_stopping_rounds` / `validation_ratio`, are refused instead of being sampled and then discarded. **Migration:** omit `direction` (or set it to `null`), disable the smart parameter to tune its native one, remove unsupported training dimensions, and use a new study name for a study that was optimised in the wrong direction.

- **A partial tuning space keeps the provider's other default dimensions** (H-0102). `tuning.optuna.space_mode` is new and defaults to `merge`: each dimension you write replaces the default dimension for the same parameter (matched by parameter identity, so `eta` replaces `learning_rate`), and the rest of the default space is kept. Before, naming one parameter dropped every other default dimension. **Migration:** set `space_mode: replace` to keep the previous behaviour; a partial space may now search, and train, more dimensions. An empty or omitted space still uses the defaults, automatic boundary expansion on a partial space needs `tune(expand_boundary=True)`, and a changed space needs a new study.

- **Changed -- results change for `platt`**: Platt scaling is now fitted as Platt defined it -- slope and intercept by maximum likelihood with smoothed targets and no penalty -- instead of `LogisticRegression(C=1.0)`, which added an L2 penalty and used 0/1 targets. Calibrated outputs of new `platt` fits change; the measured difference is small (none at n=2000, expected calibration error 0.114 to 0.107 at n=100). Artifacts saved earlier load and predict exactly as before.

- **Migration**: a LogisticRegression name such as `C` in `calibration.params` for `platt` is now refused; it never had an effect.

- **Changed -- results change for multiclass `balanced`: the final refit trains with the CV folds' class weights** (H-0103, [#269](https://github.com/nbx-liz/LizyML/issues/269)). With a multiclass task and `balanced` active (including the default `balanced: null`), each CV fold model trained with balanced sample weights and the final refit trained without them, so the model you predicted and exported with differed from the models whose OOF metrics you were shown. The refit now receives the same weights. Predictions and exports of such fits change; CV folds and OOF metrics do not; regression, binary and `balanced: false` are unchanged, and saved artifacts predict as before. `RefitTrainer.fit` takes a new optional `sample_weight` argument. The generated `train.py` still retrains without the weights ([#301](https://github.com/nbx-liz/LizyML/issues/301)).

- **Changed -- results may change: metrics computed by the LightGBM feval receive the model's probabilities once** (H-0105, [#306](https://github.com/nbx-liz/LizyML/issues/306)). The feval re-applied the sigmoid (binary) or softmax (multiclass) to values that were already probabilities, so binary `accuracy` / `f1` / `brier` / `ece` and multiclass `brier` were computed on squashed values, and early stopping on `accuracy` or `f1` selected iteration 1. A config that lists one of these in `model.params.metric` with early stopping may now select a different iteration and train a different model; the `history` values are correct either way. Saved artifacts predict as before, and a newly exported `train.py` uses the corrected feval.

- **A third-party `EstimatorProvider` must implement four new methods** (H-0093, H-0094). `accepted_model_param_names()`, `smart_param_names()`, `smart_managed_param_names()` and `canonical_param_names()` are now part of the provider protocol. `fit()` and `tune()` use them for the parameter-name check, the smart-parameter ownership check and merging by parameter identity, whenever the parameters those checks read are present. The built-in `LGBMProvider` implements them.

- **`predict()` raises `INCOMPATIBLE_COLUMNS` when a column that was numeric (or bool) at fit arrives with a non-numeric dtype** (string, object, category, datetime, pyarrow numeric, ...). Before, these predictions failed with a raw LightGBM or numpy error that named no LizyML condition. `context["columns"]` lists each such column with its fit and predict dtypes. Every arrival this refuses failed before, so no prediction that used to succeed through the built-in pipeline is refused (33 dtypes measured). Columns that were categorical at fit are not checked.

- **The six probability metrics refuse values that are not probabilities with `METRIC_REQUIRES_PROBA`.** The six are `logloss`, `auc`, `auc_pr`, `brier`, `ece` and `precision_at_k`. Refused values are non-numeric, non-finite, outside [0, 1], or 1-D for more than two classes. Called directly with scores, `auc` / `auc_pr` / `ece` / `precision_at_k` used to compute silently and `logloss` / `brier` raised a raw scikit-learn error. **Changed -- action may be required:** a `Model.fit` with `objective: cross_entropy_lambda` whose metrics are limited to `auc` / `auc_pr` / `ece` / `precision_at_k` used to succeed and report outputs above 1 as probabilities. When its outputs exceed 1 (300 rounds on #307's data) it now raises `METRIC_REQUIRES_PROBA`; a short fit whose outputs stay below 1 still succeeds ([#307](https://github.com/nbx-liz/LizyML/issues/307) tracks the objective itself).

- **`config_version` is checked on every path into `Model`** ([#272](https://github.com/nbx-liz/LizyML/issues/272)). Before, a `LizyMLConfig` built with `model_validate`, `model_construct`, assignment or `model_copy(update=...)`, a version set through `LIZYML__config_version`, `config_version: false` (stored as `0`), and the string `"2.0"` (coerced to version 2) were all accepted with an unsupported version. A fractional float keeps its old outcome (`2.5` is unsupported, `1.5` is invalid); `inf` now raises `CONFIG_INVALID` instead of a raw `OverflowError`. `SUPPORTED_CONFIG_VERSIONS` is defined once, in `lizyml/config/version.py`, and stays importable from `lizyml.config.loader`.

- **Changed — action may be required: the leakage checks refuse a frame without the column they are named for** ([#311](https://github.com/nbx-liz/LizyML/issues/311)). `validate_no_target_leakage(df, target)` used to return `[]` when `target` was not a column of `df`, and `validate_time_series_order(df, time_col)` did the same for `time_col`. That is the same answer as a frame that was checked and found clean, so a misspelt name got a clean result from a check that compared nothing. Both now raise `LizyMLError(DATA_SCHEMA_INVALID)` before checking anything, whatever `raise_on_violation` is. `context` holds `target` / `time_col`, `missing_columns` and `available_columns`. Calls whose column is present behave as before. In the test suite, 2 of 51 calls passed a missing column, and both were the tests that pinned the old `[]`.

- **Changed — action may be required: a Platt or Beta calibration whose optimiser did not converge now fails** ([#297](https://github.com/nbx-liz/LizyML/issues/297)). Both calibrators used `scipy.optimize.minimize`'s coefficients without checking `success`. An optimisation that stopped at an iteration or evaluation limit, or after a failed line search, therefore shipped its intermediate or initial coefficients as a fitted calibrator, with no warning. Such a fit now raises `LizyMLError(CALIBRATION_FAILED)`, a new `ErrorCode`. `context` holds `calibrator`, `method`, scipy's `message` / `status` and `nit`. `Model.fit` adds `stage` (`"cross_fit"` with the `fold`, or `"c_final"`). The generated `train.py` raises `RuntimeError` in the same case. Measured over the test suite, no default-setting fit reaches this path (0 of 397 calls). A `calibration.params` `options` limit such as `{"maxiter": 1}` does.

- **Changed — action may be required: SHAP importance explains each CV fold model with that fold's own feature pipeline** ([#303](https://github.com/nbx-liz/LizyML/issues/303)). `importance(kind="shap")` used to encode every training row with the **last** fold's pipeline, although each fold model was trained, and predicted its OOF rows, on data its own pipeline encoded. With `features.auto_categorical: false`, a string column learns a different category set per fold, so the importance was computed on encodings the fold models never saw (measured: the `cat` importance moved by about 3-6 %), and under a sliding window `unseen_policy: "error"` made `importance(kind="shap")` raise `DATA_SCHEMA_INVALID` after `fit` had succeeded. `FitResult` now records each fold's pipeline state in a new field, `pipeline_state_per_fold`, and SHAP importance uses it, so it sees the same encoding and substitution as the OOF predictions. `auto_categorical: true` (the default), `features.categorical` and numeric-only data are unaffected. `pipeline_state` keeps its meaning (the last fold's state). `format_version` stays 2. Artifacts written before this load and predict as before, but `importance(kind="shap")` on them raises `MODEL_NOT_FIT` with `context["missing"] == "pipeline_state_per_fold"`: call `fit()` again to get the states (re-exporting does not create them). `compute_shap_importance` takes the states as a new last, optional argument; calls without it behave as before.

- **A non-string `objective` other than `None` is refused with `CONFIG_INVALID`** ([#270](https://github.com/nbx-liz/LizyML/issues/270)). A dict or list `objective`, written in `model.params`, in `fit(params=)` or to the LightGBM adapter directly, raised a raw `TypeError: unhashable type` from the task-compatibility check instead of the `CONFIG_INVALID` that H-0079 promises for an incompatible objective. It now raises `LizyMLError(CONFIG_INVALID)` before training, with the same `context` as an incompatible string and a message naming the value's type, so building the refusal neither formats nor hashes the value (a `str` subclass is judged by its text). The error keeps the value as written in `context`, so `repr(error)` still shows it through its own `__repr__`, and a value whose type lookups raise (a hostile `__class__` or metaclass) is outside this guarantee. Plain string objectives behave as before, and an explicit `None` still means "no override" and trains on the task default.

### Deprecated

- **Deprecated — action recommended: `purged_time_series` has one exclusion knob, `purge_gap`; `embargo` is merged into it** ([#273](https://github.com/nbx-liz/LizyML/issues/273)). The splitter subtracted `purge_gap` and `embargo` at the same position (the end of each training block), so they were one knob, and since training always comes before validation there is no position for an embargo after the validation block, which is what the term means. `embargo` (and the older `embargo_pct` / `gap`) is still accepted until v1.0, with a `DeprecationWarning` even when `0`, and its value is **added** to `purge_gap`: write `{purge_gap: 7}` instead of `{purge_gap: 5, embargo: 2}`. Folds, the inner-validation gap and calibration folds are unchanged for every input that fitted before, except `embargo: true`, which is now refused (below). At most one of `embargo` / `embargo_pct` / `gap` may be given. `model_dump()` no longer has an `embargo` key, and `PurgedTimeSeriesConfig` / `PurgedTimeSeriesSplitter` no longer have an `embargo` attribute; `PurgedTimeSeriesSplitter(embargo=...)` is deprecated the same way. Values now refused: `embargo: true` (was read as `1`); a negative `purge_gap` or `embargo` is a `CONFIG_INVALID` at config validation instead of a `ValueError` at fit; an overflowing `embargo_pct` / `gap` such as `"1e400"` is a `CONFIG_INVALID` instead of a leaked `OverflowError`. Models exported before this load with a `DeprecationWarning` and the same splits. `docs/config-reference.md` no longer draws an embargo after the validation block, and `docs/DEPRECATIONS.md` names H-0038 / H-0040 as the source of the older keys.

### Added

- **`features.unseen_policy` chooses what happens to a category not seen at fit, and substitutions at prediction are reported** (H-0104, [#259](https://github.com/nbx-liz/LizyML/issues/259), [#260](https://github.com/nbx-liz/LizyML/issues/260)). `"mode"` (the default, results unchanged), `"nan"` or `"error"`. At `predict()` an unseen category is now listed in `PredictionResult.warnings` instead of being replaced silently; substitutions on CV validation folds during `fit()` are not reported. Custom `BaseFeaturePipeline` subclasses no longer break at predict time. `EstimatorProvider.build_pipeline_factory` takes a new keyword argument, `unseen_policy`, which a third-party provider must accept. A newly exported `predict.py` reproduces the policy and keeps missing values missing instead of treating them as unseen. With `"error"`, `fit` can raise `DATA_SCHEMA_INVALID` when `features.auto_categorical` is false and a string column not listed in `features.categorical` has a value in a validation fold that its training rows lack (a declared categorical column learns its categories from all rows, so none is unseen within `fit`).

- **`calibration.params` now takes effect for `platt` and `beta`** ([#277](https://github.com/nbx-liz/LizyML/issues/277)). Both calibrators accepted the parameters and discarded them. They now accept `x0`, `method`, `bounds`, `tol` and `options` (and `target_smoothing` for `platt`), and refuse anything else with `CONFIG_INVALID` naming `calibration.params` before training starts, in `fit()` and in `tune()`. Measured: no config in this repository's suite passed params to either calibrator apart from the test that pinned the old accept-and-ignore behaviour.

- **`export_code()` rebuilds the calibrator with the same settings**: `config.json` carries `calibration_params`, and the generated `train.py` applies them for all three calibrators. Previously a retrain ignored them even for `isotonic`. The generated `requirements.txt` lists `scipy` for `platt` as well as `beta`.

- **A loaded model reports the inner-validation ratio its fit used** ([#281](https://github.com/nbx-liz/LizyML/issues/281)). After `tune -> fit -> export -> load`, `params_table()` and `export_code()` reported the configured `validation_ratio` instead of the tuned one the fit trained with, so the generated `train.py` held out a different fraction than the run did. `export()` now records the training overlay the fit applied as `applied_training_params` in `metadata.json` (`{}` when the fit applied none), holding the values as training converted them (the patience an integer, the ratio a float), and `Model.load()` restores it. `format_version` stays 2. Artifacts written before this load as before and fall back to the configured ratio; re-exporting one does not invent a record. A record no fit could have written (not an object, a name other than `early_stopping_rounds` / `validation_ratio`, a patience that is not an integer, a ratio that is not a finite float in (0, 1)) is refused on load with `DESERIALIZATION_FAILED`.

### Fixed

- **`Model.fit(params=...)` now reaches the trained model** (H-0094, [#264](https://github.com/nbx-liz/LizyML/issues/264)). The argument was accepted and documented as overriding `model.params`, and was never forwarded: the overlay that would apply it had no caller, so an override was discarded in silence and the booster trained on the config value. Two fits differing only in `params` produced byte-identical boosters. They now differ, at the documented priority (config defaults < tune best < `fit()` args). **If you passed `params=` before, your model was trained on the config values, not yours.** The override applies to that call only and does not mutate the config you handed in. A native name an active smart parameter resolves (`num_leaves` under `auto_num_leaves`, `min_data_in_leaf` / `min_data_in_bin` under their ratios, `scale_pos_weight` under `balanced`, `feature_contri` / `feature_pre_filter` under `feature_weights`) is **refused** with `CONFIG_INVALID` naming the smart parameter, rather than accepted and then replaced -- smart resolution runs downstream of the merge and wins. Disable the smart parameter to set the native one directly. The same collision inside a `category: model` tuning space is refused before the study starts since H-0099 ([#279](https://github.com/nbx-liz/LizyML/issues/279)).

- **Parameter names LightGBM does not define are refused instead of silently discarded** (H-0093, [#261](https://github.com/nbx-liz/LizyML/issues/261), [#262](https://github.com/nbx-liz/LizyML/issues/262)). LightGBM drops an unknown key without raising, and LizyML ships `verbose=-1`, so a misspelled or invented name produced a run that looked successful and in which the parameter did nothing. `model.params`, `tuning.optuna.space` (`category: model`), `calibration.params` for LightGBM-backed calibrators, the params `export_code()` generates, and now `fit(params=...)` are all checked against LightGBM's own registry before training starts, and an unknown name raises `CONFIG_INVALID` naming the surface it came from.

- **A parameter written under a LightGBM alias now takes effect** (H-0094, [#264](https://github.com/nbx-liz/LizyML/issues/264)). LightGBM accepts aliases (`eta` for `learning_rate`, `max_leaves` for `num_leaves`, …) and prefers the canonical spelling when both reach it. LizyML merges its own defaults, the config, the tuning result and the `fit()` override by dictionary key, so a parameter written as an alias survived beside the canonical one and was then ignored: `model.params: {"eta": 0.07}` trained at `0.001`, the default. The layers are now merged by parameter identity and only one spelling reaches LightGBM. **A config that set a parameter under an alias was silently training with the default; it will now train with your value**, which changes the model that config produces.

- **The boosting round count is honoured under any of its names, and one parameter written twice with different values is refused** (H-0094, [#264](https://github.com/nbx-liz/LizyML/issues/264)). Only the literal `n_estimators` was turned into LightGBM's `num_boost_round`; `num_iterations`, `num_round` and the rest stayed in the parameter dict and reached `lgb.train` beside a different round count. They now all set the rounds. Separately, `fit(params={"objective": "binary", "application": "cross_entropy"})` — one parameter under two spellings — now raises `CONFIG_INVALID` naming both, instead of letting the library decide which applies. **Since H-0096 this does not depend on the two values: a duplicate spelling is refused whether or not they agree.**

- **Tuning now evaluates the parameters it then selects** (H-0094, [#264](https://github.com/nbx-liz/LizyML/issues/264)). Trial parameters were merged into the config by dictionary key while every other layer was merged by parameter identity. With a config setting `learning_rate` and a search dimension named `eta`, **the trials trained at the config's value while the study recorded the trial's**, and the fit afterwards used the recorded one — so tuning selected a model it had never evaluated, and the reported best score belonged to a different model. Trial parameters are now overlaid by identity like every other layer. **A study whose search space named a parameter under an alias of one your config also set produced a meaningless best value; re-run it.**

- **Two spellings of one parameter are refused instead of both reaching LightGBM, on every layer** (H-0094, [#264](https://github.com/nbx-liz/LizyML/issues/264)). The rule that one parameter written twice under two spellings with different values raises `CONFIG_INVALID` was applied to `fit(params=...)` only. A config carrying both `learning_rate: 0.001` and `eta: 0.5` — in `model.params` or in `calibration.params` — sent both to `lgb.train` and the library silently kept the canonical one. Both layers are now refused, naming both spellings and the layer they came from. **Since H-0096 the values are not read at all** — see the H-0096 entry under *Changed -- action may be required*. Measured over every config this repository's suite constructs: **0 of 813** pre-existing configs with `model.params` and **0 of 22** with `calibration.params` are affected.

- **`export_code()` keeps a custom metric written under an alias** (H-0094, [#264](https://github.com/nbx-liz/LizyML/issues/264)). Training reads the metric by parameter identity, so `fit(params={"metrics": "brier"})` evaluated Brier correctly — but the exporter read the literal name `metric`, so the generated project carried `metric="None"` and **no evaluation function at all**. The generated `train_lgbm` did not merely lose the metric; it refused to run (`For early stopping, at least one dataset and eval metric is required`). The exporter now resolves the metric the way training does. **If you exported a project after setting `metrics` or `metric_types`, regenerate it.**

- **A parameter `training.*` already controls is refused instead of silently disagreeing** (H-0094, [#264](https://github.com/nbx-liz/LizyML/issues/264)). `training.early_stopping.rounds` and `training.seed` are LizyML's names for LightGBM's `early_stopping_round` and `seed`, and setting the native name in `model.params` or `fit(params=...)` disagreed with them **in opposite directions**: the early-stopping override reached `lgb.train` on every call while the configured patience still decided when to stop, and `seed` silently beat `training.seed`, so the run's reproducibility control was not the one the config declared. Both are now `CONFIG_INVALID`, under every spelling (`n_iter_no_change`, `random_state`, …), naming the `training.*` setting to change instead. Measured: **0 of 916** and **0 of 928** pre-existing configs are affected.

- **`params_table()` and `export_code()` report the early-stopping patience the run actually used** (H-0094, [#264](https://github.com/nbx-liz/LizyML/issues/264)). A tuning result supplies `early_stopping_rounds` and the trainer takes it, but both of these read the configured value instead. Measured: config 7, tuned 2, the run trained at 2, and both reported 7 -- so **`export_code()` generated a project that would train a different model**. All four readers of that setting now share one definition. **If you exported code after a tune that changed the patience, regenerate it.**

- **A restored tuning result naming one parameter twice is refused before re-training** (H-0094, [#264](https://github.com/nbx-liz/LizyML/issues/264)). `best_model_params` restored from an artifact was overlaid without checking its own internal duplicates, so a result carrying both `learning_rate` and `eta` sent both to `lgb.train` and the library kept the canonical one. `Model.load()` still reads such an artifact -- it is the record of a fit that happened -- but the re-fit now raises `CONFIG_INVALID`. Current `tune()` cannot produce such a result, since two dimensions naming one parameter are refused before the study starts.

- **`params_table()` reports a parameter written under an alias** (H-0094, [#264](https://github.com/nbx-liz/LizyML/issues/264)). After `fit(params={"eta": 0.5})` the booster trained at `learning_rate=0.5` and the table listed neither name, because it read a fixed list of canonical names out of the booster by literal spelling. It now resolves each by parameter identity.

- **A search dimension for a parameter `training.*` controls is refused before the study starts** (H-0094, [#264](https://github.com/nbx-liz/LizyML/issues/264)). A `category: model` dimension named `seed` or `early_stopping_round` was sampled, trained on, and recorded in `best_model_params` -- and then the `fit()` that follows refused it, so a completed study produced a result its own next step could not consume. Measured over all seven spellings of both parameters: each study trained real boosters before the refusal arrived. The conflict is now raised before the study starts, naming `tuning.optuna.space` and the training setting. Measured: **0 of 70** pre-existing `category: model` spaces are affected.

- **Two search dimensions naming one parameter are refused instead of one being optimised over for nothing** (H-0094, [#264](https://github.com/nbx-liz/LizyML/issues/264)). A `category: model` space with both `learning_rate` and `eta` sampled both on every trial and put both in the parameter dict, so LightGBM kept the canonical one and **the other dimension had no effect on any trial** — Optuna ranked the trials on an axis that did nothing, and `best_model_params` recorded the dead value, which the `fit` afterwards then carried. Two dimensions spelling one LightGBM parameter now raise `CONFIG_INVALID` before the study starts, naming both. As for the parameter dicts since H-0096, there is no same-value exemption: two dimensions sample independently. Measured: **0 of 69** pre-existing `category: model` spaces this repository's suite constructs are affected. (A dimension colliding with an active smart parameter, [#279](https://github.com/nbx-liz/LizyML/issues/279), is refused as well since H-0099.)

- **An alias in `calibration.params` now overrides the calibrator's default instead of being defeated by it** (H-0094, [#264](https://github.com/nbx-liz/LizyML/issues/264)). The isotonic calibrator merges your parameters over its own defaults by dictionary key, and those defaults use LightGBM's canonical names. So `calibration: {params: {eta: 0.5}}` passed every check — you wrote the parameter once — and then arrived at `lgb.train` beside the default `learning_rate: 0.03`, which LightGBM preferred: the calibrator trained at `0.03`. `random_state` was defeated the same way. Names are now canonicalised before the merge. **A calibration config that set a parameter under an alias was training at the calibrator's default; it will now train with your value.** Relatedly, the calibrator's own `verbose = -1` was written under an alias and could be overridden by writing `verbosity`; it is now forced under the canonical name and holds.

- **`params_table()` and `export_code()` describe the fit that happened, not the newest study** (H-0094, [#264](https://github.com/nbx-liz/LizyML/issues/264)). `tune()` replaces the tuning result without replacing the fitted models, so after `fit()` then `tune()` both surfaces reported the new study's early-stopping patience while the fitted models still carried the configured one — and `export_code`, which generates a project meant to reproduce the training, generated one that would train a different model. The patience is now read from the trained model itself, so it also survives `export()` / `load()`. The inner-validation ratio had the same shape in the other direction: a `category: training` `validation_ratio` dimension was applied by the trainer and neither surface reported it. Both now come from what the fit applied. A model restored with `Model.load()` reports the applied ratio too since H-0109 (under *Added*).

- **A `fit()` or `tune()` that fails no longer rewrites what the retained model reports** (H-0094, [#264](https://github.com/nbx-liz/LizyML/issues/264)). Both published their state where each value became available, which is before the call has succeeded. So a refused or failed call left the model that was kept describing the attempt that failed: `params_table()` and `export_code()` took the failed call's inner-validation ratio, and `_X` / `_y` — the data SHAP and the diagnostics read — became a frame no trained model had ever seen. Everything a report reads about a fit is now committed together with the fit result, and the same at the end of `tune()`.

- **`validate_no_target_leakage` no longer skips a column it cannot compare** ([#267](https://github.com/nbx-liz/LizyML/issues/267)). A column whose comparison with the target raised `TypeError` / `ValueError` was skipped, and the check returned the remaining columns' result -- `[]` if nothing else leaked, the same answer as a frame that was fully checked. Any other exception escaped raw, without the column name. Now any comparison failure raises `LizyMLError(DATA_SCHEMA_INVALID)` with `context["column"]` / `context["target"]` and the original error as `cause`, whatever `raise_on_violation` is. The reachable input is a numeric-declared pandas extension array whose `__array__` or `isna` raises. Measured: no ordinary column dtype reaches it (0 of 462 dtype x target cells, 0 of 13 calls in the test suite). Columns are still checked in order, so an earlier leaking column still raises `LEAKAGE_SUSPECTED` first.

- **`tune(resume=True)` no longer reports an expansion that leaves a range unchanged** ([#318](https://github.com/nbx-liz/LizyML/issues/318)). A dimension whose best value sat at an edge that was already on a clamp (`min_allowed` / `max_allowed`, the linear `0.0` floor, the `IntDim` `max(1, ...)` guard) was reported as expanded every round even though its range did not move. H-0078 decided such an expansion is re-judged as not expanded. It now reports `expanded=False` with `new_low` / `new_high` `None`, and it is left out of `BoundaryReport.expanded_names`, `RoundSummary.expanded_dims`, the progress callback's `expanded_dims` and the `expanded` column of `boundary_table()`. `clamped_to_bound` stays `True` when a `min_allowed` / `max_allowed` clamp caused it, and stays `False` for the `0.0` floor and the `max(1, ...)` guard, which never set it. `IntDim` expansion is computed in integer arithmetic, so the comparison stays exact above `2**53`. The search space itself is unchanged. In the default LightGBM space, `feature_fraction` and `bagging_fraction` start at their upper bound of 1.0.

### Documentation

- **BLUEPRINT states the contracts the code keeps.** It now folds in every decided proposal, and `docs/proposal_dispositions.toml` records each proposal's disposition, checked by a test (H-0110, [#271](https://github.com/nbx-liz/LizyML/issues/271)). It states one rule for the inner-validation gap: only an automatically resolved inner validation inherits the outer split's gap, and `TimeHoldoutInnerValid.gap` is set only by that resolution (H-0092, H-0101, [#265](https://github.com/nbx-liz/LizyML/issues/265)). `ARCHITECTURE.md` states `format_version` 2 ([#266](https://github.com/nbx-liz/LizyML/issues/266)). The `FitResult` and `PredictionResult` field lists in BLUEPRINT §7 and `docs/api.md` match the dataclasses, and a test keeps them in step ([#326](https://github.com/nbx-liz/LizyML/issues/326)).

- **BLUEPRINT §5.5 states where every defaulted constructor setting gets its value** ([#268](https://github.com/nbx-liz/LizyML/issues/268)). #268 reported 25 such settings as unreachable from Config; executing each path shows most were reachable under a different name. The six `max_train_size` / `max_test_size` come from `split.train_size_max` / `split.test_size_max`, `PrecisionAtK.k` / `ECE.n_bins` / `HuberLoss.delta` from dict-form metric entries in `evaluation.metrics`, and `early_stopping_rounds` from `training.early_stopping.rounds`. Of all 74, 60 receive a Config key's value, 4 come from a public argument, 3 are derived, 2 are fixed by the library (`LGBMAdapter.verbose_eval = -1`, `StratifiedKFoldSplitter.shuffle = True`) and 5 are internal. The 14 that no Config key sets are listed with their source in §5.5, and a test keeps the list complete. No behaviour changes.

- BLUEPRINT and HISTORY now state what the code does for five more behaviours. The legacy `embargo_pct` key rejects fractional values instead of converting them with `int()`. Under `output_dir`, `fit()` / `tune()` write `run.log` only (a pathless `export()` still writes to `{run_dir}/export`), and plots are never saved. Metrics carry no `supports_task` property; the registry decides which task a metric supports. There is no `migrations/` package. The error codes raised are `UNSUPPORTED_METRIC`, `EVALUATION_FAILED` and `CONFIG_INVALID`. HISTORY Status lines for seven implemented proposals are corrected ([#319](https://github.com/nbx-liz/LizyML/issues/319)). No other behaviour changes.

- `docs/api.md` and BLUEPRINT §16.2 now list exactly the `ErrorCode` members, and a test keeps both in step with the enum.

### Internal

- **Releases are tagged only from a merge commit of develop** (H-0117). `auto-release.yml` checks that a release PR's head is `develop` in this repository, that its merge commit has two parents and that its title is exactly `release: vX.Y.Z`, then tags the merge commit idempotently, so a re-run after a failed later step can finish. `scripts/release.py` no longer commits `CHANGELOG.md` on develop or pushes develop. `CONTRIBUTING.md` is the tracked source of the workflow rules.

- Derive parameter-domain predicates during normalization, removing duplicate
  structural walks without changing accepted values or estimator wire bytes.

- Pin the deliberate categorical-choice restriction and numeric-bound conversion
  across all search dimension types; numpy choices remain entrance errors.

- Tests only: 16 tests are repaired. Eleven whose names claimed an effect they did not observe now assert it where it happens, or name the unit they test. Five that observed their outcome without isolating it (they could pass vacuously, credited the wrong gate, or carried a name contradicting their assertion) are tightened or renamed. The re-measured population and the instruments that produced it are under `docs/audits/2026-09-defect-discovery/` (#270). No behaviour changes.

- A test now reads every public reporting surface before export and after load (440 cells). Two differences remain and are declared: `importance("gain")` moves by up to about 5e-6 relative because LightGBM writes split gains with six significant digits, and the tuning table, plot and boundary table lose the trial history H-0086 does not persist ([#315](https://github.com/nbx-liz/LizyML/issues/315)).

### Known issues

- `model.params` dict-form entries for a LightGBM-native metric drop their parameters ([#313](https://github.com/nbx-liz/LizyML/issues/313)).
- A loaded model's tuning table, plot and boundary table show no trials, because the trial history is not persisted ([#315](https://github.com/nbx-liz/LizyML/issues/315)).
- The generated `train.py` retrains a multiclass `balanced` model without class weights ([#301](https://github.com/nbx-liz/LizyML/issues/301)), and the generated pipeline keys categories by their string form ([#304](https://github.com/nbx-liz/LizyML/issues/304)).
- `objective: cross_entropy_lambda` outputs are not probabilities ([#307](https://github.com/nbx-liz/LizyML/issues/307)).

## [0.17.1] - 2026-07-04

Internal / test-quality patch — no user-facing API or behavior change ([#218](https://github.com/nbx-liz/LizyML/issues/218), [#247](https://github.com/nbx-liz/LizyML/pull/247)).

### Internal

- **Extracted pure helpers to remove white-box test mocking** ([#218](https://github.com/nbx-liz/LizyML/issues/218)). `explain/shap_explainer.py` gains `_normalize_shap_output(raw, task)` and `data/validators.py` gains `_series_perfectly_correlated(col, y)`, isolating the SHAP-output normalization and the target-leakage NaN-ordering guard so both are unit-testable with plain inputs. Pure refactor — public API / `FitResult` / `Artifacts` / `format_version` unchanged.

### Tests

- **Redistributed the date-batched / coverage-anchored test files into per-module `tests/test_<module>/` directories** ([#218](https://github.com/nbx-liz/LizyML/issues/218)). The `test_bugfix_batch_2026_04*.py`, `test_code_review_fixes.py`, and `test_coverage/test_edge_cases.py` grab-bags were split by the module under test (empty `test_coverage/` package removed). The SHAP-normalization and leakage-ordering suites now assert against the extracted helpers with plain inputs instead of patching library internals (`MagicMock` explainer / `np.allclose` monkeypatch), and a mismatched-NaN-count regression case pins the leakage guard's short-circuit ordering.

## [0.17.0] - 2026-07-04

Full-package review remediation release: leakage-safe codegen retrain, metrics
transparency, and facade decomposition (issues [#203](https://github.com/nbx-liz/LizyML/issues/203)–[#218](https://github.com/nbx-liz/LizyML/issues/218), [#228](https://github.com/nbx-liz/LizyML/issues/228), [#237](https://github.com/nbx-liz/LizyML/issues/237); H-0085–H-0091).

### Added

- **Leakage validators are now public API on `lizyml.data`** (H-0087, [#216](https://github.com/nbx-liz/LizyML/issues/216)). `validate_time_series_order`, `validate_no_target_leakage`, and `validate_group_split` (previously dead code with no call sites) are re-exported from `lizyml.data` and documented, so users can run explicit time-order / target-leakage / group-overlap checks in line with the leakage-first charter. They are not auto-wired into `Model.fit` (that behavior change is deferred to a future proposal). The empty, unused `lizyml.utils` package was removed. Additive; no behavior change.
- **Contract types and the unified exception are now importable from the top-level package** (H-0086, [#213](https://github.com/nbx-liz/LizyML/issues/213)). `FitResult`, `PredictionResult`, `TuningResult`, `LizyMLError`, `ErrorCode`, `load_config`, and `TaskType` are re-exported from `lizyml` (previously only reachable via the private-looking `lizyml.core.*` paths), and `DataFingerprint` is re-exported from `lizyml.core.types`. Users can now write `from lizyml import FitResult, LizyMLError` for type annotations and `except LizyMLError` handling. Purely additive; a golden test pins the top-level `__all__`.
- **Calibrated OOF metrics now surface an uncalibrated-fallback row count** (H-0089, [#218](https://github.com/nbx-liz/LizyML/issues/218)). When a cross-fit calibration fold has no usable training scores (e.g. a TimeSeriesCV first period whose rows are all uncovered) or a single-class training slice, its validation rows fall back to the **uncalibrated** OOF probabilities (documented H-0058 behavior). Previously this blend was silent. `CalibrationResult` now records `fallback_fold_flags` (per-fold) and `n_fallback_rows` (total), and `metrics["calibrated"]` carries a `fallback_row_count` alongside `oof` / `oof_per_fold`. Additive — the common fully-calibrated case reports `0`, existing calibrated metric values are unchanged, and `format_version` stays `2` (pre-#218 `CalibrationResult` objects read back as `0` via `getattr`).
- **Tuned parameters are now persisted and restored across `export()` / `Model.load()`** (H-0086, [#215](https://github.com/nbx-liz/LizyML/issues/215)). `export()` records the tuned-param overlay (`best_model_params` / `best_smart_params` / `best_training_params` + score / metric / direction) under a `tuning` block in `metadata.json`, and `Model.load()` restores it into `_tuning_result`. A re-`fit()` after `load()` now reproduces the tuned params instead of silently reverting to config defaults. Additive and back-compatible — non-tuned and pre-#215 artifacts have no `tuning` block and load with `_tuning_result = None`; `format_version` stays `2`. (Restoring the full optuna study for a complete `tune(resume=True)` from a loaded model remains a follow-up.)

### Changed (potentially breaking)

- **Unified the inner-valid (early-stopping) pipeline fit boundary** (H-0085, [#208](https://github.com/nbx-liz/LizyML/issues/208)). `RefitTrainer` now fits the feature pipeline **once on the full dataset** — the same outer-train boundary `CVTrainer` already uses — instead of fitting on the inner-train slice and then refitting a second pipeline on all data. This removes the double fit and aligns `best_iteration` selection with the CV folds. OOF predictions are unaffected (the y-free `NativeFeaturePipeline` never let outer-valid rows into the fit); however, a model's `best_iteration` — and therefore the refit model — can change for configs that use early stopping. Resolves a BLUEPRINT self-contradiction (§6.2 / §10.3.2). `format_version` unchanged.
- **`purge_gap` / `embargo` / `gap` now propagate to the early-stopping (inner-valid) boundary** (H-0085, [#212](https://github.com/nbx-liz/LizyML/issues/212)). For an auto-resolved inner-valid split, `purged_time_series` purges `purge_gap + embargo` rows and `time_series` purges `gap` rows between inner-train and inner-valid, instead of placing them directly adjacent (zero gap). This closes a look-ahead leak that biased `best_iteration` on every fold when the target is constructed from future windows. OOF predictions are unaffected. Because the early-stopping split changes, `best_iteration` — and therefore the trained model — can change for `time_series` / `purged_time_series` configs with a non-zero gap/purge/embargo and early stopping enabled. `format_version` unchanged.

### Changed (potentially breaking)

- **Generated `train.py` now reproduces the model's time/group split** (H-0090, [#228](https://github.com/nbx-liz/LizyML/issues/228)). Following up on #206 (which only warned), the exported retrain script rebuilds the calibration OOF folds from `config.json["split"]` using the model's actual `split.method` — `time_series` / `group_kfold` / `stratified_group_kfold` via sklearn, and `purged_time_series` / `group_time_series` / `blocked_group_kfold` via a numpy port of LizyML's splitters — sorting the data the same way (by `time_col` / `blocks.col`) before splitting. Retraining from the script is now leakage-safe (no shuffle across the temporal/group boundary), verified by a codegen test asserting fold-index equality with LizyML for every method. The calibrator is now fit on covered rows only (uncovered first-period rows have NaN OOF), matching LizyML's cross-fit `C_final`. The #206 `UserWarning` / `train.py` banner is removed. `config.json` gains an additive `split` block (older exports without it fall back to the previous shuffled K-fold); `predict.py` / `model.txt` are unchanged.

### Fixed

- **Bare `ValueError` / `RuntimeError` in user-reachable paths are now unified `LizyMLError`s** ([#214](https://github.com/nbx-liz/LizyML/issues/214)). The NaN-in-covered-OOF guard in `Evaluator` (reachable from `Model.fit()`) now raises `LizyMLError(EVALUATION_FAILED)` with `nan_count` / `nan_indices` context; the calibrators' not-fitted guards (`platt` / `isotonic` / `beta`, reachable via `fit_result.calibrator`) raise `LizyMLError(CALIBRATION_NOT_FITTED)` with a `calibrator` tag; and the LightGBM feval-construction guards raise `LizyMLError(EVALUATION_FAILED` / `CONFIG_INVALID)`. `except LizyMLError` now catches all of them. Two additive `ErrorCode` members (`EVALUATION_FAILED`, `CALIBRATION_NOT_FITTED`) were added. Callers that caught the bare `ValueError` / `RuntimeError` should switch to `LizyMLError`.
- **An explicit `inner_valid` strategy now survives a config round-trip** (H-0086, [#203](https://github.com/nbx-liz/LizyML/issues/203)). `model_dump()` always re-emits the computed `validation_ratio`, which previously flipped the explicitness heuristic on reload so an explicit `inner_valid` (e.g. `time_holdout` / `group_holdout`) was silently replaced by split-derived auto-resolution on every `dump -> reload` and `export -> load -> fit` — leakage-relevant for time/group data. `EarlyStoppingConfig` now emits a round-trip-safe `inner_valid_explicit` marker (popped on re-validation like `validation_ratio`) that preserves the user's explicit choice. Additive: pure-legacy `validation_ratio` input keeps its auto-resolve semantics, and configs dumped before this change fall back to the previous heuristic. No new settable input field.
- **`fit()` and `load()` no longer expose the internal `FitResult` by reference** (H-0086, [#204](https://github.com/nbx-liz/LizyML/issues/204)). `fit()` — the primary access path — now returns a selective deep copy (the same isolation the `fit_result` property already applied under H-0082), and `Model.load()` deep-copies the restored metrics dict. Mutating a returned result can no longer corrupt internal state or contaminate a later `export()`'s `metadata.json`. Trained estimators (`models` / `calibrator` / `pipeline_state`) stay shared by reference as before; the return type is unchanged.
- **Config validation hardening** (H-0085, [#210](https://github.com/nbx-liz/LizyML/issues/210)):
  - **`config_version` string bypass** — a string value (e.g. `"999"`) previously skipped the supported-version gate and was then lax-coerced by pydantic, loading an unsupported version silently. The gate now coerces to `int` before the check, so unsupported versions are rejected as `CONFIG_VERSION_UNSUPPORTED` regardless of input type.
  - **Legacy `embargo_pct` / `gap` truncation** — a fractional legacy value (e.g. `embargo_pct=0.05`) was migrated via `int()` and silently collapsed to `0`, removing the leakage guard. Fractional legacy values are now rejected with `CONFIG_INVALID` and guidance to supply an integer observation count; integer-valued inputs still migrate.
  - **Shuffled `inner_valid` under a time-ordered outer split** — an explicit `inner_valid.method="holdout"` (shuffled) combined with a `time_series` / `purged_time_series` outer split now emits a `UserWarning` (the temporally-leaked early-stopping split is otherwise silent). Behavior is unchanged — the explicit choice is still honored.
- **Exported `predict.py` now matches `Model.predict()` on unseen categories** ([#205](https://github.com/nbx-liz/LizyML/issues/205)). The runtime `CategoricalEncoder` defaults to `unseen_policy="mode"` (unseen values → most frequent training category), but the exported `predict.py` mapped unseen categories to NaN and the artifact conversion dropped `unseen_policy` / `modes` — a silent prediction divergence in production. `pipeline_state.json` now carries `unseen_policy` and a per-column `unseen_codes` (the training mode's integer code), and `predict.py` applies the policy. This also fixes a latent crash: `predict.py` now feeds LightGBM a numpy array (matching features positionally) instead of a DataFrame, so a model with any categorical feature no longer raises `train and valid dataset categorical_feature do not match` — previously untested because the real-subprocess equivalence data had no categorical column.
- **`export_code()` warns when the generated `train.py` cannot reproduce the model's split** ([#206](https://github.com/nbx-liz/LizyML/issues/206)). For `time_series` / `purged_time_series` / `group_kfold` / `stratified_group_kfold` / `group_time_series` / `blocked_group_kfold` models, the generated `train.py` retrains and calibrates with **shuffled** random K-fold CV — silently leaking across the temporal/group boundary on retrain. `export_code()` now emits a `UserWarning` and injects a banner into `train.py` documenting the limitation (the exported `model.txt` / `predict.py` are unaffected — only re-training from the script is). Reproducing the time/group split in the generated retrain is tracked as follow-up work.
- **A NaN in a numeric / regression target is now rejected** (H-0085, [#207](https://github.com/nbx-liz/LizyML/issues/207)). Previously the `Model.fit` contract was undefined for a NaN numeric target (only string classification targets were validated), so it was silently accepted and could corrupt training. It now raises `LizyMLError(DATA_SCHEMA_INVALID)` with a `nan_count` context, symmetric with the existing string-target check.
- **Generated `requirements.txt` now pins `scipy` only when the model uses beta calibration** ([#218](https://github.com/nbx-liz/LizyML/issues/218)). `scipy` is imported by the generated `train.py` solely inside `_fit_beta` (the predict-time beta application is pure numpy), so a non-beta export previously over-pinned an unused dependency, contradicting the README note that `scipy` is needed only "when the model uses beta calibration". `render_requirements_txt()` now emits `scipy` conditionally on `calibration_method == "beta"`. Generated `predict.py` / `model.txt` are unaffected.

### Internal

- **`tune()` orchestration extracted into a writer-exempt mixin** (H-0091, [#237](https://github.com/nbx-liz/LizyML/issues/237)). The ~430-line tuning orchestration (`tune` + `_validate_tune_inputs` / `_resolve_search_space` / `_maybe_expand_boundary` / `_build_tune_objective` / `_run_tune_round` / `_assemble_tuning_result` / `_get_tuning_state`) moved from `core/model.py` to a new `core/_model_tuning.py` (`ModelTuningMixin`), bringing the facade from 1257 to **789 lines** (< the 800 guidance). Resolves the H-0077 conflict deferred from #209: the read-only-mixin invariant applies only to the *diagnostic* mixins (plots/tables/persistence, enforced by the `_MIXIN_FILES` guard); `ModelTuningMixin` is a *writer* that runs during the mutating `tune()` lifecycle and is deliberately outside that guard. `_DEFAULT_METRICS` moved to the shared `core/_model_metrics.py`. Pure refactor — no public-API / `FitResult` / `format_version` change; the full tuning + retune suite is unchanged.
- **Fail-closed leakage tests** (H-0085, [#207](https://github.com/nbx-liz/LizyML/issues/207)) — replaced a tautological OOF leakage assertion with a trap that records each fold estimator's training rows and asserts disjointness from its validation rows; added traps for per-fold calibration boundaries (calibrator fit on the train slice, not the scored valid rows) and inner-index containment (relative to each outer train fold).
- **Plot optional-dependency guard de-duplicated** ([#218](https://github.com/nbx-liz/LizyML/issues/218)). The per-module `_require_plotly` / `_check_plotly` guards (two names, three message strings) are replaced by a single `lizyml/plots/_deps.py::require_plotly(...)`, now applied across **all** plot modules (`learning_curve` / `oof_distribution` / `classification` / `residuals` previously kept an inline `if _plotly is None` guard). Same `OPTIONAL_DEP_MISSING` behavior. The near-duplicate `_collect_is_data` (classification) / `_build_is_data` (residuals) IF-data collectors are hoisted into a single `lizyml/plots/_helpers.py::collect_is_data(...)`.
- **`fit()` after `tune()` now logs an optimistic-bias warning** ([#218](https://github.com/nbx-liz/LizyML/issues/218)). A `fit()` following `tune()` reuses the identical deterministic CV splits used to select the params, so its reported OOF metrics are optimistically biased (documented user-side policy, BLUEPRINT §11.6, previously unenforced at runtime). The facade now emits one `event='fit.post_tune'` warning per such fit. Log-only; no contract change.
- **Test hygiene — white-box regression test made observable** ([#218](https://github.com/nbx-liz/LizyML/issues/218)). The target-leakage NaN-order regression test no longer patches `np.allclose` to inspect internal call arguments; it asserts the observable return value instead. Stale per-file coverage-delta anchors (`# N. module (X% -> Y%)`) in `test_edge_cases.py` were replaced with plain module headers. Broader redistribution of the date-batched bugfix files into per-module test directories remains tracked in #218.
- **Facade slimming — extracted accumulated logic out of `core/model.py`** ([#209](https://github.com/nbx-liz/LizyML/issues/209)). Round-summary assembly and per-trial round renumbering moved to `lizyml/tuning/rounds.py` (`assemble_round_result`); split-driven data ordering/extraction moved to `lizyml/data/dataframe_builder.py` (`prepare_for_split` / `sort_components`). `core/model.py` dropped from 1355 to 1244 lines. Pure refactor — no behavior change, no public-API/`format_version` change. Relocating the ~471-line `tune()` orchestration into a mixin is tracked as a follow-up (it needs an invariant decision vs the H-0077 read-only-mixin rule).
- **Generated `test_equivalence.py` now imports `predict.py`** ([#217](https://github.com/nbx-liz/LizyML/issues/217)) — the codegen equivalence checker previously inlined a second copy of the transform / calibration logic that had already diverged from `predict.py` (e.g. missing column-drift validation), so it could pass while validating a different code path than users run. It now calls `predict.predict()` directly, and a template guard test asserts no second prediction implementation is emitted.

## [0.16.1] - 2026-06-30

### Fixed

- **Generated `train.py` / `predict.py` / `test_equivalence.py` open JSON artifacts as UTF-8** ([#192](https://github.com/nbx-liz/LizyML/issues/192)) — every `open()` in the exported scripts now pins `encoding="utf-8"`. A Windows (`cp1252`) or `C`-locale end-user running the generated scripts over data with a non-ASCII categorical value previously hit a `UnicodeEncodeError` / `UnicodeDecodeError` when writing/reading `pipeline_state.json`. (Completes [#180](https://github.com/nbx-liz/LizyML/issues/180), which fixed only the LizyML-side codegen writes.)

## [0.16.0] - 2026-06-01

Quality-audit remediation release: resolves the v0.15.0 comprehensive audit
(issues [#167](https://github.com/nbx-liz/LizyML/issues/167)–[#180](https://github.com/nbx-liz/LizyML/issues/180), all except the v1.0 deprecation-removal tracker #148).

### Changed (potentially breaking)

- **`training.seed` now propagates to the outer splitter and the isotonic calibrator** (H-0080, [#169](https://github.com/nbx-liz/LizyML/issues/169)). `split.random_state` defaults to a sentinel `None` meaning "inherit `training.seed`", and the loader no longer hard-codes `42`. For configs that set `training.seed` to a non-`42` value **without** an explicit `split.random_state`, CV fold composition — and therefore OOF predictions, metrics, and saved split indices — now reflects `training.seed` (previously folds were silently fixed at `42`). Explicit `split.random_state` is still honored and unchanged; all-default configs are unaffected (the effective seed stays `42`).

### Added

- **Artifact integrity binding (SHA-256)** (H-0083, [#179](https://github.com/nbx-liz/LizyML/issues/179)). `export()` records the SHA-256 of each `.pkl` (`fit_result` / `refit_model` / `analysis_context`) in `metadata.json` under a `checksums` field; `Model.load()` verifies the digest before `joblib.load` and raises `DESERIALIZATION_FAILED` on a mismatch, detecting tampering or corruption. Additive and back-compatible — artifacts without the field still load and `format_version` stays `2`. (Does not make pickle safe against a trusted-but-malicious producer; the trusted-source contract is unchanged.)

### Fixed

- **multiclass OvR metrics (AUC / AUCPR / Brier) no longer fail on a class-missing CV fold** ([#167](https://github.com/nbx-liz/LizyML/issues/167)) — they now macro-average only over the classes present in `y_true` instead of raising an unwrapped `ValueError` / silently degrading.
- **cross-fit calibration tolerates a single-class training fold** ([#168](https://github.com/nbx-liz/LizyML/issues/168)) — it falls back gracefully instead of raising an unwrapped `ValueError`.
- **`evaluate(None)` and the `fit_result` property return independent copies** (H-0082, [#174](https://github.com/nbx-liz/LizyML/issues/174)) — they no longer hand out live internal references, so mutating a returned metrics dict / `FitResult` can no longer corrupt internal state or contaminate a later `export()`. Trained estimators reachable via `fit_result` (`models` / `calibrator` / `pipeline_state`) are shared by reference (read-only by convention) to preserve LightGBM Booster fidelity.
- **`export_code()` writes generated files as UTF-8** ([#180](https://github.com/nbx-liz/LizyML/issues/180)) — fixes a `UnicodeEncodeError` when exporting on Windows, where the default `cp1252` codec could not encode non-ASCII template characters.

### Internal

- **Facade `predict()` extracted** ([#172](https://github.com/nbx-liz/LizyML/issues/172)) — estimator/calibration/SHAP branching moved to `core/_model_predict.py`; `Model.predict()` is now assembly-only.
- **`FitState` / `TuningState` moved out of Layer-0** (H-0084, [#171](https://github.com/nbx-liz/LizyML/issues/171)) — relocated from `core/types/` to facade-adjacent `core/_model_state.py`, restoring the Layer-0 "dependency-free" invariant (the sole DAG back-edge removed). Internal types; no public-API change.
- **Forward-compat CI lane + OS portability matrix** ([#180](https://github.com/nbx-liz/LizyML/issues/180)) — a non-blocking latest-deps lane (`uv sync --upgrade`) surfaces upstream breakage early, and an ubuntu/windows/macos smoke matrix catches path/newline portability issues. The no-upper-bound dependency policy is documented in CONTRIBUTING and BLUEPRINT §18.2.
- **Branch coverage enabled** ([#173](https://github.com/nbx-liz/LizyML/issues/173)) — `branch = true`; `--cov-fail-under` re-baselined to a branch-inclusive `96` (measured ~97%).
- **Forward-looking test hardening** ([#178](https://github.com/nbx-liz/LizyML/issues/178)) — codegen real-subprocess equivalence, a feature-pipeline leakage trap, reproducibility bit-equality + seed-sensitivity, README-block execution, inner-valid ratio guards across all strategies, and notebook coverage. Executing every tutorial in CI surfaced two previously-unreferenced, broken notebooks — the `calibration` and `SHAP` tutorials now run end-to-end (fixed outdated config/result-access against the current API); notebook execution also skips gracefully on a remote-dataset network outage instead of failing the release gate.
- **Documentation reconciliation** ([#170](https://github.com/nbx-liz/LizyML/issues/170), [#175](https://github.com/nbx-liz/LizyML/issues/175), [#176](https://github.com/nbx-liz/LizyML/issues/176), [#177](https://github.com/nbx-liz/LizyML/issues/177)) — corrected the FAQ custom-objective example, `api.md` `tune()` storage/study_name, `migration.md`, several docstrings, documented `oof_coverage`, scoped the bit-identical reproducibility guarantee to a fixed `(num_threads, CPU)` environment, and corrected the erroneous `simulate` CHANGELOG entry.

## [0.15.0] - 2026-05-10

### Changed (potentially breaking)

- **`LGBMConfig.params["objective"]` is now respected when task-compatible** (H-0079 Phase 1, [#159](https://github.com/nbx-liz/LizyML/issues/159)) — pre-0.15 `LGBMAdapter._build_params()` silently stripped any user/Optuna-supplied `objective` and force-set `_TASK_OBJECTIVE[task]`, so `default_space("regression")` trials sampling `"fair"` actually trained with `"huber"`. From this release: same-task values flow through to `lgb.train` (e.g. `objective="fair"` for regression now actually uses Fair loss); cross-task values raise `LizyMLError(CONFIG_INVALID)` instead of being silently demoted. Users who relied on the silent strip to suppress accidental cross-task injection see no behaviour change at the contract level (still rejected), but **same-task non-default objectives may produce different metrics than pre-0.15 runs**. Re-running tune over `default_space` may yield a different `best_params` because `"fair"` is now genuinely evaluated.
- **`LGBMAdapter._build_params()` enforces an objective invariant assertion** (H-0079 L5) — at the end of `_build_params()`, an `assert` validates that any user-supplied `objective` survives the build. Active in dev / test / CI; suppressed under `python -O`. Fail-fast guard against future regressions to the silent-strip pattern.

### Added

- **`TASK_COMPATIBLE_OBJECTIVES` whitelist in `lizyml.estimators.lgbm.defaults`** (H-0079 Phase 1) — public mapping `dict[str, frozenset[str]]` enumerating the canonical LightGBM objective names valid per task (regression: 9, binary: 3, multiclass: 2). Used by `_build_params()` for cross-task validation and exposed for downstream integrations until the Provider-level API ships in Phase 2.
- **`EstimatorProvider.objective_choices(task) -> tuple[str, ...]`** (H-0079 Phase 2, [#159](https://github.com/nbx-liz/LizyML/issues/159)) — new Protocol method returning canonical objective names valid for *task* in deterministic order. `LGBMProvider.objective_choices(task)` ships ordered tuples (regression: 9, binary: 3, multiclass: 2) sourced from the same whitelist as `TASK_COMPATIBLE_OBJECTIVES`. Drift between the two surfaces is caught by a load-time invariant. Used by `default_space()` and downstream UIs (LizyStudio) so the canonical list lives in one place.
- **`EstimatorProvider.metric_choices(task) -> dict[Literal["native", "feval"], tuple[str, ...]]`** (H-0079 Phase 2, [#159](https://github.com/nbx-liz/LizyML/issues/159)) — new Protocol method returning per-task valid metrics split by source. `"native"` lists LightGBM-evaluated metrics composed straight into `params["metric"]`; `"feval"` lists LizyML custom metrics wired as feval callables. Canonical names only (aliases like `l1` / `l2` / `mse` are still accepted at config-input time but not surfaced).
- **`MetricChoices` type alias in `lizyml.estimators.provider`** (H-0079 Phase 2) — `dict[Literal["native", "feval"], tuple[str, ...]]`. Forward-compatible: future estimators may add new keys (e.g. `"sklearn"` for scikit-learn-backed metrics) without breaking existing consumers.
- **`default_space(task, provider=None)` accepts an optional `EstimatorProvider`** (H-0079 Phase 2) — when supplied, the `objective` `CategoricalDim` is built from `provider.objective_choices(task)` so default-space and user-supplied provider stay aligned. Existing call sites unchanged (provider defaults to `None` → conservative tune-safe subset).

### Fixed

- **`metric_bridge._LGBM_NATIVE_METRICS["multiclass"]` incorrectly listed `auc`** (H-0079 Phase 3, surfaced by L4 drift test) — LightGBM 4.x raises `LightGBMError("Multiclass objective and metrics don't match")` when `auc` reaches multiclass `params["metric"]`. The whitelist accepted the name pre-validation, so users got a cryptic LightGBM-side error instead of a clear LizyML rejection. The whitelist now omits `auc` for multiclass; users requesting AUC on multiclass should use `Model.evaluate(metrics=["auc"])` (sklearn OvR, computed Python-side post-fit) or `auc_mu` for fit-time evaluation.

### Internal

- **`_OBJECTIVE_CHOICES` retired** (H-0079 Phase 3) — replaced by a conservative `_DEFAULT_TUNE_OBJECTIVES` table in `lizyml/estimators/lgbm/defaults.py` whose values intentionally exclude `gamma` / `poisson` / `tweedie` / `mape` (target-distribution-restricted). The full canonical set is exposed via `LGBMProvider().objective_choices(task)` for downstream UIs and explicit user-supplied search spaces.
- **`_LGBM_OBJECTIVE_CHOICES` self-validates against `TASK_COMPATIBLE_OBJECTIVES`** at module load time (H-0079 Phase 2/3) so the two sources of truth cannot drift.
- **L4 MetricRegistry coverage drift test** (`tests/test_estimators/test_metric_choices_registry_coverage.py`, H-0079 Phase 3) — every fit-time-reachable metric in `MetricRegistry._TASK_METRICS` is now asserted to appear in `LGBMProvider.metric_choices()` after alias translation. Caught the multiclass `auc` omission above.
- **`_validate_metric_consistency()` load-time guard** (H-0079 follow-up, [#164](https://github.com/nbx-liz/LizyML/pull/164)) — parallel to `_validate_objective_consistency()`. Asserts at module load that every name surfaced via `_LGBM_NATIVE_METRIC_CHOICES` / `_LGBM_FEVAL_METRIC_CHOICES` is reachable via `metric_bridge` whitelists. Drift would offer a metric to a downstream UI that the library would later reject; fail-fast prevents that.
- **H-0079 follow-up coverage tests** (`tests/test_estimators/test_h0079_followup.py`, [#164](https://github.com/nbx-liz/LizyML/pull/164)) — 11 tests pinning previously-untested integration boundaries: codegen export with non-default objective (3), save/load round-trip with non-default objective (2), `_check_objective_compatible` edge inputs (4), and Platt calibration on top of binary `cross_entropy` objective (2).
- **`LGBMProvider.build_export_params` docstring** (H-0079 follow-up) gains a `Note:` block documenting the intentional same-package private call into `LGBMAdapter._build_params()` so future refactors update both call sites together.

## [0.14.0] - 2026-05-10

### Added

- **`EstimatorProvider.parameter_bounds(task)`** (H-0078, [#152](https://github.com/nbx-liz/LizyML/issues/152)) — new Protocol method returning per-parameter meaningful bounds (`{"min": ..., "max": ...}`) for boundary expansion. `LGBMProvider.parameter_bounds(task)` ships a static map for 15 LightGBM parameters (e.g. `learning_rate ∈ [1e-8, 1.0]`, `feature_fraction ∈ [1e-3, 1.0]`, `validation_ratio ∈ [0.05, 0.5]`, `max_depth ∈ [-1, 30]`). Used by `Model.tune` and downstream UIs (LizyStudio) to constrain user input. Third-party providers may return `{}` for unbounded behaviour.
- **`SearchDim.min_allowed` / `max_allowed`** (H-0078) — optional bounds on `FloatDim` / `IntDim` (default `None`). Boundary expansion clamps to these limits when set.
- **`BoundaryDimStatus.clamped_to_bound: bool`** (H-0078) — flags dims whose expansion hit the parameter-meaningful bound, so downstream UIs can badge "max reached" dims. Defaults `False`.
- **`attach_bounds(dims, bounds)` helper in `lizyml.tuning.search_space`** (H-0078) — injects `min_allowed` / `max_allowed` onto matching dims by name. Called from `Model._resolve_search_space` so default-space and user-supplied dims both pick up provider bounds automatically.

### Changed

- **`parse_space()` rejects degenerate / inverted ranges and log-with-non-positive-low** (H-0078, [#152](https://github.com/nbx-liz/LizyML/issues/152)) — `low >= high` and `log=True ∧ low <= 0` now raise `LizyMLError(CONFIG_INVALID)` at parse time instead of letting Optuna raise a generic error mid-trial. Strictly better failure mode (earlier and clearer).
- **`expand_dims` propagates `min_allowed` / `max_allowed`** (H-0078) — re-tune over multiple rounds preserves provider-supplied bounds, preventing the original `learning_rate` drift (`0.1 → 0.3 → 0.9 → 2.7`) reported in #152. 5- and 10-round regression tests guard the contract.

### Internal

- **`_expand_range` is bounds-aware** (H-0078) — keyword-only `min_allowed` / `max_allowed` arguments + 3-tuple return `(low, high, clamped)`. Internal signature change; only `detect_boundary` is a caller.

## [0.13.0] - 2026-05-10

### Added

- **`EstimatorProvider.build_export_params()`** (H-0073, [#109](https://github.com/nbx-liz/LizyML/issues/109), [#126](https://github.com/nbx-liz/LizyML/issues/126)) — codegen-relevant booster params and feval metadata are now retrieved through the `EstimatorProvider` Protocol, so `Model.export_code()` is fully estimator-agnostic. Adding a new estimator no longer requires editing `lizyml/core/_model_persistence.py`. The new method also unifies `BlockedGroupKFold` `n_splits` resolution between persistence and factories.
- **`FitState` / `TuningState` frozen dataclasses + `Model._get_fit_state()` / `_get_tuning_state()`** (H-0074 Phase 1 + H-0077 Phase 2, [#112](https://github.com/nbx-liz/LizyML/issues/112)) — `ModelPlotsMixin` / `ModelTablesMixin` / `ModelPersistenceMixin` now read state exclusively through these snapshots. Direct `self._<private>` access is forbidden inside Mixin bodies and enforced by a static guard test (`tests/test_core/test_mixin_state_isolation.py`). Mixins become unit-testable with synthetic state. Public API unchanged.
- **`docs/DEPRECATIONS.md` central deprecation registry** (H-0076, [#120](https://github.com/nbx-liz/LizyML/issues/120), [#121](https://github.com/nbx-liz/LizyML/issues/121)) — single source of truth for every deprecated public surface and its removal target version. Every `DeprecationWarning` LizyML raises now contains "Will be removed in vX.Y." (currently "v1.0"); `tests/test_core/test_deprecation_registry.py` enforces this contract in CI.

### Changed

- **`TaskType` Literal centralised + propagated to all dispatch sites** (H-0075, [#122](https://github.com/nbx-liz/LizyML/issues/122)) — `lizyml/core/types/task.py` exposes `TaskType = Literal["regression", "binary", "multiclass"]`. Every branch on task now uses an exhaustive dispatch table, eliminating string-comparison divergence between modules. Public API unchanged; internal type-safety only.
- **`DeprecationWarning` messages now state the removal target version** (H-0076) — users see "Will be removed in v1.0." in every deprecation message so migration deadlines are explicit.
- **Inner-valid membership checks vectorised with numpy** (H-0065 follow-up, [#135](https://github.com/nbx-liz/LizyML/issues/135)) — measurable speedup on large CV folds; behaviour unchanged.
- **`Model.tune()` decomposed into 5 testable helpers** (H-0040 follow-up, [#114](https://github.com/nbx-liz/LizyML/issues/114)) — orchestrator + per-step helpers, no behaviour change.
- **`LizyMLError.context` enriched at 23 sites** ([#118](https://github.com/nbx-liz/LizyML/issues/118)) — fold index / config path / method name now consistently carried; regression guard added.
- **`storage` parameter type tightened to `str | BaseStorage | None`** ([#136](https://github.com/nbx-liz/LizyML/issues/136)) — was `Any`; aligns with H-0072 docstring.
- **Plot theme deduplicated via `apply_default_layout`** ([#134](https://github.com/nbx-liz/LizyML/issues/134)) — `lizyml/plots/_theme.py` is now the single source for default layout settings shared across every plot module.
- **`StratifiedTimeHoldoutInnerValid` tail-holdout fallback inlined** ([#133](https://github.com/nbx-liz/LizyML/issues/133)) — readability improvement, behaviour unchanged.
- **`TargetEncoder` lexicographic class ordering documented with example** ([#132](https://github.com/nbx-liz/LizyML/issues/132)).

### Fixed

- **Tuning progress callback warning now includes exception type and message** ([#128](https://github.com/nbx-liz/LizyML/issues/128)) — debugging callback failures no longer requires re-running with logging tweaks.
- **`FloatDim` linear lower expansion clamped at zero** ([#129](https://github.com/nbx-liz/LizyML/issues/129)) — boundary-detection re-tune (H-0068) no longer drives lower bounds below zero on naturally non-negative parameters.
- **Legacy top-level `validation_ratio` input emits `DeprecationWarning`** ([#130](https://github.com/nbx-liz/LizyML/issues/130)) — previously a YAML with only `early_stopping.validation_ratio` (and no `inner_valid:` block) was silent. Now the deprecation contract is enforced on input, not just output.
- **Unhandled `SplitConfig` variants raise `LizyMLError(CONFIG_INVALID)`** ([#131](https://github.com/nbx-liz/LizyML/issues/131)) — previously a silent fallback could mask schema regressions.
- **Code-review HIGH issues + `#124` test gap closed** ([#141](https://github.com/nbx-liz/LizyML/issues/141)) — Sprint 1+2 follow-up batch.
- **MEDIUM / LOW code-review batch** ([#142](https://github.com/nbx-liz/LizyML/issues/142)) — accumulated cleanup landed in one PR.

### Internal

- **`TrainComponents` rebuild path extracted to `_sort_and_rebuild_components()`** ([#137](https://github.com/nbx-liz/LizyML/issues/137)) — refactor only.
- **Mixin source files contain zero direct `self._<private>` access** (H-0077 Phase 2, enforced by `tests/test_core/test_mixin_state_isolation.py`).

## [0.12.0] - 2026-05-06

### Added

- **Resumable tuning via Optuna persistent storage** (H-0072, [#105](https://github.com/nbx-liz/LizyML/issues/105)) — `Tuner` and `Model.tune()` now accept `storage` (Optuna URL such as `sqlite:///path/to.db` or a `BaseStorage` instance) and `study_name`. When set, trial state is persisted to disk after each trial completes; re-invoking `Model.tune(storage=..., study_name=...)` with the same identifiers re-attaches via `load_if_exists=True` so completed trials are not re-run. `storage=None` (default) preserves the in-memory behavior with no disk I/O. Designed for long-running tune jobs that must survive process kill, server restart, or network outage. No new dependencies (uses Optuna's built-in storage backends).

## [0.11.0] - 2026-05-05

### Added

- **sMAPE / WAPE — zero-tolerant percentage-style regression metrics** (H-0071, [#101](https://github.com/nbx-liz/LizyML/issues/101)) — `lizyml.metrics.SMAPE` and `lizyml.metrics.WAPE` are now available for `task=regression` and registered in `MetricRegistry` under `"smape"` / `"wape"`. Both close the gap left by MAPE on datasets where `y_true` may be `0` (sales / demand / count regressions). Wired into the LightGBM metric bridge so `params={"metric": ["smape", "wape"]}` produces feval-driven entries in `eval_history` / learning curves, and into the codegen exporter so `Model.export_code()` reproduces the same values offline. Authoritative formulas and edge-case conventions are documented in [`docs/config-reference.md` § Metric formula reference](docs/config-reference.md#metric-formula-reference).
- **Metric formula reference** — `docs/config-reference.md` now documents authoritative formulas, ranges, and edge-case conventions for every regression and classification metric LizyML ships, plus a MAPE / sMAPE / WAPE selection guide.

## [0.10.0] - 2026-05-04

### Added

- **Auto-encode non-numeric classification targets** (H-0070, [#98](https://github.com/nbx-liz/LizyML/issues/98)) — `task ∈ {binary, multiclass}` now accepts non-numeric `y` (object / `pd.StringDtype` / category / bool). LizyML applies a `TargetEncoder` automatically and `Model.predict()` returns predictions in the **original label dtype** (e.g. `"Adelie"` instead of `2`). The new `FitResult.target_encoder` carries `classes_` so consumers (incl. `export_code()`-generated `train.py` / `predict.py`) can map int codes back to the original labels. Calibration / tuning paths work transparently.
- **New error codes**: `TARGET_NOT_NUMERIC`, `TARGET_UNSEEN_LABEL`.

### Changed

- **`task=regression` × non-numeric `y` now raises `TARGET_NOT_NUMERIC` before model training starts** (H-0070) — previously fit failed with an unclear error from the LightGBM layer.
- **Codegen `predict.py` output dtype**: when the original target was non-numeric, generated predictions now decode int codes back to the original labels via a `target_encoder.classes` array baked into `config.json`.
- **Persistence `FORMAT_VERSION` bumped to 2** (H-0070) — `Model.load()` accepts both `format_version=1` (old) and `2` (current). v1 artifacts are migrated in-memory by injecting a no-op `TargetEncoder`, so existing saved models continue to load without user action.

## [0.9.1] - 2026-05-02

### Fixed

- **`Model.load()` fails for non-holdout `inner_valid`** (H-0069, [#95](https://github.com/nbx-liz/LizyML/issues/95)) — Saving a model fit with `inner_valid.method ∈ {group_holdout, time_holdout}` produced an artifact that could not be re-loaded (`CONFIG_INVALID`). Root cause: `validation_ratio` and `inner_valid.ratio` were two mutable fields whose only synchronization was a one-way validator branch that ignored `group_holdout` / `time_holdout`. `model_dump()` always emitted both keys, so the round-trip silently broke.

### Changed

- **`EarlyStoppingConfig.validation_ratio` is now a read-only computed field** (H-0069) — `validation_ratio` mirrors `inner_valid.ratio` automatically, eliminating the dual-write inconsistency at its source. Existing YAML inputs (`validation_ratio: 0.1` only, or `inner_valid: {...}` only) are fully backward compatible. Existing `model.lizyml` artifacts load without migration. Side effect: codegen `export_code()` now uses the correct holdout fraction when `inner_valid.ratio` differs from the default 0.1 (previously a silent ratio mismatch).

## [0.9.0] - 2026-04-12

### Added

- **Re-tune: Study Resume + Boundary Expansion** (H-0068)
  - `Model.tune(resume=True)` resumes from the previous Optuna Study with additional trials; TPE sampler reuses knowledge from prior trials and previous best params are enqueued as a warm-start trial
  - Automatic boundary detection identifies dimensions where best params are near the search space edge
  - Asymmetric space expansion extends promising directions only (linear: 2× range, log: 3× in log space)
  - `TuningResult.rounds` tracks per-round history (`RoundSummary` with scores, expanded dims, space snapshots)
  - `TuningResult.boundary_report` provides dimension-by-dimension boundary analysis (`BoundaryReport` / `BoundaryDimStatus`)
  - `Model.boundary_table()` returns boundary detection results as a DataFrame
  - `TuneProgressInfo` gains `round`, `cumulative_trials`, `expanded_dims` for real-time progress monitoring
  - `TrialResult.round` indicates which re-tune round each trial belongs to
  - `tuning_table()` includes `round` and `state` columns
  - `plot_tuning_history()` shows round boundary separators with expanded dimension annotations
  - New public types exported from `lizyml`: `BoundaryReport`, `BoundaryDimStatus`, `RoundSummary`
  - Fully backward compatible: `tune()` with no new parameters behaves identically to previous versions

## [0.8.1] - 2026-04-11

### Fixed

- **ECE formula corrected** (H-0067) — ECE per-bin accuracy now uses `mean(y_true)` (fraction of positives) instead of binarized-prediction accuracy. The old formula systematically overestimated ECE for well-calibrated models. Same fix applied to codegen templates.
- **Confusion matrix NaN exclusion** (H-0067) — `confusion_matrix_table()` now applies `compute_oof_valid_mask()` to exclude structurally uncovered rows (e.g., TimeSeriesCV first period) from the OOS matrix. Previously, NaN predictions were silently treated as class 0.
- **Leakage validator eval order** (H-0067) — `validate_no_target_leakage()` now checks NaN positions (`isna().equals()`) before `np.allclose()`, preventing a silent `ValueError` swallow when columns have NaN at different positions.
- **Isotonic calibrator log suppression** (H-0067) — Changed `lgbm.log_evaluation(period=0)` to `period=-1` for well-defined behavior in LightGBM 4.x.
- **RefitTrainer pipeline leakage boundary** (H-0067) — Pipeline is now fitted on inner-train rows only (consistent with CVTrainer). A second pipeline is fitted on all data for the final `pipeline_state` used at inference. `categorical_features` sourced from the full-data pipeline.
- **Cross-fit calibration NaN guard** (H-0067) — `cross_fit_calibrate()` now guards against NaN in validation indices. Finite rows go to `cal.predict()`, NaN rows fall back to uncalibrated OOF predictions.
- **Calibrated metrics include oof_per_fold** (H-0067) — `metrics["calibrated"]` now includes `oof_per_fold` in addition to `oof`. IF metrics remain excluded (leakage risk).
- **Inner validation empty train guard** (H-0067) — `HoldoutInnerValid` and `TimeHoldoutInnerValid` now raise `ValueError` when `n_valid >= n_samples` instead of producing an empty training set.

## [0.8.0] - 2026-04-03

### Added

- **Codegen feval metric support** (H-0066) — `export_code()` now preserves feval metrics (f1, brier, ece, precision_at_k, accuracy, rmsle, r2) in generated code. Previously, feval metrics were silently dropped during code generation, causing `metric="None"` in config.json and incorrect early stopping behavior.
  - `config.json` gains a `feval_metrics` field with metric metadata (name, params, greater_is_better, needs_proba)
  - `train.py` template includes pure numpy/sklearn feval implementations and a `build_feval_from_config()` factory
  - Backward compatible: empty `feval_metrics` produces identical output to previous versions
- **New estimator implementation guide** — `docs/add-estimator-guide.md` documents all requirements for adding non-LightGBM estimators: adapter, provider, config, metric bridge, codegen, and test checklist

## [0.7.3] - 2026-04-02

### Fixed

- **Tune → Fit exact identity** — Unified tune objective and fit code paths so both go through `_build_train_components(training_overrides=...)`. Previously, the tune objective rebuilt the estimator factory with pre-smart-resolution params (`merged_model`) when `early_stopping_rounds` was in the search space, causing `num_leaves` and `scale_pos_weight` to be missing. Tune and fit now produce bit-for-bit identical OOF scores.

## [0.7.2] - 2026-04-02

### Fixed

- **Tune → Fit parameter identity** (#76) — `default_fixed_params()` was leaking `auto_num_leaves` (a smart param) into model params during tuning. Additionally, `best_training_params` (`early_stopping_rounds`, `validation_ratio`) from tuning were not applied during subsequent `fit()`. Both issues caused score divergence between tune best trial and fit OOF. After fix, tune and fit produce identical model params and near-identical OOF scores (within LightGBM floating-point tolerance).

## [0.7.1] - 2026-04-02

### Fixed

- **Categorical search space validation** — `parse_space()` now rejects non-scalar choices (e.g. nested lists from YAML `- [auc, binary_logloss]`) with a clear `CONFIG_INVALID` error and a hint for the correct YAML format. Previously, such values passed through to Optuna's `suggest_categorical()` causing repeated warnings during tuning.

## [0.7.0] - 2026-03-28

### Added

- **Parameterised MetricEntry** (H-0065) — `precision_at_k` `k` parameter is now user-configurable via dict form in both `evaluation.metrics` and `model.lgbm.params.metric`
  - `metrics: ["auc", {precision_at_k: {k: 20}}]` sets top-K% cutoff
  - Evaluation and Model Params support independent `k` values
  - `params_summary()` displays feval metric parameters (e.g. `precision_at_k (k=20)`)
  - Learning curve subplot titles show parameterised metric names
  - Plain string `"precision_at_k"` continues to use default `k=10` (backward compatible)
  - Invalid metric parameters now raise `LizyMLError(CONFIG_INVALID)` instead of raw `ValueError`

## [0.6.1] - 2026-03-28

### Fixed

- **`r2` metric with early stopping** — `r2` was listed as a LightGBM native metric but is not implemented in LightGBM 4.6.0 (only in unreleased master). Passing `metric: "r2"` silently produced empty eval results, breaking early stopping. Moved `r2` from native whitelist to feval (custom function) so it works correctly with early stopping and learning curves.

## [0.6.0] - 2026-03-28

### Added

- **Metric bridge** (`metric_bridge.py`) — unified metric handling for LightGBM training (H-0064, #57, #58, #59)
  - LizyML metric names auto-translate to LightGBM equivalents (`logloss` → `binary_logloss`, `auc_pr` → `average_precision`)
  - Per-task whitelist validation before `lgb.train()` with clear error messages
  - Custom feval support for LizyML-only metrics: `rmsle`, `f1`, `brier`, `ece`, `precision_at_k`, `accuracy`
  - Native + feval metrics can be mixed (e.g. `params={"metric": ["auc", "f1"]}`)
- 64 new tests: metric mapping, whitelist validation, feval numerical correctness, behavioral training tests
- `docs/config-reference.md`: training metric reference, metric details table, two-system explanation

### Changed

- `_build_params()` now returns `(params, num_boost_round, feval_list)` — 3-element tuple
- `fit()` passes feval callables to `lgb.train(feval=...)` when custom metrics are specified
- Invalid metric names are now rejected at `_build_params()` time (pre-validation) instead of relying on LightGBM post-hoc detection

## [0.5.0] - 2026-03-28

### Added

- `LGBMConfig.params.metric` — user-specified LightGBM evaluation metric override with task-default fallback (H-0061, #50, #51)
- `plot_learning_curve(*, metrics=None)` — filter displayed subplots by metric name (H-0062, #52)
- `Model.plot_learning_curve(*, metrics=None)` — pass-through for metrics filter
- `params_summary()` now includes `metric` in output rows
- Silent invalid metric detection: `UserWarning` when user metric produces no eval results
- 70 new tests: metric override, learning curve filter, Config propagation + behavioral effect (H-0063)

### Fixed

- Variable shadowing bug in `plot_learning_curve()` — loop variable `metrics` overwrote the function parameter (pre-existing, exposed by H-0062)
- Empty string metric (`[""]`) now correctly falls back to task default

### Changed

- `_build_params()` no longer strips user-specified `metric` from params dict
- Error handling split: `LightGBMError` (metric keyword) and `ValueError` (eval metric) caught separately for precise diagnostics

### Removed

- Duplicate `_FIXED_METRIC` dict in `defaults.py` — consolidated into `_TASK_METRIC`

## [0.4.2] - 2026-03-21

### Added

- `CONTRIBUTING.md` — development workflow, quality gates, and spec-first process
- `SECURITY.md` — vulnerability reporting policy
- `CODE_OF_CONDUCT.md` — Contributor Covenant v2.1
- `Makefile` — unified development commands (`make ci`, `make test`, etc.)
- `.editorconfig` — cross-editor formatting consistency
- `.github/dependabot.yml` — automated dependency updates (pip + GitHub Actions)
- `.github/PULL_REQUEST_TEMPLATE.md` — PR checklist template
- `.github/ISSUE_TEMPLATE/` — bug report and feature request templates

## [0.4.1] - 2026-03-21

### Changed

- Rewrote README: 620 → 190 lines with badges, installation, quick start, and architecture diagram
- Extracted Config Reference to `docs/config-reference.md` (384 lines)

### Added

- `scripts/release.py` — automated release script (CHANGELOG validation, commit, push, PR creation)
- `.github/workflows/auto-release.yml` — auto-tag and GitHub Release on merge to main
- GitHub Releases for all past versions (v0.1.0–v0.4.0)
- `CONTRIBUTING.md` — development workflow, quality gates, and spec-first process
- `SECURITY.md` — vulnerability reporting policy
- `CODE_OF_CONDUCT.md` — Contributor Covenant v2.1
- `Makefile` — unified development commands (`make ci`, `make test`, etc.)
- `.editorconfig` — cross-editor formatting consistency
- `.github/dependabot.yml` — automated dependency updates (pip + GitHub Actions)
- `.github/PULL_REQUEST_TEMPLATE.md` — PR checklist template
- `.github/ISSUE_TEMPLATE/` — bug report and feature request templates

## [0.4.0] - 2026-03-21

### Added

- `blocked_group_kfold` split method — 2-axis cross-validation combining period-block splitting with group KFold (H-0060)
- `BlockedGroupKFoldSplitter` — new splitter with expanding/sliding window modes and cutoff-based period boundaries
- `BlockedGroupKFoldConfig` with nested `blocks` (col/cutoffs/mode/train_window) and `groups` (col/n_splits/stratify/shuffle) sections
- `BlockedGroupInnerValid` — group-isolated, time-ordered, stratified inner validation for early stopping
- `StratifiedTimeHoldoutInnerValid` — per-class tail selection fallback for inner validation when fewer than 4 groups
- 62 new tests (config, splitter, inner valid, factory, E2E) with 100% splitter coverage

## [0.3.0] - 2026-03-20

### Added

- `Model.export_code(path)` — generate LizyML-independent training and prediction scripts (H-0059)
- `lizyml/codegen/` package — config_writer, artifact_writer, templates, generator modules
- Exported output: `train.py`, `predict.py`, `test_equivalence.py`, `config.json`, `requirements.txt`, `artifacts/`
- Supports all task types (regression, binary, multiclass) and all calibrators (Platt, Beta, Isotonic)
- `BaseCalibratorAdapter.export_params()` — abstract method for calibrator parameter export
- `PlattCalibrator.export_params()`, `BetaCalibrator.export_params()`, `IsotonicCalibrator.export_params()` + `save_model_text()`
- `LGBMAdapter.save_model_text()` — export Booster to human-readable text format
- `NativeFeaturePipeline.export_state_json()` — export pipeline state to JSON
- 73 new codegen tests including E2E equivalence verification (5 patterns)

## [0.2.0] - 2026-03-17

### Added

- `StratifiedGroupKFoldSplitter` — new split method combining stratification with group boundaries (`split.method: "stratified_group_kfold"`) (H-0055)
- `metrics["raw"]["oof_coverage"]` — float (0.0–1.0) indicating the fraction of rows covered by OOF validation folds; `evaluate_table().attrs["oof_coverage"]` for programmatic access (H-0057)
- `compute_oof_valid_mask()` — derives OOF coverage mask from split indices, not NaN detection; NaN in covered rows raises `ValueError` for bug detection (H-0057)

### Changed

- Calibration cross-fit now reuses outer CV split indices directly instead of generating independent splits (H-0058)
- `CalibrationConfig.n_splits` is deprecated — non-default values emit `UserWarning` and are ignored (H-0058)
- `build_calibration_splitter()` is deprecated with `DeprecationWarning` (H-0058)
- OOF metrics are computed on covered rows only; TimeSeriesCV first-period rows (never validated) are excluded instead of propagating NaN (H-0057)
- `cross_fit_calibrate()` handles NaN training rows with identity fallback to `oof_pred` probabilities (H-0058)

### Internal

- 5-layer DAG architecture migration: dead code removal (H-0051), layer dependency purification (H-0052), `EstimatorProvider` protocol introduction (H-0053)
- `TrainComponents` frozen dataclass, `resolve_smart_params` dict unification, `TuningResult` 3-way category split (H-0050)
- `EstimatorProvider` extensibility: `params_summary`, `set_categorical_features`, provider-level factory dispatch (H-0054)
- Systematic test reinforcement: 92 new tests across 5 categories — config propagation, facade orchestration, provider invariants, artifact compatibility, tuning reproducibility, dtype boundaries, pairwise parameters (H-0056)

## [0.1.5] - 2026-03-15

### Fixed

- Calibration cross-fit OOF array now NaN-initialized instead of `np.empty` — prevents silent garbage values for time-series splitters
- `GroupTimeSeriesSplitter` last fold now extends to include all trailing groups (previously silently dropped)
- `ECE` metric last bin is now right-inclusive (`y_pred == 1.0` no longer excluded)
- `RMSLE` raises `LizyMLError` for negative predictions/targets instead of producing NaN
- `FitResult` post-construction mutation replaced with `dataclasses.replace()`
- `_prepare_training_data` no longer mutates `DataFrameComponents` in-place
- `evaluate()` bare `assert` replaced with proper `LizyMLError`
- `_filter_metrics` removes empty branches after filtering
- Task-locked `objective`/`metric` can no longer be overridden by user search space params
- `LGBMAdapter.update_params` creates new dict instead of mutating in-place
- `compute_shap_importance` handles empty models list without `ZeroDivisionError`
- QQ plots raise `LizyMLError(OPTIONAL_DEP_MISSING)` instead of bare `ImportError` when scipy is missing
- Tuner trial failures now logged via warning callback; catch tuple narrowed from `Exception` to specific types
- `TuningResult`/`TrialResult` deep-copy mutable `dict`/`list` fields in `__post_init__`
- `HoldoutInnerValid` `n_valid` uses `ceil` to match `HoldoutSplitter` rounding
- All timestamps now include UTC timezone info
- `params_table` guards against empty models list

### Changed

- CI test matrix now includes Python 3.11
- Added `[tool.coverage.run]` and `[tool.coverage.report]` configuration to `pyproject.toml`
- `PredictionResult.proba` docstring corrected for multiclass shape
- `cross_fit_calibrate` docstring notes raw score (logit) support

## [0.1.4] - 2026-03-14

### Fixed

- Multiclass OVA (`multiclassova`) predictions now correctly pass `roc_auc_score` validation; row-wise normalization applied only to simplex-required metrics (AUC, LogLoss) (H-0049)

### Added

- `BaseMetric.needs_simplex` property (default `False`) to distinguish metrics requiring probability distributions (sum=1) from per-class OvR metrics (H-0049)
- `AUC` and `LogLoss` override `needs_simplex=True`; per-class metrics (`AUCPR`, `Brier`) keep raw predictions (H-0049)

## [0.1.3] - 2026-03-14

### Added

- `IsotonicCalibrator` migrated to LightGBM native Booster API with early stopping and internal validation split (H-0047)
- `TuneProgressInfo` / `TuneProgressCallback` for `Model.tune(progress_callback=fn)` (H-0048)

### Fixed

- Remove double-sigmoid in `IsotonicCalibrator.predict()` — `Booster.predict()` already returns probabilities (H-0047)

## [0.1.2] - 2026-03-10

### Changed

- Calibration cross-fit splits now inherit `split.method` and its parameters (group/time/purge/embargo boundaries); only fold count is overridden by `calibration.n_splits` (H-0044)
- `evaluate()` now returns `raw.oof_per_fold` metrics computed on each outer fold's valid indices; `evaluate_table()` fold columns changed from IF to OOF-per-fold (H-0045)
- Calibration split failure now raises `LizyMLError(CONFIG_INVALID)` with `split_method`, `calibration_n_splits`, `n_samples`, and `n_groups` (when applicable) in context
- BLUEPRINT §13.4: IF/OOF classification for diagnostic vs generalization monitoring APIs (H-0046)

### Added

- Contract tests for `purged_time_series` calibration splits (purge_gap + embargo boundary verification)
- Contract tests for `group_time_series` calibration splits (group disjointness + temporal ordering)
- Golden test coverage for `oof_per_fold` in metrics structure
- README and notebook documentation for calibration split.method inheritance contract

## [0.1.1] - 2026-03-08

### Changed

- Decompose Model facade into mixins: ModelPlotsMixin, ModelTablesMixin, ModelPersistenceMixin, factory functions (H-0042)
- Consolidate test helpers into `tests/_helpers.py`; remove ~40 duplicated definitions (H-0043)
- Enhance pytest parametrize usage for common task-agnostic tests (H-0043)
- CI now runs on develop branch PRs; slow tests excluded for develop, included for main (H-0043)
- Default `pytest` run skips slow tests via `addopts`; use `-m ""` for all tests (H-0043)
- Add `--cov-fail-under=95` coverage threshold to CI (H-0043)

## [0.1.0] - 2026-03-07

### Added

- Config-driven ML pipeline for regression, binary, and multiclass classification
- LightGBM estimator adapter using native Booster API
- Cross-validation training with OOF/IF predictions
- Inner validation (early stopping) support
- Feature pipeline with leakage prevention
- Splitters: KFold, StratifiedKFold, GroupKFold, TimeSeriesSplit, Holdout
- Calibration: Platt, Isotonic, Beta (cross-fit, OOF-only)
- Evaluation with pre-computed metrics (raw + calibrated)
- SHAP explanations (optional dependency)
- Optuna-based tuning with unified search space (optional dependency)
- Plotly-based visualizations: learning curve, importance, OOF distribution, residuals (optional dependency)
- Export/load with format_version=1 and metadata
- ~~Simulate (bootstrap prediction distributions)~~ — listed in error; this
  feature was never shipped (no `simulate` API has existed in any release).
  The CHANGELOG/code reconciliation was completed in
  [#177](https://github.com/nbx-liz/LizyML/issues/177); implementing the feature
  is tracked separately in [#194](https://github.com/nbx-liz/LizyML/issues/194).
- YAML/JSON config loading with pydantic validation
