# Config Reference

> Full reference for all `config_version=1` keys.
> See [README](../README.md) for quick start and installation.

**Validation**: All config schemas use pydantic `extra="forbid"`. Unknown keys raise `CONFIG_INVALID` immediately — typos are caught at config load time, not at runtime.

**Environment variable overrides**: Any config key can be overridden using the `LIZYML__` prefix with `__` as the path separator. Examples:

| Environment Variable | Equivalent Config Key |
|---|---|
| `LIZYML__training__seed=99` | `training.seed = 99` |
| `LIZYML__split__n_splits=10` | `split.n_splits = 10` |
| `LIZYML__model__params__num_leaves=64` | `model.params.num_leaves = 64` |
| `LIZYML__calibration__method=isotonic` | `calibration.method = "isotonic"` |

## Top-Level Keys

| Key | Type | Required | Default | Notes |
|---|---|---|---|---|
| `config_version` | `int` | Yes | - | Only `1` is currently supported. |
| `task` | `"regression" \| "binary" \| "multiclass"` | Yes | - | Task type used across split/metrics/training behavior. |
| `data` | `object` | Yes | - | Data source and target definition. |
| `features` | `object` | No | `{}` | Uses `exclude=[]`, `auto_categorical=True`, `categorical=[]`. |
| `split` | `object` | No (loader fills if missing) | task-dependent | `binary/multiclass` -> stratified default, `regression` -> kfold default. |
| `model` | `object` | Yes | - | LightGBM only in current scope. |
| `training` | `object` | No | `{}` | Uses `seed=42` and default early stopping config. |
| `tuning` | `object \| null` | No | `null` | Required only if you call `model.tune()`. |
| `evaluation` | `object` | No | `{}` | Uses `metrics=[]` (runtime fallback applies). |
| `calibration` | `object \| null` | No | `null` | Binary-only feature at runtime. |

## `data`

| Key | Type | Required | Default | Notes |
|---|---|---|---|---|
| `path` | `str \| null` | No | `null` | CSV/Parquet path used when `fit()` is called without `data=`. |
| `target` | `str` | Yes | - | Target column name. |
| `time_col` | `str \| null` | No | `null` | Time column for chronological workflows (`time_series`, `purged_time_series`, `group_time_series` require it). |
| `group_col` | `str \| null` | No | `null` | Group column for group-aware split/validation. |

## `features`

| Key | Type | Required | Default | Notes |
|---|---|---|---|---|
| `exclude` | `list[str]` | No | `[]` | Columns excluded from training features. |
| `auto_categorical` | `bool` | No | `True` | Automatically treats suitable columns as categorical. |
| `categorical` | `list[str]` | No | `[]` | Explicit categorical feature names. |
| `unseen_policy` | `"mode" \| "nan" \| "error"` | No | `"mode"` | Handling of a category not seen at fit (H-0104). `mode` replaces it with the training mode and `nan` with a missing value; both are reported in `PredictionResult.warnings`. `error` raises `DATA_SCHEMA_INVALID`. Applies to CV validation folds as well as prediction. |

## `split`

`split.method` is one of:

- `kfold`
- `stratified_kfold`
- `group_kfold`
- `time_series`
- `purged_time_series`
- `group_time_series`
- `blocked_group_kfold`

Supported aliases are normalized automatically:

- `k-fold` -> `kfold`
- `stratified-kfold` / `stratifiedkfold` -> `stratified_kfold`
- `group-kfold` / `groupkfold` -> `group_kfold`
- `time-series` / `timeseries` -> `time_series`
- `purged-time-series` / `purgedtimeseries` -> `purged_time_series`
- `group-time-series` / `grouptimeseries` -> `group_time_series`
- `blocked-group-kfold` / `blockedgroupkfold` -> `blocked_group_kfold`

Method-specific keys:

| method | Keys |
|---|---|
| `kfold` | `n_splits=5`, `random_state=null` (inherits `training.seed`, default `42`), `shuffle=True` |
| `stratified_kfold` | `n_splits=5`, `random_state=null` (inherits `training.seed`, default `42`) |
| `group_kfold` | `n_splits=5` |
| `time_series` | `n_splits=5`, `gap=0`, `train_size_max=null`, `test_size_max=null` |
| `purged_time_series` | `n_splits=5`, `purge_gap=0`, `train_size_max=null`, `test_size_max=null` |
| `group_time_series` | `n_splits=5`, `gap=0`, `train_size_max=null`, `test_size_max=null` |
| `blocked_group_kfold` | `blocks={col, cutoffs, mode, train_window}`, `groups={col, n_splits, stratify, shuffle}`, `min_train_rows=10`, `min_valid_rows=5` |

Default when `split` is omitted:

- `task in {"binary", "multiclass"}` -> `{"method": "stratified_kfold", "n_splits": 5}` (`random_state` inherits `training.seed`)
- `task == "regression"` -> `{"method": "kfold", "n_splits": 5, "shuffle": True}` (`random_state` inherits `training.seed`)

`split.random_state` defaults to `null`, meaning the splitter inherits
`training.seed` (H-0080). An explicit `random_state` overrides it. Because
`training.seed` also defaults to `42`, a fully-default config reproduces the
historical seed; only changing `training.seed` now also changes the CV folds.
An explicit value must be from `0` to `2**32 - 1` (see
[Seed range](#seed-range)).

Time-series notes:

- `time_series`, `purged_time_series`, and `group_time_series` all sort rows by `data.time_col` in ascending order before fold generation.
- `train_size_max` and `test_size_max` are shared across all three methods and cap training/validation window sizes.
- `purged_time_series` has one exclusion knob, `purge_gap`. The deprecated keys `embargo`, `embargo_pct` and `gap` are accepted until v1.0 and **added** to `purge_gap` with a `DeprecationWarning` (at most one of the three; H-0115).

### TimeSeries CV Guide (3 Methods)

All three methods enforce chronological splitting. The difference is how strictly each method blocks potentially leaky rows around the validation window.

Shared index-building rules:

1. Sort rows by `data.time_col` in ascending order.
2. Build each fold in chronological order (`train` always before `valid`).
3. Apply method-specific exclusion (`gap` / `purge_gap`).
4. Apply `train_size_max` / `test_size_max` caps when configured.

Quick comparison:

| method | boundary key | group-safe split | typical use |
|---|---|---|---|
| `time_series` | `gap` | No | Standard forward CV |
| `purged_time_series` | `purge_gap` | No | Leakage-sensitive time labels (look-forward targets) |
| `group_time_series` | `gap` | Yes | Entity blocks + chronology |

#### 1) `time_series`

Use this when regular forward-chaining CV is enough.

```text
time ---> older ........................................ newer

Fold k:
[           train           ][gap][    valid    ]
                (optional train_size_max / test_size_max caps)
```

- Validation always comes after training in time.
- `gap` removes rows right before validation.

#### 2) `purged_time_series`

Use this when a label is built from a look-forward window, so the last training rows overlap the validation period.

```text
time ---> older ........................................ newer

Fold k:
[        train kept        ][purge_gap][    valid    ]
                (optional train_size_max / test_size_max caps)
```

- `purge_gap` removes the last training rows before validation.
- Training is always entirely before validation, so there is no embargo after the validation block. The former `embargo` key subtracted at the same position as `purge_gap`; it is deprecated and its value is added to `purge_gap` (H-0115). `embargo_pct` and `gap` are older spellings of the same key.

#### 3) `group_time_series`

Use this when samples must be split by group blocks while still respecting chronological order.

```text
time-sorted groups:   G1   G1   G2   G2   G3   G3   G4   G4

Fold k:
[       train groups        ][gap][ valid groups ]
```

- Group boundaries are preserved (no train/valid overlap on the same group).
- Group ordering follows chronological order from `time_col`.

### 2-Axis CV: `blocked_group_kfold`

Use this when you need both **time-period blocking** and **group isolation** (e.g., train on past months with separate users for train/valid).

Each fold = (time block) x (group fold). Total folds = `len(cutoffs) x groups.n_splits`.

```yaml
split:
  method: blocked_group_kfold
  blocks:                          # Period axis: what defines train/valid periods
    col: date                      #   Column to split on (must be orderable)
    cutoffs: ["2025-03"]           #   Boundary values (valid period starts here)
    mode: expanding                #   expanding | sliding
  groups:                          # Group axis: how to cross-validate entities
    col: user_id                   #   Column to split groups on
    n_splits: 3                    #   Number of group folds
    stratify: auto                 #   auto (task-dependent) | true | false
    shuffle: true
  min_train_rows: 10               # Skip fold if train < N rows
  min_valid_rows: 5                # Skip fold if valid < N rows
```

```text
cutoffs=["2025-03"], mode=expanding, groups.n_splits=2

Time block 0:  Train period = before Mar,  Valid period = Mar onward

  Sub-fold 0-0:  Train users={A,B}  Valid users={C,D}
    Train = (before Mar) & {A,B}     Valid = (Mar onward) & {C,D}

  Sub-fold 0-1:  Train users={C,D}  Valid users={A,B}
    Train = (before Mar) & {C,D}     Valid = (Mar onward) & {A,B}

Excluded rows: (train period x valid users) + (valid period x train users)
-> No user appears in both train and valid within any fold.
```

Key behaviors:
- `blocks.col` and `groups.col` must be different columns.
- Data is sorted by `blocks.col` before splitting.
- For classification tasks, `stratify: auto` balances target distribution across group folds using each group's majority-class label.
- Inner validation (early stopping) uses `BlockedGroupInnerValid`: group-isolated, time-ordered, stratified (classification). Falls back to row-level split when fewer than 4 groups.

## `model`

Current backend is LightGBM only.

Accepted input styles:

- BLUEPRINT style: `{"model": {"lgbm": {...}}}`
- Normalized style: `{"model": {"name": "lgbm", ...}}`

`model.lgbm` / normalized `model` keys:

| Key | Type | Required | Default | Notes |
|---|---|---|---|---|
| `name` | `"lgbm"` | Yes (normalized style) | - | Automatically derived from BLUEPRINT style. |
| `params` | `dict[str, Any]` | No | `{}` | Passed to LightGBM adapter. |
| `auto_num_leaves` | `bool` | No | `True` | Auto-resolves `num_leaves` from depth logic. |
| `num_leaves_ratio` | `float` | No | `1.0` | Must satisfy `0 < ratio <= 1`. |
| `min_data_in_leaf_ratio` | `float \| null` | No | `0.01` | Must satisfy `0 < ratio < 1` if set. |
| `min_data_in_bin_ratio` | `float \| null` | No | `0.01` | Must satisfy `0 < ratio < 1` if set. |
| `feature_weights` | `dict[str, float] \| null` | No | `null` | All values must be `> 0`. |
| `balanced` | `bool \| null` | No | `null` | `null`=auto (regression->false, binary/multiclass->true). Classification only. |

Validation constraints:

- `auto_num_leaves=True` and `params.num_leaves` cannot be specified together.
- `min_data_in_leaf_ratio` and `params.min_data_in_leaf` cannot be specified together.
- `min_data_in_bin_ratio` and `params.min_data_in_bin` cannot be specified together.

### Training objective reference (`model.params.objective`)

LightGBM's `objective` drives gradient + hessian and therefore which loss
the booster optimises. From v0.15 (H-0079) any task-compatible value
supplied via `model.params.objective` is honoured by training (pre-0.15
the value was silently overridden — see [DEPRECATIONS.md](DEPRECATIONS.md#lgbmconfigparamsobjective-cross-task-injection-h-0079)).
Cross-task injection (e.g. `objective="regression"` for a binary task)
raises `LizyMLError(CONFIG_INVALID)`.

The canonical objective names per task (canonical names only — aliases
such as `softmax` ≡ `multiclass` are not surfaced):

| task | valid objectives |
|---|---|
| `regression` | `regression`, `regression_l1`, `huber`, `fair`, `poisson`, `quantile`, `mape`, `gamma`, `tweedie` |
| `binary` | `binary`, `cross_entropy` |
| `multiclass` | `multiclass`, `multiclassova` |

`cross_entropy_lambda` is not accepted as a `binary` objective from v0.19.0 (H-0125, [#307](https://github.com/nbx-liz/LizyML/issues/307)): its output is lambda, not a probability (the probability is `1 - exp(-lambda)`), while LizyML returns a binary model's output as `predict().proba`. It raises `CONFIG_INVALID` with `reason` `not_a_probability` before training, from `model.params` under any LightGBM spelling of `objective`, `fit(params=...)`, a tune result or a search dimension, and `Model.load` refuses an artifact any stored booster of which was trained with it (`DESERIALIZATION_FAILED`). Use `binary` or `cross_entropy`. The alias value `xentlambda` was never in the table and keeps the generic refusal. `cross_entropy_lambda` stays accepted as a training metric (below).

Some objectives place constraints on the target distribution:

- `gamma` requires strictly positive targets (`y > 0`)
- `poisson` / `tweedie` require non-negative targets (`y >= 0`)
- `mape` requires non-zero targets (`y != 0`)

`default_space()` only samples a conservative subset (`("huber", "fair")`
for regression, `("binary",)` for binary, `("multiclass", "multiclassova")`
for multiclass) so that tune does not fail on arbitrary target
distributions. To explore the full set in tune, supply your own
`tuning.search_space` with `CategoricalDim("objective",
LGBMProvider().objective_choices(task), category="model")`.

The list above is the canonical source of truth for downstream
integrations and is exposed programmatically via
`LGBMProvider().objective_choices(task)`. Generated documentation
should pull from that API rather than copy this table.

### Training metric vs evaluation metric

LizyML has two separate metric systems:

| | Training metric (`model.params.metric`) | Evaluation metric (`evaluation.metrics`) |
|---|---|---|
| **Purpose** | Used by LightGBM during training (early stopping, validation monitoring) | Used by LizyML after training (OOF/IF evaluation, results table) |
| **Where** | Passed to `lgb.train(params={"metric": ...})` | Computed by `Evaluator` on FitResult |
| **Naming** | LightGBM native names (`binary_logloss`) or LizyML names (`logloss`) | LizyML names only (`logloss`) |

You can use LizyML metric names in `model.params.metric` — they are automatically translated
to LightGBM equivalents (e.g. `"logloss"` → `"binary_logloss"` for binary tasks).

A LightGBM native metric in `model.params.metric` takes no parameters (H-0125, [#313](https://github.com/nbx-liz/LizyML/issues/313)). LightGBM computes it from its own parameters, so `{"huber": {"delta": 9.0}}` or `{"rmse": {"bogus": 1}}` raises `CONFIG_INVALID` (context `metric` and `params`, the parameter names) instead of silently training LightGBM's `huber`, whose threshold is LightGBM's `alpha` (shared with the `huber` / `quantile` objectives). `{"huber": {}}` is the bare name. Put a LizyML metric with parameters in `evaluation.metrics`; a custom feval metric such as `{"precision_at_k": {"k": 5}}` keeps its parameters. An artifact that recorded such parameters still loads and predicts; a re-fit and `export_code` raise `CONFIG_INVALID`.

The learning curve (`FitResult.history`, `plot_learning_curve`) records each native training metric under LightGBM's names and definitions, so it can differ from `FitResult.metrics` under the same name: today `huber` (LightGBM's threshold is `alpha`, default 0.9; LizyML's is `delta`, default 1.0) and `mape` (LightGBM: the ratio `|y-p| / max(1,|y|)`; LizyML: the percentage `|y-p| / |y|`). `plot_learning_curve` adds LightGBM's definition to the title of those subplots (H-0125, [#354](https://github.com/nbx-liz/LizyML/issues/354)). Custom feval metrics use LizyML's definitions in both places.

### Training metric reference (`model.params.metric`)

Supported values for `model.params.metric` by task:

**LightGBM native metrics** (canonical names — full alias list accepted at config-input
time. Surfaced via `LGBMProvider().metric_choices(task)["native"]` for downstream UIs):

| task | metrics |
|---|---|
| `regression` | `rmse`, `mae`, `mape`, `huber`, `fair`, `poisson`, `quantile`, `gamma`, `gamma_deviance`, `tweedie` |
| `binary` | `binary_logloss`, `binary_error`, `auc`, `average_precision`, `cross_entropy`, `cross_entropy_lambda`, `kullback_leibler` |
| `multiclass` | `multi_logloss`, `multi_error`, `auc_mu`, `multiclassova` |

Aliases accepted at config-input time but not surfaced (e.g. `l1`/`l2`/`mse`/`mean_absolute_error`/`regression_l1`/`softmax`/`ova`/`ovr`/`xentropy`/`xentlambda`/`kldiv`) collapse to the canonical name above before reaching `lgb.train`.

**LizyML name auto-translation:**

| LizyML name | translates to | task |
|---|---|---|
| `logloss` | `binary_logloss` / `multi_logloss` | binary / multiclass |
| `auc_pr` | `average_precision` | binary / multiclass |

**Custom feval metrics** (injected via `lgb.train(feval=...)`):

| metric | regression | binary | multiclass |
|---|:---:|:---:|:---:|
| `rmsle` | ✅ | | |
| `r2` | ✅ | | |
| `smape` | ✅ | | |
| `wape` | ✅ | | |
| `mase` | ✅ | | |
| `f1` | | ✅ | ✅ |
| `brier` | | ✅ | ✅ |
| `ece` | | ✅ | |
| `precision_at_k` | | ✅ | |
| `accuracy` | | ✅ | ✅ |

Native and custom metrics can be mixed: `params={"metric": ["auc", "f1"]}`.

Parameterised metrics use dict form (H-0065):

```yaml
model:
  lgbm:
    params:
      metric:
        - auc
        - precision_at_k:
            k: 5
```

The `k` value is shown in `params_summary()` and learning curve subplot titles.

Invalid metric names are rejected before training with a clear error message listing valid options.

### Default LightGBM params

Default LightGBM params applied when not overridden in `model.params`:

Task-specific defaults:

| task | `objective` | `metric` |
|---|---|---|
| `regression` | `huber` | `["huber", "mae", "mape"]` |
| `binary` | `binary` | `["auc", "binary_logloss"]` |
| `multiclass` | `multiclass` | `["auc_mu", "multi_logloss"]` |

Common defaults:

| param | default |
|---|---|
| `boosting` | `gbdt` |
| `n_estimators` | `1500` |
| `learning_rate` | `0.001` |
| `max_depth` | `5` |
| `max_bin` | `511` |
| `feature_fraction` | `0.7` |
| `bagging_fraction` | `0.7` |
| `bagging_freq` | `10` |
| `lambda_l1` | `0.0` |
| `lambda_l2` | `0.000001` |
| `first_metric_only` | `False` |
| `verbose` | `-1` |

Runtime-injected default:

- `random_state`: uses `training.seed` (default `42`)

## `training`

| Key | Type | Required | Default | Notes |
|---|---|---|---|---|
| `seed` | `int` | No | `42` | Global training seed, from `0` to `2**32 - 1` (see [Seed range](#seed-range)). |
| `early_stopping` | `object` | No | `{}` | Early stopping behavior. |

`training.early_stopping`:

| Key | Type | Required | Default | Notes |
|---|---|---|---|---|
| `enabled` | `bool` | No | `True` | Disable to skip inner validation strategy. |
| `rounds` | `int` | No | `150` | Early stopping rounds passed to adapter. |
| `validation_ratio` | `float \| null` | No | `0.1` | Shorthand for inner validation ratio. |
| `inner_valid` | `object \| null` | No | `null` (auto-resolved) | Explicit strategy config. |

`training.early_stopping.inner_valid.method` variants:

| method | Keys |
|---|---|
| `holdout` | `ratio=0.1`, `stratify=False`, `random_state=42` |
| `group_holdout` | `ratio=0.1`, `random_state=42` |
| `time_holdout` | `ratio=0.1` |

Resolution rules:

- If `inner_valid` is not explicitly set, method is auto-resolved from `split.method`:
  - `stratified_kfold` -> `holdout(stratify=True)`
  - `group_kfold` -> `group_holdout`
  - `time_series` -> `time_holdout`
  - `purged_time_series` -> `time_holdout`
  - `group_time_series` -> `group_holdout`
  - `blocked_group_kfold` -> `blocked_group_inner_valid` (group-isolated + time-ordered + stratified for classification; falls back to row-level split when < 4 groups)
  - otherwise -> `holdout(stratify=False)`
- `validation_ratio` and `inner_valid` should not be explicitly set together (except round-trip-equivalent holdout dump values).

### Seed range

`fit`, `estimate_memory`, `tune`, `estimate_tune_memory` and `restore_tuning`
refuse a seed outside `0` to `2**32 - 1` with `CONFIG_INVALID`
(`reason: "seed_out_of_range"`), before they load data or write anything. The
context names the `field` and carries `min`, `max` and `value`. In the last
three methods, an `int` of more than 640 digits is refused before that, with
`reason: "int_too_long"` (H-0153). The fields are:

- `training.seed`
- `split.random_state` (`null` inherits `training.seed`)
- `training.early_stopping.inner_valid.random_state`
- `calibration.params.seed` with `method="isotonic"`, also written as
  `random_state` or `random_seed`

The calibration seed is not limited to `int`. It is judged by its exact type:

| Type | Accepted when |
|---|---|
| `int`, `bool` | The value is in the range. |
| `float` | `int(value)` is in the range, so `-0.5` is read as `0`. |
| `str` | It has at most 640 characters, and `int(value)` works and is in the range. |
| `Path`, and a NumPy integer, `float16`, `float32`, `float64`, bool or string scalar | The `str`, `int`, `float` or `bool` it is converted to is accepted by the rows above. |
| Any other type, such as `None`, a subclass of `int` (an `IntEnum` member), `Decimal`, `np.timedelta64`, `bytes`, a complex number or a list | Never. |

A field is checked even when the rest of the config leaves it unused. Building
or loading a model does not check it, so a saved model with such a seed still
loads and predicts.

LightGBM appears to use only the low 31 bits of `seed`: `7` and `2**31 + 7`
grew the same trees. The CV splits and the tuning sampler tell them apart.

## `tuning`

`tuning` is optional. If present:

| Key | Type | Required | Default | Notes |
|---|---|---|---|---|
| `optuna.params.n_trials` | `int` | No | `50` | Number of optimization trials. |
| `optuna.params.direction` | `"minimize" \| "maximize"` | No | `"minimize"` | Optimization direction. |
| `optuna.params.timeout` | `float \| null` | No | `null` | Optional timeout in seconds. |
| `optuna.space` | `dict[str, Any]` | No | `{}` | Empty dict triggers task-specific default search space. |

`optuna.space` entry format:

```python
"space": {
    "learning_rate": {
        "type": "float",          # "float" | "int" | "categorical"
        "low": 0.0001,            # for float/int
        "high": 0.1,              # for float/int
        "log": True,              # optional for float/int
        "category": "model",      # optional: "model" | "smart" | "training"
    },
    "boosting": {
        "type": "categorical",
        "choices": ["gbdt", "dart"],  # for categorical: a non-empty list
    },
}
```

Only this format is accepted (H-0123). `tuning.optuna.space` and
`tune(space=...)` follow the same rule, checked when `tune` resolves the space,
before any study is created or written. A dimension outside the format raises
`CONFIG_INVALID` whose `context` names the dimension (`dim`), the `key`, a
`reason` and the `surface` (`tuning.optuna.space` or `tune(space=)`); all four
are always present, with `dim` `None` only when the space itself is not a
mapping and `key` `None` when the refusal is about the whole space or a whole
dimension. It is not converted into another search. Per dimension:

| Key | Applies to | Required | Accepted values |
|---|---|---|---|
| `type` | all | Yes | `"float"`, `"int"` or `"categorical"`. |
| `low`, `high` | `float`, `int` | Yes | An `int` or `float` (not `bool`), a numpy integer or floating scalar, or a string that is a number literal in full (below). Finite. For `int`, a whole value: `16.0`, `"16.0"` and `"1e2"` are 16, 16 and 100; `1.7` and `"1.7"` are refused, not truncated. For `float`, `high - low` at most the largest float; for `int`, at most `2**52` in absolute value (below). |
| `log` | `float`, `int` | No (default `false`) | A `bool`. The string `"false"` is refused. |
| `step` | `float`, `int` | No (default: no step) | The same types as `low` / `high`, finite and above 0; for `int`, a whole value of at least 1 and at most `2**52`. `low` and `high` must be multiples of it (below). |
| `choices` | `categorical` | Yes | A non-empty list (or tuple, from Python) of plain scalars: `str`, `int`, `float`, `bool` or `None`. A string, set, dict, range, numpy array or generator is refused. |
| `category` | all | No (default `"model"`) | `"model"`, `"smart"` or `"training"`. |

No other key is accepted: `float` and `int` dimensions take `type`, `low`,
`high`, `log`, `step` and `category`; `categorical` dimensions take `type`,
`choices` and `category`. A misspelt key such as `lo` is refused.

Bounds and steps are limited to what Optuna can sample (H-0124 amendment 1),
since it samples every number as a float. A `float` dimension's exact width
`high - low` must be at most the largest float (`1.7976931348623157e+308`):
`[-1e308, 1e308]` has finite bounds but is refused with `reason`
`range_not_finite` (`key` `high`), while `[-8e307, 8e307]` is accepted. An
`int` dimension's `low`, `high` and `step` must be at most `2**52`
(4503599627370496) in absolute value: Optuna samples an `int` dimension as a
float widened by half a step, from `2**53` it silently searches only some of
the integers, and further out it fails. Past the limit is `reason`
`bound_too_large`, with `key` the first of `low`, `high` and `step` that is.
The public `Tuner.tune` applies the same limits to every numeric dimension
it is given, with or without a step. Boundary expansion (`tune(resume=True)`)
does not widen an edge past them: such an edge is left where it is and
reported as not expanded (`expanded=False`, `new_low` / `new_high` `None`,
`clamped_to_bound=False`).

A `step` (H-0124) makes the dimension a grid with origin 0: the multiples of
`step` from `low` to `high`. Both bounds must be multiples of `step`, judged in
exact decimal arithmetic, so `[0.1, 0.3]` with step `0.1` is accepted. A bound
off the grid is refused with `reason` `bound_off_grid` (`key` `low` or `high`)
and a message that names a range on the grid; it is not truncated the way
Optuna does. A `step` that is not a number, not finite or (for `int`) not
whole uses the bound reasons with `key` `step`; zero or a negative step is
`step_not_positive`.

```python
"learning_rate": {"type": "float", "low": 0.1, "high": 0.7, "step": 0.1},
"num_leaves":    {"type": "int", "low": 16, "high": 256, "step": 16},
"lambda_l2":     {"type": "float", "low": 0.001, "high": 0.1, "step": 0.001, "log": True},
# "low": 0.15 with "step": 0.1 is refused: [0.2, 0.7] is on the grid.
```

Without `log`, Optuna samples the grid points. With `log`, the dimension is
sampled on a log scale and the sample is rounded once to the nearest grid point
(half to even), clamped to `[low, high]`; the smallest grid point of a log
dimension is `step`. An `int` log dimension with `step` 1 is the same as no
step; with a larger step it is sampled as a float and rounded once. Every
trial trains on its grid point, and the trial list, the best parameters, `fit`,
`restore_tuning` and export report that value (`0.3`, not
`0.30000000000000004`). Two trials that round to the same point are each
evaluated. Boundary expansion keeps the edges on the grid and never moves a log
lower edge below `step`.

Within one study a later round may change a dimension's `step` through
`tune(space=...)`; each trial's value is read with its own round's step. The
exception is an `int` log dimension, whose step cannot switch between "1 or
none" and "above 1" (Optuna's distribution kind changes): that resume raises
`CONFIG_INVALID`. The public `Tuner.tune`, which takes your own objective,
refuses a log dimension with a `step` and reports the raw sampled values.

A bound written as a string must match this number literal in full (ASCII
digits only), so `"nan"`, `"inf"`, `"0x10"` and `"1,000"` are refused:

```text
[+-]?([0-9]+(\.[0-9]*)?|\.[0-9]+)([eE][+-]?[0-9]+)?
```

YAML note: PyYAML reads YAML 1.1, where an exponent without a decimal point
(`low: 1e-4`) is a string. Such a bound is accepted as the number it spells.
`nan`, `inf` and `.nan` / `.inf` are not finite numbers and are refused.

A `category: smart` dimension's value becomes the trial's smart parameter as
it is, so every value the dimension can take (`low` and `high`, or every
choice) must be one that smart parameter can hold (H-0121 amendment 2). Types
are judged exactly: a bool is `true` / `false` (not `"false"`, `0` or `1`), a
number is an `int` or `float` (not a `bool` or a string such as `"0.5"`); NaN
and infinity are outside every range.

| Smart parameter | Dimension | Values |
|---|---|---|
| `auto_num_leaves` | `categorical` only | `true`, `false` |
| `balanced` | `categorical` only | `true`, `false`, `null`; `true` is refused for `regression` |
| `num_leaves_ratio` | any | a number in `(0, 1]`; no `null` |
| `min_data_in_leaf_ratio`, `min_data_in_bin_ratio` | any | a number in `(0, 1)`; a categorical choice may also be `null` (the ratio is not resolved) |
| `feature_weights` | none | cannot be a search dimension |

The ratio ranges are those of the `model` fields (`num_leaves_ratio` etc.).
A dimension outside the rule raises `CONFIG_INVALID` before any study is
created or written, with `context` `surface`, `dim`, `key` (`low` / `high`, or
`choices`), `value` (the first value outside) and `reason`
(`smart_value_invalid`, or `smart_value_unsupported_task` for `balanced: true`
on regression). A numeric dimension on `auto_num_leaves`, `balanced` or
`feature_weights` is reported at its `low`. The same rule applies to the
default space, to an expanded range and to `tune(space=...)`. Boundary
expansion of `num_leaves_ratio` stops at `1.0` (`clamped_to_bound=True`).
`restore_tuning` refuses a stored best outside the rule (`CONFIG_INVALID`), and
`Model.load` refuses an artifact whose recorded `best_smart_params` is outside
it (`DESERIALIZATION_FAILED`; tune and export again).

```python
"auto_num_leaves":  {"type": "categorical", "choices": [True, False], "category": "smart"},
"num_leaves_ratio": {"type": "float", "low": 0.5, "high": 1.0, "category": "smart"},
"min_data_in_leaf_ratio": {"type": "categorical", "choices": [None, 0.05], "category": "smart"},
# "choices": ["true", "false"] is refused: write true / false, not strings.
```

Objective and metric values are checked before the study (H-0125). `tune` applies fit's rules for `objective` and `metric` (under any LightGBM spelling) to the values its trials receive, and raises `CONFIG_INVALID` before any study is created or written: `model.params` with the round's fixed parameters laid over it (a parameter a `category: model` dimension of the round samples is left out, since every trial overrides it: in `merge` mode a `model.params` objective that the default space's `objective` dimension replaces is not refused), and every choice of a `category: model` dimension on `objective` or `metric`. Such a dimension must be `categorical`: a `float` / `int` one is refused whatever its range (`reason` `not_categorical`). Before, a bad value failed each trial that met it, so the tune ended in `TUNING_FAILED` or silently dropped the trials of one bad choice. The public `Tuner` does not check parameter values (see `docs/api.md`).

Default search space used when `optuna.space = {}`:

| Param | Type | Range / Choices | Log | Category |
|---|---|---|---|---|
| `objective` | `categorical` | Task-specific (see below) | - | `model` |
| `n_estimators` | `int` | `600 .. 2500` | `False` | `model` |
| `early_stopping_rounds` | `int` | `40 .. 240` | `False` | `training` |
| `validation_ratio` | `float` | `0.1 .. 0.3` | `False` | `training` |
| `learning_rate` | `float` | `0.0001 .. 0.1` | `True` | `model` |
| `max_depth` | `int` | `3 .. 12` | `False` | `model` |
| `feature_fraction` | `float` | `0.5 .. 1.0` | `False` | `model` |
| `bagging_fraction` | `float` | `0.5 .. 1.0` | `False` | `model` |
| `num_leaves_ratio` | `float` | `0.5 .. 1.0` | `False` | `smart` |
| `min_data_in_leaf_ratio` | `float` | `0.01 .. 0.2` | `False` | `smart` |

Task-specific default `objective` choices:

- `regression`: `["huber", "fair"]`
- `binary`: `["binary"]`
- `multiclass`: `["multiclass", "multiclassova"]`

When using the default space, these fixed params are also applied to every trial:

- `auto_num_leaves=True`
- `first_metric_only=True`
- `metric` is task-specific:
  - for `regression`: `["huber", "mae", "mape"]`
  - for `binary`: `["auc", "binary_logloss"]`
  - for `multiclass`: `["auc_mu", "multi_logloss"]`

## `evaluation`

| Key | Type | Required | Default | Notes |
|---|---|---|---|---|
| `metrics` | `list[str \| dict]` | No | `[]` | Metric names validated per task. Supports parameterised dict form (H-0065). |

Metrics can be specified as plain strings or parameterised dicts:

```yaml
evaluation:
  metrics:
    - auc                          # plain string (default params)
    - precision_at_k:              # dict form with custom k
        k: 20
```

If `metrics` is empty, runtime defaults are:

- `regression`: `["rmse", "mae"]`
- `binary`: `["logloss", "auc"]`
- `multiclass`: `["logloss", "f1", "accuracy"]`

Supported metric names by task:

| task | metrics |
|---|---|
| `regression` | `rmse`, `mae`, `r2`, `rmsle`, `mape`, `huber`, `smape`, `wape`, `mase` |
| `binary` | `logloss`, `auc`, `auc_pr`, `f1`, `accuracy`, `brier`, `ece`, `precision_at_k` |
| `multiclass` | `logloss`, `f1`, `accuracy`, `auc`, `auc_pr`, `brier` |

Metric details:

| metric | description | `needs_proba` | `greater_is_better` |
|---|---|:---:|:---:|
| `rmse` | Root Mean Squared Error | No | No |
| `mae` | Mean Absolute Error | No | No |
| `r2` | R² (Coefficient of Determination) | No | Yes |
| `rmsle` | Root Mean Squared Logarithmic Error (requires non-negative values) | No | No |
| `mape` | Mean Absolute Percentage Error (undefined when y_true contains zeros) | No | No |
| `huber` | Huber Loss (delta=1.0) | No | No |
| `smape` | Symmetric MAPE — tolerates per-row zeros (range [0, 200]) | No | No |
| `wape` | Weighted Absolute Percentage Error — defined whenever sum(\|y_true\|) > 0 | No | No |
| `mase` | Mean Absolute Scaled Error — MAE divided by the training targets' mean absolute deviation; defined when y_true contains zeros (H-0132) | No | No |
| `logloss` | Log Loss (binary cross-entropy / multi-class cross-entropy) | Yes | No |
| `auc` | Area Under the ROC Curve (binary or multiclass OvR macro) | Yes | Yes |
| `auc_pr` | Area Under the Precision-Recall Curve (macro average for multiclass) | Yes | Yes |
| `f1` | F1 Score (threshold=0.5 for binary, macro average for multiclass) | No | Yes |
| `accuracy` | Classification Accuracy (threshold=0.5 for binary) | No | Yes |
| `brier` | Brier Score (mean squared probability error, macro average for multiclass) | Yes | No |
| `ece` | Expected Calibration Error (equal-width bins, M=10). Per-bin accuracy = fraction of positives `mean(y_true)`, confidence = `mean(y_pred)`. | Yes | No |
| `precision_at_k` | Precision at top-K% (default K=10). K is configurable via dict form: `{precision_at_k: {k: 20}}` | Yes | Yes |

### Metric formula reference

Authoritative formulas for each evaluation metric. `n` denotes the number
of rows; `y` is `y_true` and `ŷ` is `y_pred`. For probabilistic
classification metrics, `p` denotes the predicted probability.

#### Regression

| metric | formula | range | notes |
|---|---|---|---|
| `rmse` | $\sqrt{\frac{1}{n}\sum_i (y_i - \hat y_i)^2}$ | $[0, \infty)$ | — |
| `mae` | $\frac{1}{n}\sum_i \lvert y_i - \hat y_i \rvert$ | $[0, \infty)$ | — |
| `r2` | $1 - \frac{\sum_i (y_i - \hat y_i)^2}{\sum_i (y_i - \bar y)^2}$ | $(-\infty, 1]$ | $\bar y$ = mean of `y_true` |
| `rmsle` | $\sqrt{\frac{1}{n}\sum_i (\log(1+y_i) - \log(1+\hat y_i))^2}$ | $[0, \infty)$ | requires $y_i, \hat y_i \ge 0$ |
| `mape` | $\frac{100}{n}\sum_i \left\lvert \frac{y_i - \hat y_i}{y_i} \right\rvert$ | $[0, \infty)$ | undefined if any $y_i = 0$. The learning curve's `mape` is LightGBM's ratio $\frac{1}{n}\sum_i \frac{\lvert y_i - \hat y_i \rvert}{\max(1, \lvert y_i \rvert)}$, not this (H-0125) |
| `huber` | $\frac{1}{n}\sum_i L_\delta(y_i - \hat y_i)$ where $L_\delta(e) = \begin{cases} \tfrac{1}{2}e^2 & \lvert e \rvert \le \delta \\ \delta (\lvert e \rvert - \tfrac{1}{2}\delta) & \text{otherwise} \end{cases}$ | $[0, \infty)$ | $\delta = 1.0$ default. The learning curve's `huber` is LightGBM's, whose threshold is its `alpha` (default 0.9), not $\delta$ (H-0125) |
| `smape` (H-0071) | $\frac{100}{n}\sum_i \frac{2 \lvert y_i - \hat y_i \rvert}{\lvert y_i \rvert + \lvert \hat y_i \rvert}$ | $[0, 200]$ | row with $\lvert y_i \rvert + \lvert \hat y_i \rvert = 0$ contributes 0 |
| `wape` (H-0071) | $\frac{\sum_i \lvert y_i - \hat y_i \rvert}{\sum_i \lvert y_i \rvert} \times 100$ | $[0, \infty)$ | undefined only when $\sum_i \lvert y_i \rvert = 0$ |
| `mase` (H-0132) | $\frac{\frac{1}{n}\sum_i \lvert y_i - \hat y_i \rvert}{s}$, $s = \frac{1}{m}\sum_j \lvert y^{train}_j - \bar y^{train} \rvert$ | $[0, \infty)$ | $s$ comes from the training-side targets: each fold's outer-train rows for OOF and in-fold values, the rows the booster trains on (inner-train with inner validation) for the learning curve, so the two can differ. The pooled OOF value scales each row by the fold that validated it. Refused when $s$ is zero or not finite, or when a row is in two validation folds |

**MAPE vs sMAPE vs WAPE.**
- **MAPE** is the classical per-row percentage error — fails on any $y_i = 0$.
- **sMAPE** averages a *symmetric* percentage error per row, so a single $y_i = 0$ no longer breaks it; it only breaks when both $y_i = 0$ and $\hat y_i = 0$ (which we treat as 0 contribution by convention).
- **WAPE** is a *sum-ratio*, equivalent to $\text{MAE}/\overline{\lvert y \rvert} \times 100$. It tolerates per-row zeros and is the most robust choice for imbalanced-magnitude regressions where a few large-volume series would otherwise dominate.
- **MASE** divides the MAE by the MAE of predicting the training mean, so it tolerates zeros, has no unit, and is below 1 when the model beats that baseline. It can be the tune objective (`evaluation.metrics: [mase]`) and a training metric (`params: {metric: [mase]}`).

#### Classification — probability-based

| metric | formula | range | notes |
|---|---|---|---|
| `logloss` (binary) | $-\frac{1}{n}\sum_i \big[y_i \log p_i + (1-y_i) \log (1-p_i)\big]$ | $[0, \infty)$ | $p_i$ = predicted prob. of class 1 |
| `logloss` (multiclass) | $-\frac{1}{n}\sum_i \sum_{k} \mathbf{1}\{y_i = k\} \log p_{i,k}$ | $[0, \infty)$ | $p_{i,k}$ = predicted prob. of class $k$ |
| `auc` (binary) | Area under the ROC curve (TPR vs FPR over all thresholds) | $[0, 1]$ | computed via sklearn `roc_auc_score` |
| `auc` (multiclass) | OvR macro average of per-class AUC | $[0, 1]$ | one-vs-rest, equal-weight average |
| `auc_pr` (binary) | Area under the precision–recall curve (= average precision) | $[0, 1]$ | sklearn `average_precision_score` |
| `auc_pr` (multiclass) | macro average of per-class AP | $[0, 1]$ | — |
| `brier` (binary) | $\frac{1}{n}\sum_i (p_i - y_i)^2$ | $[0, 1]$ | mean squared probability error |
| `brier` (multiclass) | $\frac{1}{K}\sum_{k=1}^{K} \mathrm{Brier}(\mathbf{1}\{y = k\}, p_{:,k})$ | $[0, 1]$ | macro average over classes |
| `ece` (binary) | $\sum_{m=1}^{M} \frac{\lvert B_m \rvert}{n} \big\lvert \mathrm{acc}(B_m) - \mathrm{conf}(B_m) \big\rvert$ | $[0, 1]$ | $M = 10$ equal-width bins; $\mathrm{acc}(B_m) = \mathrm{mean}(y_{B_m})$, $\mathrm{conf}(B_m) = \mathrm{mean}(p_{B_m})$ |

#### Classification — label-based

| metric | formula | range | notes |
|---|---|---|---|
| `f1` (binary) | $\frac{2 \cdot \mathrm{precision} \cdot \mathrm{recall}}{\mathrm{precision} + \mathrm{recall}}$ at threshold 0.5 | $[0, 1]$ | uses `(p \ge 0.5)` cut |
| `f1` (multiclass) | macro average of per-class F1 | $[0, 1]$ | argmax over class probs |
| `accuracy` (binary) | $\frac{1}{n}\sum_i \mathbf{1}\{\hat y_i = y_i\}$ at threshold 0.5 | $[0, 1]$ | — |
| `accuracy` (multiclass) | $\frac{1}{n}\sum_i \mathbf{1}\{\arg\max_k p_{i,k} = y_i\}$ | $[0, 1]$ | — |
| `precision_at_k` | $\mathrm{mean}\big(y_{\text{top-K\%}}\big)$ where rows are sorted desc by $p$ and top-K% kept | $[0, 1]$ | default $K = 10\%$; configurable: `{precision_at_k: {k: 20}}` |

## `calibration`

| Key | Type | Required | Default | Notes |
|---|---|---|---|---|
| `method` | `"platt" \| "isotonic" \| "beta"` | No | `"platt"` | All methods are implemented. `beta` requires `scipy`. |
| `n_splits` | `int` | No | `5` | **Deprecated (H-0058)**: ignored. Calibration cross-fit reuses outer CV splits. Non-default values emit `UserWarning`. |

Runtime notes:

- Calibration is supported only for `task="binary"`.
- `method="beta"` is supported (install optional dependency: `pip install 'lizyml[calibration]'`).
- Calibration cross-fit reuses outer CV split indices directly (H-0058). The fold count and split boundaries (group / time / purge) are inherited from the outer CV configuration.

## Loader/Override Behavior

- Config source can be `dict`, `.json`, `.yaml`, or `.yml`.
- Environment-variable overrides use `LIZYML__` prefix and `__` nesting separators.
  - Example: `LIZYML__training__seed=999`
  - Example: `LIZYML__model__lgbm__params__learning_rate=0.01`

The config system uses:
- unified loading from `dict / JSON / YAML`
- strict validation with `pydantic` (`extra="forbid"`)
- CLI and environment-variable overrides
- normalization rules for aliases and deprecated keys
