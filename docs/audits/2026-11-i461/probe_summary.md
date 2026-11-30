# probe_summary

Columns: limit setting 4300 / 0 / 640.

| surface | value | 4300 | 0 | 640 |
|---|---|---|---|---|
| 1 load_config(dict) model.params.max_depth | 10**640 | accepted | accepted | accepted |
| 1 load_config(dict) model.params.max_depth | 10**639 | accepted | accepted | accepted |
| 1 load_config(dict) model.params.max_depth | 10**4300 | accepted | accepted | accepted |
| 2 Model(dict) + tune(n_trials=1) | 10**640 | accepted | accepted | BARE ValueError @ lizyml/tuning/lineage_digest.py:65 |
| 2 Model(dict) + tune(n_trials=1) | 10**639 | accepted | accepted | accepted |
| 2 Model(dict) + tune(n_trials=1) | 10**4300 | BARE ValueError @ lizyml/tuning/lineage_digest.py:65 | accepted | BARE ValueError @ lizyml/tuning/lineage_digest.py:65 |
| 3 Model(LizyMLConfig instance) + tune | 10**640 | accepted | accepted | BARE ValueError @ lizyml/tuning/lineage_digest.py:65 |
| 3 Model(LizyMLConfig instance) + tune | 10**639 | accepted | accepted | accepted |
| 3 Model(LizyMLConfig instance) + tune | 10**4300 | BARE ValueError @ lizyml/tuning/lineage_digest.py:65 | accepted | BARE ValueError @ lizyml/tuning/lineage_digest.py:65 |
| 4a load_config(.json path) literal | 10**640 | accepted | accepted | BARE ValueError @ no lizyml frame |
| 4a load_config(.json path) literal | 10**639 | accepted | accepted | accepted |
| 4a load_config(.json path) literal | 10**4300 | BARE ValueError @ no lizyml frame | accepted | BARE ValueError @ no lizyml frame |
| 4b load_config(.yaml path) literal | 10**640 | accepted | accepted | BARE ValueError @ no lizyml frame |
| 4b load_config(.yaml path) literal | 10**639 | accepted | accepted | accepted |
| 4b load_config(.yaml path) literal | 10**4300 | BARE ValueError @ no lizyml frame | accepted | BARE ValueError @ no lizyml frame |
| 5 config_version | 10**640 | LizyMLError ErrorCode.CONFIG_VERSION_UNSUPPORTED | LizyMLError ErrorCode.CONFIG_VERSION_UNSUPPORTED | BARE ValueError @ lizyml/config/version.py:72 |
| 5 config_version | 10**639 | LizyMLError ErrorCode.CONFIG_VERSION_UNSUPPORTED | LizyMLError ErrorCode.CONFIG_VERSION_UNSUPPORTED | LizyMLError ErrorCode.CONFIG_VERSION_UNSUPPORTED |
| 5 config_version | 10**4300 | BARE ValueError @ lizyml/config/version.py:72 | LizyMLError ErrorCode.CONFIG_VERSION_UNSUPPORTED | BARE ValueError @ lizyml/config/version.py:72 |
| 6 training.seed + tune | 10**640 | BARE ValueError @ lizyml/tuning/tuner.py:117 | BARE ValueError @ lizyml/tuning/tuner.py:117 | BARE ValueError @ lizyml/tuning/lineage_digest.py:65 |
| 6 training.seed + tune | 10**639 | BARE ValueError @ lizyml/tuning/tuner.py:117 | BARE ValueError @ lizyml/tuning/tuner.py:117 | BARE ValueError @ lizyml/tuning/tuner.py:117 |
| 6 training.seed + tune | 10**4300 | BARE ValueError @ lizyml/tuning/lineage_digest.py:65 | BARE ValueError @ lizyml/tuning/tuner.py:117 | BARE ValueError @ lizyml/tuning/lineage_digest.py:65 |
| 7a model.params dict KEY + fit | 10**640 | LizyMLError ErrorCode.CONFIG_INVALID | LizyMLError ErrorCode.CONFIG_INVALID | LizyMLError ErrorCode.CONFIG_INVALID |
| 7a model.params dict KEY + fit | 10**639 | LizyMLError ErrorCode.CONFIG_INVALID | LizyMLError ErrorCode.CONFIG_INVALID | LizyMLError ErrorCode.CONFIG_INVALID |
| 7a model.params dict KEY + fit | 10**4300 | LizyMLError ErrorCode.CONFIG_INVALID | LizyMLError ErrorCode.CONFIG_INVALID | LizyMLError ErrorCode.CONFIG_INVALID |
| 7b model.params dict KEY + tune | 10**640 | LizyMLError ErrorCode.CONFIG_INVALID | LizyMLError ErrorCode.CONFIG_INVALID | LizyMLError ErrorCode.CONFIG_INVALID |
| 7b model.params dict KEY + tune | 10**639 | LizyMLError ErrorCode.CONFIG_INVALID | LizyMLError ErrorCode.CONFIG_INVALID | LizyMLError ErrorCode.CONFIG_INVALID |
| 7b model.params dict KEY + tune | 10**4300 | LizyMLError ErrorCode.CONFIG_INVALID | LizyMLError ErrorCode.CONFIG_INVALID | LizyMLError ErrorCode.CONFIG_INVALID |
| 8 config space categorical choice + tune | 10**640 | accepted | accepted | LizyMLError ErrorCode.CONFIG_INVALID |
| 8 config space categorical choice + tune | 10**639 | accepted | accepted | accepted |
| 8 config space categorical choice + tune | 10**4300 | LizyMLError ErrorCode.CONFIG_INVALID | accepted | LizyMLError ErrorCode.CONFIG_INVALID |
| 9a config space int high + tune | 10**640 | LizyMLError ErrorCode.CONFIG_INVALID | LizyMLError ErrorCode.CONFIG_INVALID | BARE ValueError @ lizyml/tuning/_space_format.py:221 |
| 9a config space int high + tune | 10**639 | LizyMLError ErrorCode.CONFIG_INVALID | LizyMLError ErrorCode.CONFIG_INVALID | LizyMLError ErrorCode.CONFIG_INVALID |
| 9a config space int high + tune | 10**4300 | BARE ValueError @ lizyml/tuning/_space_format.py:221 | LizyMLError ErrorCode.CONFIG_INVALID | BARE ValueError @ lizyml/tuning/_space_format.py:221 |
| 9b config space float low=-v + tune | 10**640 | LizyMLError ErrorCode.CONFIG_INVALID | LizyMLError ErrorCode.CONFIG_INVALID | BARE ValueError @ lizyml/tuning/_space_format.py:221 |
| 9b config space float low=-v + tune | 10**639 | LizyMLError ErrorCode.CONFIG_INVALID | LizyMLError ErrorCode.CONFIG_INVALID | LizyMLError ErrorCode.CONFIG_INVALID |
| 9b config space float low=-v + tune | 10**4300 | BARE ValueError @ lizyml/tuning/_space_format.py:221 | LizyMLError ErrorCode.CONFIG_INVALID | BARE ValueError @ lizyml/tuning/_space_format.py:221 |
| 10a tune(space=) categorical choice | 10**640 | LizyMLError ErrorCode.CONFIG_INVALID | LizyMLError ErrorCode.CONFIG_INVALID | LizyMLError ErrorCode.CONFIG_INVALID |
| 10a tune(space=) categorical choice | 10**639 | LizyMLError ErrorCode.CONFIG_INVALID | LizyMLError ErrorCode.CONFIG_INVALID | LizyMLError ErrorCode.CONFIG_INVALID |
| 10a tune(space=) categorical choice | 10**4300 | LizyMLError ErrorCode.CONFIG_INVALID | LizyMLError ErrorCode.CONFIG_INVALID | LizyMLError ErrorCode.CONFIG_INVALID |
| 10b tune(space=) int high | 10**640 | LizyMLError ErrorCode.CONFIG_INVALID | LizyMLError ErrorCode.CONFIG_INVALID | BARE ValueError @ lizyml/tuning/_space_format.py:221 |
| 10b tune(space=) int high | 10**639 | LizyMLError ErrorCode.CONFIG_INVALID | LizyMLError ErrorCode.CONFIG_INVALID | LizyMLError ErrorCode.CONFIG_INVALID |
| 10b tune(space=) int high | 10**4300 | BARE ValueError @ lizyml/tuning/_space_format.py:221 | LizyMLError ErrorCode.CONFIG_INVALID | BARE ValueError @ lizyml/tuning/_space_format.py:221 |
| 11 estimate_tune_memory(space=) categorical choice | 10**640 | LizyMLError ErrorCode.CONFIG_INVALID | LizyMLError ErrorCode.CONFIG_INVALID | LizyMLError ErrorCode.CONFIG_INVALID |
| 11 estimate_tune_memory(space=) categorical choice | 10**639 | LizyMLError ErrorCode.CONFIG_INVALID | LizyMLError ErrorCode.CONFIG_INVALID | LizyMLError ErrorCode.CONFIG_INVALID |
| 11 estimate_tune_memory(space=) categorical choice | 10**4300 | LizyMLError ErrorCode.CONFIG_INVALID | LizyMLError ErrorCode.CONFIG_INVALID | LizyMLError ErrorCode.CONFIG_INVALID |
| 11b estimate_tune_memory(n_trials=v) | 10**640 | accepted | accepted | LizyMLError ErrorCode.CONFIG_INVALID |
| 11b estimate_tune_memory(n_trials=v) | 10**639 | accepted | accepted | accepted |
| 11b estimate_tune_memory(n_trials=v) | 10**4300 | LizyMLError ErrorCode.CONFIG_INVALID | accepted | LizyMLError ErrorCode.CONFIG_INVALID |
| 12 fit(params={max_depth: v}) | 10**640 | accepted | accepted | LizyMLError ErrorCode.CONFIG_INVALID |
| 12 fit(params={max_depth: v}) | 10**639 | accepted | accepted | accepted |
| 12 fit(params={max_depth: v}) | 10**4300 | LizyMLError ErrorCode.CONFIG_INVALID | accepted | LizyMLError ErrorCode.CONFIG_INVALID |
| 13 tune(n_trials=v) | 10**640 | HANG(60s) | HANG(60s) | LizyMLError ErrorCode.CONFIG_INVALID |
| 13 tune(n_trials=v) | 10**639 | HANG(60s) | HANG(60s) | HANG(60s) |
| 13 tune(n_trials=v) | 10**4300 | LizyMLError ErrorCode.CONFIG_INVALID | HANG(60s) | LizyMLError ErrorCode.CONFIG_INVALID |
| 14a evaluation.metrics kwargs (load + fit + evaluate) | 10**640 | LizyMLError ErrorCode.CONFIG_INVALID | LizyMLError ErrorCode.CONFIG_INVALID | LizyMLError ErrorCode.CONFIG_INVALID |
| 14a evaluation.metrics kwargs (load + fit + evaluate) | 10**639 | LizyMLError ErrorCode.CONFIG_INVALID | LizyMLError ErrorCode.CONFIG_INVALID | LizyMLError ErrorCode.CONFIG_INVALID |
| 14a evaluation.metrics kwargs (load + fit + evaluate) | 10**4300 | LizyMLError ErrorCode.CONFIG_INVALID | LizyMLError ErrorCode.CONFIG_INVALID | LizyMLError ErrorCode.CONFIG_INVALID |
| 14b calibration.params (binary, platt) + fit | 10**640 | LizyMLError ErrorCode.CONFIG_INVALID | LizyMLError ErrorCode.CONFIG_INVALID | LizyMLError ErrorCode.CONFIG_INVALID |
| 14b calibration.params (binary, platt) + fit | 10**639 | LizyMLError ErrorCode.CONFIG_INVALID | LizyMLError ErrorCode.CONFIG_INVALID | LizyMLError ErrorCode.CONFIG_INVALID |
| 14b calibration.params (binary, platt) + fit | 10**4300 | LizyMLError ErrorCode.CONFIG_INVALID | LizyMLError ErrorCode.CONFIG_INVALID | LizyMLError ErrorCode.CONFIG_INVALID |

## bare outcomes (distinct)

- BARE ValueError @ lizyml/config/version.py:72 :: Exceeds the limit (4300 digits) for integer string conversion; use sys.set_int_max_str_digits() to i
- BARE ValueError @ lizyml/config/version.py:72 :: Exceeds the limit (640 digits) for integer string conversion; use sys.set_int_max_str_digits() to in
- BARE ValueError @ lizyml/tuning/_space_format.py:221 :: Exceeds the limit (4300 digits) for integer string conversion; use sys.set_int_max_str_digits() to i
- BARE ValueError @ lizyml/tuning/_space_format.py:221 :: Exceeds the limit (640 digits) for integer string conversion; use sys.set_int_max_str_digits() to in
- BARE ValueError @ lizyml/tuning/lineage_digest.py:65 :: Exceeds the limit (4300 digits) for integer string conversion; use sys.set_int_max_str_digits() to i
- BARE ValueError @ lizyml/tuning/lineage_digest.py:65 :: Exceeds the limit (640 digits) for integer string conversion; use sys.set_int_max_str_digits() to in
- BARE ValueError @ lizyml/tuning/tuner.py:117 :: Seed must be between 0 and 2**32 - 1
- BARE ValueError @ no lizyml frame :: Exceeds the limit (4300 digits) for integer string conversion; use sys.set_int_max_str_digits() to i
- BARE ValueError @ no lizyml frame :: Exceeds the limit (640 digits) for integer string conversion; use sys.set_int_max_str_digits() to in

## load_config(path), literal built from strings (supersedes rows 4a/4b above)

Rows 4a and 4b of the table above formatted the int with an f-string before
load_config ran, so their bare errors came from the probe itself and are
superseded by this table (`probe_load_config_path.py`, `probe_load_config_path.json`).

| file | digits | limit 4300 | limit 0 | limit 640 |
|---|---|---|---|---|
| json | 640 digits | accepted | accepted | accepted |
| json | 641 digits | accepted | accepted | BARE ValueError @ lizyml/config/loader.py:253 (innermost decoder.py:353) |
| json | 4301 digits | BARE ValueError @ lizyml/config/loader.py:253 (innermost decoder.py:353) | accepted | BARE ValueError @ lizyml/config/loader.py:253 (innermost decoder.py:353) |
| yaml | 640 digits | accepted | accepted | accepted |
| yaml | 641 digits | accepted | accepted | BARE ValueError @ lizyml/config/loader.py:255 (innermost constructor.py:266) |
| yaml | 4301 digits | BARE ValueError @ lizyml/config/loader.py:255 (innermost constructor.py:266) | accepted | BARE ValueError @ lizyml/config/loader.py:255 (innermost constructor.py:266) |
