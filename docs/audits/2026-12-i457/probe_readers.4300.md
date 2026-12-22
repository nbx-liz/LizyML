optuna 5.1.0, Python 3.12.3, LIMIT=4300
| Case | Trial state | read_study_lineage | tune n=0 | tune n=1 | estimate n=1 | restore |
|---|---|---|---|---|---|---|
| mixed keys | WAITING | BARE TypeError at lineage.py:332 | BARE TypeError at lineage.py:332 | CONFIG_INVALID waiting_trial_outside_round | BARE TypeError at lineage.py:332 | BARE TypeError at lineage.py:332 |
| mixed keys | RUNNING | BARE TypeError at lineage.py:332 | BARE TypeError at lineage.py:332 | BARE TypeError at lineage.py:332 | BARE TypeError at lineage.py:332 | BARE TypeError at lineage.py:332 |
| mixed keys | FAIL | BARE TypeError at lineage.py:332 | BARE TypeError at lineage.py:332 | BARE TypeError at lineage.py:332 | BARE TypeError at lineage.py:332 | BARE TypeError at lineage.py:332 |
| mixed keys | PRUNED | BARE TypeError at lineage.py:332 | BARE TypeError at lineage.py:332 | BARE TypeError at lineage.py:332 | BARE TypeError at lineage.py:332 | BARE TypeError at lineage.py:332 |
| mixed keys | COMPLETE | BARE TypeError at lineage.py:332 | BARE TypeError at lineage.py:332 | BARE TypeError at lineage.py:332 | BARE TypeError at lineage.py:332 | BARE TypeError at lineage.py:332 |
| int keys (control) | WAITING | inconsistent | CONFIG_INVALID inconsistent | CONFIG_INVALID waiting_trial_outside_round | CONFIG_INVALID inconsistent | CONFIG_INVALID inconsistent |
| int keys (control) | RUNNING | inconsistent | CONFIG_INVALID inconsistent | CONFIG_INVALID inconsistent | CONFIG_INVALID inconsistent | CONFIG_INVALID inconsistent |
| int keys (control) | FAIL | inconsistent | CONFIG_INVALID inconsistent | CONFIG_INVALID inconsistent | CONFIG_INVALID inconsistent | CONFIG_INVALID inconsistent |
| int keys (control) | PRUNED | inconsistent | CONFIG_INVALID inconsistent | CONFIG_INVALID inconsistent | CONFIG_INVALID inconsistent | CONFIG_INVALID inconsistent |
| int keys (control) | COMPLETE | inconsistent | CONFIG_INVALID inconsistent | CONFIG_INVALID inconsistent | CONFIG_INVALID inconsistent | CONFIG_INVALID inconsistent |
| huge int key | WAITING | BARE ValueError at lineage.py:334 | BARE ValueError at lineage.py:334 | CONFIG_INVALID waiting_trial_outside_round | BARE ValueError at lineage.py:334 | BARE ValueError at lineage.py:334 |
| huge int key | RUNNING | BARE ValueError at lineage.py:334 | BARE ValueError at lineage.py:334 | BARE ValueError at lineage.py:334 | BARE ValueError at lineage.py:334 | BARE ValueError at lineage.py:334 |
| huge int key | FAIL | BARE ValueError at lineage.py:334 | BARE ValueError at lineage.py:334 | BARE ValueError at lineage.py:334 | BARE ValueError at lineage.py:334 | BARE ValueError at lineage.py:334 |
| huge int key | PRUNED | BARE ValueError at lineage.py:334 | BARE ValueError at lineage.py:334 | BARE ValueError at lineage.py:334 | BARE ValueError at lineage.py:334 | BARE ValueError at lineage.py:334 |
| huge int key | COMPLETE | BARE ValueError at lineage.py:334 | BARE ValueError at lineage.py:334 | BARE ValueError at lineage.py:334 | BARE ValueError at lineage.py:334 | BARE ValueError at lineage.py:334 |
| off-grid value | WAITING | failed | BARE ValueError at magnitude.py:74 | CONFIG_INVALID waiting_trial_outside_round | BARE ValueError at magnitude.py:74 | TUNING_FAILED failed |
| off-grid value | RUNNING | failed | BARE ValueError at magnitude.py:74 | BARE ValueError at magnitude.py:74 | BARE ValueError at magnitude.py:74 | TUNING_FAILED failed |
| off-grid value | FAIL | failed | BARE ValueError at magnitude.py:74 | BARE ValueError at magnitude.py:74 | BARE ValueError at magnitude.py:74 | TUNING_FAILED failed |
| off-grid value | PRUNED | failed | BARE ValueError at magnitude.py:74 | BARE ValueError at magnitude.py:74 | BARE ValueError at magnitude.py:74 | TUNING_FAILED failed |
| off-grid value | COMPLETE | failed | BARE ValueError at magnitude.py:74 | BARE ValueError at magnitude.py:74 | BARE ValueError at magnitude.py:74 | TUNING_FAILED failed |
| huge value | WAITING | (not built: OverflowError) | (not built: OverflowError) | (not built: OverflowError) | (not built: OverflowError) | (not built: OverflowError) |
| huge value | RUNNING | (not built: OverflowError) | (not built: OverflowError) | (not built: OverflowError) | (not built: OverflowError) | (not built: OverflowError) |
| huge value | FAIL | (not built: OverflowError) | (not built: OverflowError) | (not built: OverflowError) | (not built: OverflowError) | (not built: OverflowError) |
| huge value | PRUNED | (not built: OverflowError) | (not built: OverflowError) | (not built: OverflowError) | (not built: OverflowError) | (not built: OverflowError) |
| huge value | COMPLETE | (not built: OverflowError) | (not built: OverflowError) | (not built: OverflowError) | (not built: OverflowError) | (not built: OverflowError) |
| study schema | - | BARE ValueError at lineage_records.py:223 | BARE ValueError at lineage_records.py:223 | BARE ValueError at lineage_records.py:223 | BARE ValueError at lineage_records.py:223 | BARE ValueError at lineage_records.py:223 |
| study created_at | - | BARE ValueError at tuning_codec.py:168 | BARE ValueError at tuning_codec.py:168 | BARE ValueError at tuning_codec.py:168 | BARE ValueError at tuning_codec.py:168 | BARE ValueError at tuning_codec.py:168 |
| round number | - | BARE ValueError at lineage.py:309 | BARE ValueError at lineage.py:309 | BARE ValueError at lineage.py:309 | BARE ValueError at lineage.py:309 | BARE ValueError at lineage.py:309 |
| round start_trial | - | BARE ValueError at lineage.py:328 | BARE ValueError at lineage.py:328 | BARE ValueError at lineage.py:328 | BARE ValueError at lineage.py:328 | BARE ValueError at lineage.py:328 |
| round budget | - | completed | TUNING_FAILED failed | ok | ok | ok |
| round end status | - | BARE ValueError at lineage_records.py:155 | BARE ValueError at lineage_records.py:155 | BARE ValueError at lineage_records.py:155 | BARE ValueError at lineage_records.py:155 | BARE ValueError at lineage_records.py:155 |
| none | - | completed | TUNING_FAILED failed | ok | ok | ok |
