# #482 measurements: a continued stored study repeats its startup trials (develop fcc54a9)

These back the H-0156 Proposal. `lizyml/` is as on develop
`fcc54a919fd59aeaea9185801740cc0c662561db`; Python 3.12.3. `candidate.py`
applies the proposed rule inside the measuring process only.

| File | What it is |
|---|---|
| `candidate.py` | The three seed rules compared (`current`, `started` = H-0156, `all`), and the pytest plugin that applies one |
| `probe_model.py`, `model-*.txt` | Repeated trials through `Model.tune`, `Model.restore_tuning` and `Tuner.tune` on SQLite, for each Optuna version |
| `probe_seed.py`, `seed-*.txt` | The seed of the sampler each public call draws with, and what a refused `resume=False` reads |
| `probe_sampler.py`, `sampler-*.txt` | The sampler alone with a synthetic objective, and the rejected alternative that replays the stored trials |
| `probe_quality.py`, `quality.txt` | The best value of that objective after a stop, paired by seed |
| `run_probes.sh` | Runs each part; its header has the arguments |

Run from the repository root:

    bash docs/audits/2026-09-defect-discovery/instruments/heavy.sh <label> <timeout> \
        bash docs/audits/2026-12-i482/run_probes.sh <part> <output-dir> ...

A repeat is a trial whose parameters equal those of an earlier trial of the
study. In the state strings, `C` is COMPLETE and `F` is FAIL. Trial numbers start
at 0. A process death is simulated by an exception that is not an `Exception`,
raised inside the objective.

## Limits

- The scripts patch the process, not the source. The rule is applied in
  `Tuner.tune` right after its direction check. In `restore_tuning` a wrapper adds a
  stack frame.
- One seed (0 for `Model`, 42 for `Tuner`) and one space of two continuous dimensions in `probe_model.py`; ten
  seeds in `probe_sampler.py`.
- The effect on the best value is measured on the synthetic objective only, not
  on the metric of a trained model.
- Optuna 3.1.0 ran with the other packages of the current lock file, plus
  `cmaes`, which it imports.

## Existing tests under the proposed rule

`run_probes.sh suite` runs every test file that names a storage or a study with
the rule applied, in four shards:

- `817 passed, 2 skipped, 69 warnings in 162.92s (0:02:42)`
- `1 failed, 478 passed, 85 warnings in 124.40s (0:02:04)`
- `809 passed, 10 warnings in 232.33s (0:03:52)`
- `553 passed, 13 warnings in 160.90s (0:02:40)`

The rule was applied to 1638 loads of a stored study (memory estimates included) and
changed the seed in 1619 of them. The one failure is
`test_the_version_drift_warning_names_the_caller`, which checks the file a warning
points at. The plugin's wrapper adds a stack frame, so the warning names
`candidate.py`. The test fails the same way under `SEED_RULE=current` and passes
without the plugin. The rule for `Tuner.tune` was then applied from a wrapper around
the method; it moved behind the direction check later, and the test files that call
`Tuner` with a storage were run again:

- `1148 passed, 18 warnings in 41.70s` (six files, and `tests/test_docs`)
