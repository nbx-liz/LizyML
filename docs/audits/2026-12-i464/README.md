# #464 measurements: seeds outside `0 .. 2**32 - 1` (develop a50de31)

These back the H-0155 Proposal. `lizyml/` is as on develop
`a50de31699f829de298cb0259d89b66afc588161`; Python 3.12.3; run from the
repository root.

## What each entry point does today

    PYTHONPATH=. bash docs/audits/2026-09-defect-discovery/instruments/heavy.sh probe464 300 .venv/bin/python docs/audits/2026-12-i464/probe_seeds.py

The output is `probe_seeds.txt`: one line per surface and seed. The digests are
of the OOF predictions and compare runs within one file only. The last section
trains with LightGBM alone and shows which seeds give the same model there.

## How often the check would refuse a call

    HEAVY_THREADS=2 bash docs/audits/2026-09-defect-discovery/instruments/heavy.sh replay464 5400 bash docs/audits/2026-12-i464/run_replay.sh <output-dir>

`replay_seed_entries.py` applies the complete condition of H-0155 to every call
the test suite makes into the five entry points. `replay_seed_entries.json` is
the sum of the three shards: 9 of 6264 calls would be refused. 3 calls
are under `unread`: a signature test of H-0153 calls the methods with a bare
`object()` as the config, which the check skips. The shards ended with:

- `5985 passed, 10 skipped, 197 warnings in 413.64s (0:06:53)`
- `3498 passed, 9 skipped, 174 warnings in 140.10s (0:02:20)`
- `15728 passed, 247 skipped, 655 warnings in 217.04s (0:03:37)`

All 9 are H-0153 tests that put a 641-digit `int` in `training.seed` of a tune
call. The H-0153 check runs first and refuses them already, so the new check
would refuse no call that the suite makes today.

`control_replay.py` is the positive control. It makes 25 calls, five kinds of
bad seed in each entry point, and the plugin counted all 25 as refused.
