# #464 measurements: seeds outside `0 .. 2**32 - 1` (develop a50de31)

These back the H-0155 Proposal. `lizyml/` is as on develop
`a50de31699f829de298cb0259d89b66afc588161`; Python 3.12.3. Run every command
from the repository root, through
`bash docs/audits/2026-09-defect-discovery/instruments/heavy.sh <label> <timeout>`,
with `PYTHONPATH=docs/audits/2026-12-i464:.`.

| File | What it is |
|---|---|
| `probe_seeds.py`, `probe_seeds.txt` | What each field and entry point does today with seven seeds |
| `probe_acceptance.py`, `probe_acceptance.txt` | The result on the base of the acceptance cases, and what each call leaves |
| `seed_rule.py` | The rule of H-0155 as the replay applies it |
| `replay_seed_entries.py`, `run_replay.sh`, `replay_seed_entries.json` | How often that rule would refuse a call of the test suite |
| `control_replay.py` | Positive and negative controls: each asserts the decision recorded for its call |

The eight-digit digests in the probe outputs are of the OOF predictions and
compare runs within one file only. The last section of `probe_seeds.txt` trains
with LightGBM alone and compares the text of the models up to the section that
lists the parameters, which holds the header and the trees.

## Replay

    HEAVY_THREADS=2 bash .../heavy.sh replay464 5400 bash docs/audits/2026-12-i464/run_replay.sh <output-dir>

0 of 6264 calls would be refused. 9 more calls break
both this rule and that of H-0153: tests of H-0153 put a 641-digit `int` in
`training.seed` of a tune call. The check of H-0153 runs first and refuses them
already, so they are an overlap, not all that H-0153 refuses. A
`split.random_state` of `None` inherits `training.seed` and is not judged. 3 calls come from a signature test of H-0153 that uses a bare
`object()` as the config, which the check skips. The three shards ended with:

- `5985 passed, 10 skipped, 197 warnings in 558.46s (0:09:18)`
- `3498 passed, 9 skipped, 174 warnings in 148.37s (0:02:28)`
- `15729 passed, 247 skipped, 655 warnings in 289.77s (0:04:49)`
