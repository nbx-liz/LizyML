# #457 measurements: stored studies with content LizyML cannot read

These measurements back the H-0154 Proposal. `lizyml/` is as on develop `70c2ec5c6b05a382a3cb3721fc955881a18a44a3`. Python 3.12.3, Optuna 5.1.0, in-memory storage. Run everything from the repository root, through `docs/audits/2026-09-defect-discovery/instruments/heavy.sh`.

| File | What it is |
|---|---|
| `probe_readers.py <limit>` | Five readers against one changed row or record field, under a digit limit. Output: `probe_readers.4300.md`, `probe_readers.640.md` |
| `probe_values.py` | Seven values under a plain, a stepped and a categorical dimension, and round keys of 4000 and 5000 digits, at limit 4300. The columns are the readers of `probe_readers.py`, in the same order. Output: `probe_values.txt` |
| `firing_plugin.py`, `replay.py` | The proposed rules evaluated on every `classify_study` call of the whole suite, without refusing anything. Output: `firing.json` |
| `control_tests.py` | Four positive and four negative controls of the plugin. Output: `firing_control.json` |

Notes:

- `probe_readers.py` lists "huge value" rows as "not built": Optuna refuses that categorical value with `OverflowError` before LizyML sees it.
- The single hit of the replay is `test_a_claimed_template_off_the_recorded_grid_is_a`, which builds the off-grid row on purpose.
- The replay's population is the studies of the tests, not users' studies.
