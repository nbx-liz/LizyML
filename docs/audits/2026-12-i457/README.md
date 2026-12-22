# #457 measurements: stored studies with content LizyML cannot read

These measurements back the H-0154 Proposal. `lizyml/` is as on develop `70c2ec5c6b05a382a3cb3721fc955881a18a44a3`. Python 3.12.3, Optuna 5.1.0, in-memory storage. Run everything from the repository root, through `docs/audits/2026-09-defect-discovery/instruments/heavy.sh`.

| File | What it is |
|---|---|
| `probe_readers.py <limit>` | Five readers against one changed row or record field, under a digit limit. Output: `probe_readers.4300.md`, `probe_readers.640.md` |
| `probe_values.py` | Seven values under a plain, a stepped and a categorical dimension, and round keys of 4000 and 5000 digits, at limit 4300. The columns are the readers of `probe_readers.py`, in the same order. Output: `probe_values.txt` |
| `probe_records.py` | Record and attribute content other than long ints, in a closed and an open round 1, an off-grid row in a completed and an open round 2, trial values of 641 and 4301 digits stored through the storage API, and a step of zero or less in `space_arg`, `declared` and `effective`. Output: `probe_records.txt` |
| `probe_nesting.py` | Nested lists passed to the integer scan and the record decoders, on Python 3.12 and 3.10 (run with `PYTHONPATH=.`). Output: `probe_nesting.txt` |
| `probe_zero_step_expansion.py` | A stored step of zero that no row uses, with and without boundary expansion (run with `PYTHONPATH=.`). Out of scope for H-0154; tracked as #476. Output: `probe_zero_step_expansion.txt` |
| `firing_plugin.py`, `replay.py` | The proposed rules evaluated on every `classify_study` call of the whole suite, without refusing anything. Output: `firing.json` |
| `control_tests.py` | Ten pairs of a hit and a near miss, two tests that a refused record ends the reading, two that the lowest trial number decides, and one that `MemoryError` is not a hit: 12 hits and 13 misses of the plugin. Output: `firing_control.json` |

Notes:

- `probe_records.py` holds the counterexamples of rounds 1 and 2 of the Proposal review. In its open-round lines, `CONFIG_INVALID None` is the refusal of an `n_trials` that differs from the recorded one, which planning makes before the step is used; the sixth column resumes with the recorded `n_trials`.
- `probe_readers.py` lists "huge value" rows as "not built": `create_trial` refuses that categorical value with `OverflowError`. `probe_records.py` stores such a value through the storage API.
- The single hit of the replay is `test_a_claimed_template_off_the_recorded_grid_is_a`, which builds the off-grid row on purpose.
- The replay's population is the studies of the tests, not users' studies.
