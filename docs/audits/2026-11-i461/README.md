# #461 measurements: ints above 640 digits at the user entry points (develop 2bc3ff2)

These measurements back the H-0153 Proposal. Every run below was made from the repository root on `2bc3ff23418fbdbd2964235e17f8c9bfb588831d`, with Python 3.12.3.

## Entry-point probe

    bash docs/audits/2026-09-defect-discovery/instruments/heavy.sh i461probe 3000 .venv/bin/python docs/audits/2026-11-i461/probe_entry_points.py

The probe uses three values:

- `10**640` (641 digits), which H-0153 refuses;
- `10**639` (640 digits), the control;
- `10**4300` (4301 digits).

Each value goes to each surface under three digit limits (4300, 0 and 640), with a fresh subprocess per limit. Each case has a 60 s alarm and is recorded as HANG if it runs out. The results are in `probe_entry_points.{4300,0,640}.json`, and `probe_summary.md` holds the table.

Two parts of the table do not inform the digit question:

- **Surfaces 10a and 11.** They pass `space=` with `resume=False`. That call is refused before any choice is read (`refuse_space_on_create`), so its `CONFIG_INVALID` is the same for every value.
- **Surface 14.** The schema rejects its payload for every value.

## Firing-rate replay

    bash docs/audits/2026-09-defect-discovery/instruments/heavy.sh i461v2 5400 env PYTHONPATH=docs/audits/2026-11-i461 .venv/bin/python -m pytest -q -m "" -p firing_plugin tests/

`firing_plugin.py` wraps the H-0153 entry points without changing them and records, per argument, whether the H-0153 predicate holds. It replaces `parse_space` in every module that holds it. The output is in `firing_v2.json`; the earlier `firing.json` predates the per-argument split. `summarize_firing.py firing_v2.json` prints the table.

The suite gave 24740 passed, 264 skipped and 3 failed. All 3 failures are warning-stacklevel tests, which see the wrapper's extra frame:

- `test_h0150_tune_memory_resume.py::test_the_open_round_n_trials_warning_names_the_caller`
- `test_h0150_tune_memory_resume.py::test_the_version_drift_warning_names_the_caller`
- `test_h0140_memory_warning.py::test_the_warning_points_at_the_fit_call`

The positive control is `control_tests.py`, with its output in `firing_control.json`. It counts a 641-digit value and a 641-digit key as hits, and a 640-digit value as no hit.

## Static scan

`static_scan.py` looks through the 1423 tracked text files for a run of 641 or more digits and found none (`static_scan.json`).
