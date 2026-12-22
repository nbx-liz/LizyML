# #461 measurements: ints above 640 digits at the user entry points (develop 2bc3ff2)

These measurements back the H-0153 Proposal. `lizyml/` is as on develop `2bc3ff23418fbdbd2964235e17f8c9bfb588831d`; the replays ran on the branch heads (v3 on `c11ebfd`, v4 on `4a55032`, v5 on `a9b7385` with the loop round 4 remedy), all with Python 3.12.3 and run from the repository root.

## Entry-point probe

    bash docs/audits/2026-09-defect-discovery/instruments/heavy.sh i461probe 3000 .venv/bin/python docs/audits/2026-11-i461/probe_entry_points.py

The probe uses three values:

- `10**640` (641 digits), which H-0153 refuses;
- `10**639` (640 digits), the control;
- `10**4300` (4301 digits).

Each value goes to each surface under three digit limits (4300, 0 and 640), with a fresh subprocess per limit. Each case has a 60 s alarm and is recorded as HANG if it runs out. The results are in `probe_entry_points.{4300,0,640}.json`, and `probe_summary.md` holds the table.

Two parts of the table do not inform the digit question:

- **Surfaces 10a and 11.** They pass `space=` with `resume=False`. `parse_space` reads the choices first (`lizyml/core/_tune_planning.py:160`), and the create refusal (`refuse_space_on_create`, `:163`) comes after it. Those rows therefore show the create refusal, which is the same `CONFIG_INVALID` for every value, not a choice sink.
- **Surface 14.** The payloads pass schema admission and reach the metric and calibrator code, which refuses them for every value, 10**639 included, on grounds unrelated to size (`probe_surface14.py`):
  - 14a (`precision_at_k`, `k`): `lizyml/metrics/registry.py:206`, "k must be in [1, 100]" (the probe's regression task also makes `k=3` fail, with `UNSUPPORTED_METRIC` at `registry.py:241`, but that check runs after the range check, so a huge `k` is refused by the range);
  - 14b (`platt`, `max_iter`): `lizyml/calibration/_optimizer.py:129`, "'max_iter' is not an accepted setting".

  The rows say nothing about how a size-unbounded value would be handled there.
- **Surfaces 4a and 4b are superseded.** They formatted the int with an f-string before `load_config` ran, so their bare errors came from the probe. See the path probe below.

## Path probe (`load_config(path)`, supersedes 4a and 4b)

    .venv/bin/python docs/audits/2026-11-i461/probe_load_config_path.py

The literal is built from strings (`'1' + '0' * (digits - 1)`) and written into `model.params.max_depth` of a .json and a .yaml file; `lizyml.load_config(path)` runs under limits 4300, 0 and 640 in a fresh subprocess each, for 640, 641 and 4301 digits. Results: `probe_load_config_path.json` and the table appended to `probe_summary.md`.

- At 640 digits every limit accepts it, for both formats.
- At 641 digits the limit-640 run fails with a bare `ValueError`, at `lizyml/config/loader.py:253` (json) and `:255` (yaml). The limits 4300 and 0 accept it.
- At 4301 digits, limits 4300 and 640 fail the same way, and limit 0 accepts it.

## Firing-rate replay

    bash docs/audits/2026-09-defect-discovery/instruments/heavy.sh i461v2 5400 env PYTHONPATH=docs/audits/2026-11-i461 .venv/bin/python -m pytest -q -m "" -p firing_plugin tests/

`firing_plugin.py` wraps the H-0153 entry points without changing them and records, per argument, whether the H-0153 predicate holds. It replaces `parse_space` in every module that holds it. The output is in `firing_v2.json`; the earlier `firing.json` predates the per-argument split. `summarize_firing.py firing_v2.json` prints the table.

The suite gave 24740 passed, 264 skipped and 3 failed. All 3 failures are warning-stacklevel tests, which see the wrapper's extra frame; they pass without the plugin (the coordinator ran them: 3 passed):

- `test_h0150_tune_memory_resume.py::test_the_open_round_n_trials_warning_names_the_caller`
- `test_h0150_tune_memory_resume.py::test_the_version_drift_warning_names_the_caller`
- `test_h0140_memory_warning.py::test_the_warning_points_at_the_fit_call`

The positive control is `control_tests.py`, with its output in `firing_control.json`. It counts a 641-digit value and a 641-digit key as hits, and a 640-digit value as no hit.

## Replay v3: the proposed predicate at the proposed guard sites

**Superseded by Replay v4 below for the H-0153 headline** (the owner ruling of #461 issuecomment-7280474475 narrowed the walk to exact built-in types). The v3 text stays as the record of the subclass-aware walk.

    bash docs/audits/2026-09-defect-discovery/instruments/heavy.sh i461v3 5400 env PYTHONPATH=docs/audits/2026-11-i461 .venv/bin/python -m pytest -q -m "" -p firing_plugin_v3 tests/

`firing_plugin_v3.py` wraps only the entry of `Model.tune`, `Model.estimate_tune_memory` and `Model.restore_tuning`. At each call it checks every bound argument except `self`, `data` and `memory_budget_bytes`, plus `self._cfg.model_dump()` as root `config`. The walk is the proposed one: type-exact dispatch through `issubclass` and the base-class slots (`int.__abs__`, `dict.items`, `list`/`tuple`/`set`/`frozenset.__iter__`), an iterative stack and a visited set by id, with no `isinstance` and no `model_dump` inside it. A walk that raises would be recorded as `walk_error` (there were none). It also wraps `lizyml.config.loader._read_raw` to count path-source `load_config` calls and the `ValueError`s they raise. Output: `firing_v3.json`; `summarize_firing_v3.py` prints it.

Result: 2 failed, 24742 passed, 264 skipped. The 2 failures are the `test_h0150_tune_memory_resume.py` stacklevel tests named above (the `test_h0140` one passes here because v3 does not wrap `Model.fit`).

- `Model.tune`: 1862 calls in 1242 tests; 1 hit, on root `config`, in `test_i458_config_space_codec.py::test_a_resumed_config_space_with_a_huge_int_is_config_invalid`.
- `Model.estimate_tune_memory`: 88 calls in 82 tests; 0 hits.
- `Model.restore_tuning`: 39 calls in 39 tests; 0 hits.
- The `test_h0150_tune_budget.py` hits of v2 do not recur, because they were on `memory_budget_bytes`, which is excluded.
- `load_config` with a path source: 13 calls in 12 tests; 0 raised `ValueError`.

Controls (`control_tests_v3.py`, output `firing_control_v3.json`, 9 passed): a 10**640 `max_depth` through `estimate_tune_memory`, a 10**640 `boundary_threshold`, a 10**640 choice in `space`, a hostile `int` subclass with `__abs__ = None` holding 10**640, a negative 10**640 inside a nested `frozenset`, and a 10**640 `study_name` of `restore_tuning` are hits. A 10**639 `max_depth` and a 10**639 choice are misses, and `memory_budget_bytes=10**640` is not checked.

## Replay v4 (exact built-in types)

**Superseded by Replay v5 below for the H-0153 headline** (owner round-3 ruling, #461 issuecomment-7281479011: no `model_dump`, the config is walked through its raw fields). The v4 text stays as the record.

    bash docs/audits/2026-09-defect-discovery/instruments/heavy.sh i461v4 5400 env PYTHONPATH=docs/audits/2026-11-i461 .venv/bin/python -m pytest -q -m "" -p firing_plugin_v4 tests/

`firing_plugin_v4.py` is v3 with the walk restricted to exact types. `bool` is never a hit; `int` is a hit iff `abs >= 10**640`; `dict` (key, then value), `list`, `tuple`, `set` and `frozenset` are entered through their own `__iter__`; every other type, every subclass included, is not entered. Objects met whose type is outside {int, bool, str, float, NoneType, dict, list, tuple, set, frozenset} are counted by type name as `opaque` (not a hit). Root `config` is `self._cfg.model_dump()` only when `type(self._cfg) is LizyMLConfig`, otherwise `config_not_exact` is recorded. The `_read_raw` wrapper is dropped. Output: `firing_v4.json`; `summarize_firing_v4.py` prints it.

Result: 2 failed (the two `test_h0150_tune_memory_resume.py` stacklevel tests), 24742 passed, 264 skipped; walk errors 0; `config_not_exact` 0.

- `Model.tune`: 1862 calls in 1242 tests; 1 hit, root `config`, `test_i458_config_space_codec.py::test_a_resumed_config_space_with_a_huge_int_is_config_invalid`.
- `Model.estimate_tune_memory`: 88 calls in 82 tests; 0 hits.
- `Model.restore_tuning`: 39 calls in 39 tests; 0 hits.
- Opaque objects, all in `Model.tune` (none reached a hit): `storage` InMemoryStorage 32 and RDBStorage 6; `progress_callback` function 5 and builtin_function_or_method 9; `space` Decimal, Fraction, bytes, float64, generator, ndarray, range, mappingproxy 1 each and longdouble 2 (bool 3 is numpy `bool_`, whose `__name__` is `bool`); `config` Decimal, SerializationIterator, bytes, float32, int64, ndarray, range, str_ 1 each, float64 2, longdouble 2 (bool 4, also numpy `bool_`).

Controls (`control_tests_v4.py`, `firing_control_v4.json`, 14 passed): an exact-dict `space` choice of 10**640, a negative 10**640 choice, a nested `frozenset`, `boundary_threshold=10**640`, a 10**640 `max_depth` through `estimate_tune_memory` and a 10**640 `study_name` on `restore_tuning` are hits. A 10**639 value and a negative 10**639 are misses, `True` is not a hit, `memory_budget_bytes=10**640` is excluded, an `int` subclass holding 10**640 is a miss (counted opaque), a `MappingProxyType` space holding it is a miss (counted opaque), and a `LizyMLConfig` subclass Model records `config_not_exact`.

## Replay v5 (raw config fields)

    HEAVY_THREADS=2 bash docs/audits/2026-09-defect-discovery/instruments/heavy.sh i461v5 5400 .venv/bin/python docs/audits/2026-11-i461/replay_v5.py <work-dir>

`replay_v5.py` runs the suite with `-p firing_plugin_v5` in three concurrent shards, each test file in exactly one, and adds the counts. A first, unsharded run on `14b6811` gave the same counts. The plugin then changed in one place, after the delta check of loop round 4: it keeps a type name only when it is exactly a `str`, and never calls `str()` on it.

`firing_plugin_v5.py` is v4 with two changes. First, root `config` is `self._cfg` itself (when `type(self._cfg) is LizyMLConfig`), with no `model_dump`: a class of `SCHEMA_TYPES` (the 24 `BaseModel` classes defined in `lizyml.config.schema`, matched by identity) is entered through `dict.items(object.__getattribute__(x, "__dict__"))`. Second, every type test is by identity against fixed tuples (no set membership, no `t.__name__`); opaque type names are read through `type.__dict__["__name__"]` with an `<unnamed>` fallback. Output: `firing_v5.json`; `summarize_firing_v5.py` prints it.

Result: 2 failed (the two `test_h0150_tune_memory_resume.py` stacklevel tests), 24742 passed, 264 skipped; walk errors 0; `config_not_exact` 0.

- `Model.tune`: 1862 calls in 1242 tests; 1 hit, root `config`, `test_i458_config_space_codec.py::test_a_resumed_config_space_with_a_huge_int_is_config_invalid`.
- `Model.estimate_tune_memory`: 88 calls in 82 tests; 0 hits.
- `Model.restore_tuning`: 39 calls in 39 tests; 0 hits.
- `space` was checked 320 times (318 in `Model.tune`, 2 in `estimate_tune_memory`); 0 hits.
- Schema models entered: 22349 (`tune`), 1057 (`estimate_tune_memory`), 466 (`restore_tuning`).
- Opaque objects: as in v4 (storage, progress_callback, numpy and stdlib scalars), with one difference under `config`: v5 meets `Fraction`, `NotAFloat` and `generator` there and no longer meets `SerializationIterator`, which `model_dump()` had made.

Controls (`control_tests_v5.py`, `firing_control_v5.json`, 21 passed, 11 of them hits): v4's 14, plus a raw `inner_valid = 10**640` set after construction (hit, no walk error), a hostile-metaclass object with raising `__hash__` and `__getattribute__` (miss, counted opaque, no walk error), a dict space with tuple key `(10**640,)` (hit), a tuple key `(ReprRaises(),)` with a 10**640 value (hit, no walk error), an opaque object whose type name is a `str` subclass with a raising `__str__`, met before a 10**640 value (hit, counted `<unnamed>`), a `bytes` key with a 10**640 value (hit), and a 10**640 assigned to the private attribute `_inner_valid_explicit` (miss, outside the promise, #465). Nine `Model.tune` controls hit in the run.

## Static scan

`static_scan.py` looks through the 1423 tracked text files for a run of 641 or more digits and found none (`static_scan.json`).
