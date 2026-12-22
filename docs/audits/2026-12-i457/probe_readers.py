"""#457: what each reader of a stored study does with content it cannot read.

One closed round (two for the off-grid rows) in in-memory storage, then one
change per case: an added row, or a rewritten study attribute. Every reader
runs on a freshly built study. Run from the repository root, once per digit
limit (4300 or 640); prints one line per (case, trial state, reader).

    .venv/bin/python docs/audits/2026-12-i457/probe_readers.py 4300
"""

from __future__ import annotations

import copy
import logging
import sys
import tempfile
import warnings
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

import optuna
from optuna.distributions import CategoricalDistribution, IntDistribution
from optuna.trial import TrialState, create_trial

from lizyml import Model
from lizyml.tuning import read_study_lineage
from tests.test_tuning._resume_helpers import fast_config, frame
from tests.test_tuning._waiting_helpers import round_1, study_of
from tests.test_tuning.test_h0152_waiting_refusals import (
    _declare_stepped_in_a_no_trial_round,
)

LIMIT = int(sys.argv[1])
sys.set_int_max_str_digits(LIMIT)
HUGE = 10**LIMIT  # one digit more than the limit
INT = IntDistribution(0, 9)
BAD = CategoricalDistribution(["bad"])

#: case -> (params, distributions, whether round 2 declares the stepped dim)
ROWS: dict[str, tuple[dict[Any, Any], dict[Any, Any], bool]] = {
    "mixed keys": ({7: 1, "unrouted": 2}, {7: INT, "unrouted": INT}, False),
    "int keys (control)": ({7: 1, 8: 2}, {7: INT, 8: INT}, False),
    "huge int key": ({HUGE: 1}, {HUGE: INT}, False),
    "off-grid value": ({"feature_fraction": "bad"}, {"feature_fraction": BAD}, True),
    "huge value": (
        {"num_leaves": HUGE},
        {"num_leaves": CategoricalDistribution([HUGE])},
        False,
    ),
}
#: case -> (attribute, field path): the field is replaced by HUGE.
RECORDS: dict[str, tuple[str, tuple[Any, ...]]] = {
    "study schema": ("lizyml:study", ("schema",)),
    "study created_at": ("lizyml:study", ("created_at",)),
    "round number": ("lizyml:round:1", ("round",)),
    "round start_trial": ("lizyml:round:1", ("start_trial",)),
    "round budget": ("lizyml:round:1", ("budget", "n_trials")),
    "round end status": ("lizyml:round:1:end", ("status",)),
}


def add_row(case: str, state: TrialState, tmp: Path) -> tuple[Any, dict[str, Any]]:
    params, distributions, stepped = ROWS[case]
    storage, cfg = round_1(tmp, storage=optuna.storages.InMemoryStorage())
    if stepped:
        _declare_stepped_in_a_no_trial_round(storage, cfg)
    study_of(storage).add_trial(
        create_trial(
            state=state,
            value=1.0 if state is TrialState.COMPLETE else None,
            params=params,
            distributions=distributions,
        )
    )
    return storage, cfg


def rewrite(case: str, tmp: Path) -> tuple[Any, dict[str, Any]]:
    key, path = RECORDS[case]
    storage, cfg = round_1(tmp, storage=optuna.storages.InMemoryStorage())
    study = study_of(storage)
    record = copy.deepcopy(study.user_attrs[key])
    inner = record
    for part in path[:-1]:
        inner = inner[part]
    assert path[-1] in inner, (case, sorted(inner))
    inner[path[-1]] = HUGE
    study.set_user_attr(key, record)
    return storage, cfg


def _tune(storage: Any, cfg: dict[str, Any], n: int) -> Any:
    return Model(cfg, data=frame()).tune(
        resume=True, storage=storage, study_name="s", n_trials=n
    )


READERS = {
    "read_study_lineage": lambda s, c: read_study_lineage(s, "s"),
    "tune n=0": lambda s, c: _tune(s, c, 0),
    "tune n=1": lambda s, c: _tune(s, c, 1),
    "estimate n=1": lambda s, c: Model(c, data=frame()).estimate_tune_memory(
        resume=True, storage=s, study_name="s", n_trials=1
    ),
    "restore": lambda s, c: Model(c, data=frame()).restore_tuning(
        storage=s, study_name="s"
    ),
}


def outcome(call: Any, storage: Any, cfg: dict[str, Any]) -> str:
    try:
        result = call(storage, cfg)
    except Exception as exc:  # noqa: BLE001 - the outcome is what is measured
        tb = exc.__traceback__
        while tb is not None and tb.tb_next is not None:
            tb = tb.tb_next
        assert tb is not None
        where = f"{Path(tb.tb_frame.f_code.co_filename).name}:{tb.tb_lineno}"
        code = getattr(exc, "code", None)
        if code is None:
            return f"BARE {type(exc).__name__} at {where}"
        context = exc.context  # type: ignore[attr-defined]
        why = context.get("state") or context.get("reason") or context.get("status")
        try:
            repr(exc)
        except ValueError:
            return f"{code.name} {why}, but its repr raises ValueError"
        return f"{code.name} {why}"
    return str(getattr(result, "state", None) or "ok")


def main() -> None:
    warnings.simplefilter("ignore")
    logging.disable(logging.CRITICAL)
    optuna.logging.set_verbosity(optuna.logging.CRITICAL)
    print(f"optuna {optuna.__version__}, Python {sys.version.split()[0]}, {LIMIT=}")
    print("| Case | Trial state | " + " | ".join(READERS) + " |")
    print("|---|---|" + "---|" * len(READERS))
    states = ("WAITING", "RUNNING", "FAIL", "PRUNED", "COMPLETE")
    cases = [(c, TrialState[s]) for c in ROWS for s in states]
    for case, state in [*cases, *((c, None) for c in RECORDS), ("none", None)]:
        cells = []
        for call in READERS.values():
            with tempfile.TemporaryDirectory() as tmp:
                try:
                    if state is not None:
                        built = add_row(case, state, Path(tmp))
                    elif case in RECORDS:
                        built = rewrite(case, Path(tmp))
                    else:
                        built = round_1(
                            Path(tmp),
                            storage=optuna.storages.InMemoryStorage(),
                            cfg=fast_config(n_trials=2),
                        )
                except Exception as exc:  # noqa: BLE001 - shown, not hidden
                    cells.append(f"(not built: {type(exc).__name__})")
                    continue
                cells.append(outcome(call, *built))
        name = state.name if state is not None else "-"
        print(f"| {case} | {name} | " + " | ".join(cells) + " |")


if __name__ == "__main__":
    main()
