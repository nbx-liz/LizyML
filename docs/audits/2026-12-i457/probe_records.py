"""#457: record and attribute content, beyond long ints, that a reader cannot read.

The counterexamples of the H-0154 Proposal review, round 1, through the five
readers of ``probe_readers.py`` (same column order). Run from the repository
root:
    .venv/bin/python docs/audits/2026-12-i457/probe_records.py
"""

import copy
import logging
import sys
import tempfile
import warnings
from pathlib import Path

sys.argv = ["probe_records", "4300"]
sys.path.insert(0, str(Path(__file__).resolve().parent))
import optuna
import probe_readers as p
from optuna.distributions import (
    CategoricalDistribution,
    FloatDistribution,
    IntDistribution,
)
from optuna.trial import TrialState, create_trial

warnings.simplefilter("ignore")
logging.disable(50)
optuna.logging.set_verbosity(50)

ROUND = "lizyml:round:1"


def _round(study, edit):
    record = copy.deepcopy(study.user_attrs[ROUND])
    edit(record)
    study.set_user_attr(ROUND, record)


def _study(study, edit):
    record = copy.deepcopy(study.user_attrs["lizyml:study"])
    edit(record)
    study.set_user_attr("lizyml:study", record)


def _numeric(record):
    return next(d for d in record["effective"] if d["kind"] == "float")


def _cycle(record):
    loop = []
    loop.append(loop)
    record["fixed"]["loop"] = loop


def _surrogate(record):
    elements = record["objective"]["elements"]
    elements[next(iter(elements))] = "\ud800"


CASES = {
    "control": lambda s: None,
    "effective step 0.0": lambda s: _round(
        s, lambda r: _numeric(r).update(step=["float", 0.0])
    ),
    "effective step -0.1": lambda s: _round(
        s, lambda r: _numeric(r).update(step=["float", -0.1])
    ),
    "dim with keys 0 and 'extra'": lambda s: _round(
        s, lambda r: _numeric(r).update({0: 1, "extra": 1})
    ),
    "lone surrogate in an element": lambda s: _study(s, _surrogate),
    "cyclic fixed": lambda s: _study(s, _cycle),
    "attribute named 7": lambda s: s.set_user_attr(7, True),
    "timeout 10**400": lambda s: _round(
        s, lambda r: r["budget"].update(timeout=["int", 10**400])
    ),
    "threshold 10**400": lambda s: _round(
        s, lambda r: r.update(boundary_threshold=["int", 10**400])
    ),
    "best_before 10**400": lambda s: _round(
        s, lambda r: r.update(best_before=["int", 10**400])
    ),
}


def _tune_as_recorded(storage, cfg):
    """The sixth column of the open lines: ``n_trials`` equal to the record's."""
    record = p.study_of(storage).user_attrs[ROUND]
    return p._tune(storage, cfg, record["budget"]["n_trials"])


def _off_grid_rows(*, completed: bool) -> None:
    """An off-grid row in the no-trial round 2, which declares the step.

    ``completed`` rewrites that round's end to ``completed`` and adds the row
    COMPLETE; otherwise the round is reopened and the row is WAITING. The
    second column of the open case is a resume with the recorded ``n_trials``.
    """
    end = "lizyml:round:2:end"
    cells = []
    for call in p.READERS.values():
        with tempfile.TemporaryDirectory() as tmp:
            storage, cfg = p.round_1(
                Path(tmp), storage=optuna.storages.InMemoryStorage()
            )
            p._declare_stepped_in_a_no_trial_round(storage, cfg)
            study = p.study_of(storage)
            study.add_trial(
                create_trial(
                    state=TrialState.COMPLETE if completed else TrialState.WAITING,
                    value=-1e9 if completed else None,
                    params={"feature_fraction": "bad"},
                    distributions={"feature_fraction": p.BAD},
                )
            )
            if completed:
                record = copy.deepcopy(study.user_attrs[end])
                record.update(status="completed", best_after=["float", -1e9])
                study.set_user_attr(end, record)
            else:
                storage._studies[study._study_id].user_attrs.pop(end)
            cells.append(p.outcome(call, storage, cfg))
    name = "completed" if completed else "open"
    print(name, "round 2 with an off-grid row |", " | ".join(cells))


def main() -> None:
    for open_round in (False, True):
        for name, change in CASES.items():
            cells = []
            readers = [*p.READERS.values()]
            if open_round:
                readers.append(_tune_as_recorded)
            for call in readers:
                with tempfile.TemporaryDirectory() as tmp:
                    storage, cfg = p.round_1(
                        Path(tmp), storage=optuna.storages.InMemoryStorage()
                    )
                    study = p.study_of(storage)
                    if open_round:
                        attrs = storage._studies[study._study_id].user_attrs
                        attrs.pop(ROUND + ":end")
                    try:
                        change(study)
                    except Exception as exc:  # noqa: BLE001
                        cells.append(f"not built: {type(exc).__name__}")
                        continue
                    cells.append(p.outcome(call, storage, cfg))
            print("open" if open_round else "closed", name, "|", " | ".join(cells))
    _off_grid_rows(completed=True)
    _off_grid_rows(completed=False)
    value = 10**640
    for label, dist in (
        ("categorical", lambda: CategoricalDistribution([value])),
        ("int", lambda: IntDistribution(0, value)),
        ("int, value outside", lambda: IntDistribution(0, 9)),
        ("float", lambda: FloatDistribution(0.0, 1.0)),
    ):
        for state in ("WAITING", "FAIL"):
            with tempfile.TemporaryDirectory() as tmp:
                storage, _ = p.round_1(
                    Path(tmp), storage=optuna.storages.InMemoryStorage()
                )
                try:
                    p.study_of(storage).add_trial(
                        create_trial(
                            state=TrialState[state],
                            params={"zz": value},
                            distributions={"zz": dist()},
                        )
                    )
                    built = "built"
                except Exception as exc:  # noqa: BLE001
                    built = f"not built: {type(exc).__name__}"
            print("641-digit value,", label, state, "|", built)


if __name__ == "__main__":
    main()
