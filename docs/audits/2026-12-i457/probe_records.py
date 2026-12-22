"""#457: record and attribute content, beyond long ints, that a reader cannot read.

The counterexamples of the H-0154 Proposal review, rounds 1 and 2, through the five
readers of ``probe_readers.py`` (same column order). Run from the repository
root:
    .venv/bin/python docs/audits/2026-12-i457/probe_records.py
"""

import contextlib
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
from optuna.distributions import CategoricalDistribution
from optuna.trial import TrialState, create_trial

from lizyml.core.exceptions import LizyMLError
from tests.test_tuning._waiting_helpers import resume
from tests.test_tuning.test_h0152_waiting_refusals import space_of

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
    "effective grid past the float range": lambda s: _round(
        s,
        lambda r: _numeric(r).update(
            low=["float", -1.7e308],
            high=["float", -1e308],
            step=["float", -1e308],
            log=False,
        ),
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


def _long_values(digits):
    """A value of *digits* digits, stored through the storage API in a new dimension.

    ``create_trial`` refuses it (``OverflowError``); ``set_trial_param`` with
    the internal index of a categorical choice does not.
    """
    value = 10 ** (digits - 1)
    for state in ("WAITING", "FAIL"):
        try:
            create_trial(
                state=TrialState[state],
                params={"zz": value},
                distributions={"zz": CategoricalDistribution([value])},
            )
            built = "built"
        except OverflowError:
            built = "not built: OverflowError"
        print(f"create_trial with a {digits}-digit value,", state, "|", built)
    dims = {
        "feature_fraction": {"type": "float", "low": 0.5, "high": 1.0},
        "min_data_in_leaf_ratio": {
            "type": "float",
            "low": 0.01,
            "high": 0.2,
            "category": "smart",
        },
    }
    for name, plain in dims.items():
        for step in (None, 0.01):
            cells = []
            for call in p.READERS.values():
                with tempfile.TemporaryDirectory() as tmp:
                    storage, cfg = p.round_1(
                        Path(tmp), storage=optuna.storages.InMemoryStorage()
                    )
                    space = space_of(cfg)
                    space[name] = {**plain, **({"step": step} if step else {})}
                    with contextlib.suppress(LizyMLError):  # no trial runs
                        resume(storage, cfg, n_trials=0, space=space)
                    study = p.study_of(storage)
                    assert "lizyml:round:2:end" in study.user_attrs
                    trial_id = study._storage.create_new_trial(study._study_id)
                    study._storage.set_trial_param(
                        trial_id, name, 0, CategoricalDistribution([value])
                    )
                    study._storage.set_trial_state_values(trial_id, TrialState.FAIL)
                    cells.append(p.outcome(call, storage, cfg))
            print(f"{digits}-digit value, {name}, step {step} |", " | ".join(cells))


def _steps_by_field():
    """A step of zero or less in each field that records dimensions."""
    for field in ("space_arg", "declared", "effective"):
        for step in (0.0, -0.1):

            def edit(record, field=field, step=step):
                target = record
                if field == "space_arg":
                    target = record["declaration"]
                    target["source"] = "space_arg"
                    target["space_arg"] = copy.deepcopy(record["declared"])
                dim = next(d for d in target[field] if d["kind"] == "float")
                dim["step"] = ["float", step]

            cells = []
            for call in p.READERS.values():
                with tempfile.TemporaryDirectory() as tmp:
                    storage, cfg = p.round_1(
                        Path(tmp), storage=optuna.storages.InMemoryStorage()
                    )
                    _round(p.study_of(storage), edit)
                    cells.append(p.outcome(call, storage, cfg))
            print(f"step {step} in {field} |", " | ".join(cells))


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
    _long_values(641)
    _long_values(4301)
    _steps_by_field()

if __name__ == "__main__":
    main()
