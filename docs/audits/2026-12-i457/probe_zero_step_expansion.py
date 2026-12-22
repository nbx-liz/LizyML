"""#457: a zero step that no row uses, and a resume that expands the boundary.

Round 2 runs no trial. Its recorded ``effective`` learning rate gets a step of
0.0, or 0.01 as the control, and a lower bound at the best trial's value. Out
of scope for H-0154: every row is readable. Run from the repository root with
``PYTHONPATH=.``.
"""

import contextlib
import copy
import logging
import tempfile
import traceback
import warnings
from pathlib import Path

import optuna

from lizyml.core.exceptions import LizyMLError
from lizyml.tuning import read_study_lineage
from tests.test_tuning._waiting_helpers import resume, round_1, study_of

KEY = "lizyml:round:2"

warnings.simplefilter("ignore")
logging.disable(logging.CRITICAL)
optuna.logging.set_verbosity(optuna.logging.CRITICAL)

for step in (0.01, 0.0):
    for expand in (False, True):
        with tempfile.TemporaryDirectory() as tmp:
            storage, cfg = round_1(Path(tmp), storage=optuna.storages.InMemoryStorage())
            with contextlib.suppress(LizyMLError):  # no trial runs
                resume(storage, cfg, n_trials=0)
            study = study_of(storage)
            record = copy.deepcopy(study.user_attrs[KEY])
            dim = next(d for d in record["effective"] if d["name"] == "learning_rate")
            low = study.best_trial.params["learning_rate"]
            dim.update(low=["float", low], step=["float", step], log=False)
            study.set_user_attr(KEY, record)
            state = read_study_lineage(storage, "s").state
            try:
                resume(storage, cfg, n_trials=1, expand_boundary=expand)
                result = "ok"
            except LizyMLError as exc:
                result = f"{exc.code.name} {exc.context.get('reason')}"
            except Exception as exc:  # noqa: BLE001 - the outcome measured
                frame = [
                    f for f in traceback.extract_tb(exc.__traceback__) if "lizyml" in f.filename
                ][-1]
                where = f"{Path(frame.filename).name}:{frame.lineno}"
                result = f"BARE {type(exc).__name__} at {where}"
            print(f"step {step}, expand_boundary={expand} | {state} | {result}")
