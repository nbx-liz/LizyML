"""#457: values of each dimension kind, and round keys with many digits.

Run from the repository root:
    .venv/bin/python docs/audits/2026-12-i457/probe_values.py
"""
import sys
import tempfile
from pathlib import Path

sys.argv = ["probe_values", "4300"]
sys.path.insert(0, str(Path(__file__).resolve().parent))
import warnings, logging
import probe_readers as p
import optuna, pytest
from optuna.distributions import CategoricalDistribution as C, FloatDistribution as F
from optuna.trial import TrialState, create_trial
from lizyml.core.exceptions import LizyMLError
from tests.test_tuning._waiting_helpers import resume
from tests.test_tuning.test_h0152_waiting_refusals import space_of

warnings.simplefilter("ignore"); logging.disable(50); optuna.logging.set_verbosity(50)


def declared(tmp, dim):
    storage, cfg = p.round_1(tmp, storage=optuna.storages.InMemoryStorage())
    space = space_of(cfg); space["feature_fraction"] = dim
    with pytest.raises(LizyMLError):
        resume(storage, cfg, n_trials=0, space=space)
    return storage, cfg


PLAIN = {"type": "float", "low": 0.5, "high": 1.0}
STEP = dict(PLAIN, step=0.1)
CAT = {"type": "categorical", "choices": [0.5, 0.6]}
VALUES = {"str": "bad", "numstr": "0.6", "none": None, "bool": True, "inf": float("inf"), "nan": float("nan"), "outside": 7.0}
for dn, dim in (("plain", PLAIN), ("step", STEP), ("cat", CAT)):
    for vn, v in VALUES.items():
        for st in ("FAIL", "COMPLETE"):
            cells = []
            for rn, call in p.READERS.items():
                with tempfile.TemporaryDirectory() as t:
                    s, c = declared(Path(t), dim)
                    try:
                        p.study_of(s).add_trial(create_trial(state=TrialState[st], value=-1e9 if st == "COMPLETE" else None, params={"feature_fraction": v}, distributions={"feature_fraction": C([v])}))
                    except Exception as e:
                        cells.append("notbuilt " + type(e).__name__); continue
                    cells.append(p.outcome(call, s, c))
            print(dn, vn, st, "|", " | ".join(cells))
for digits in (4000, 5000):
    cells = []
    for rn, call in p.READERS.items():
        with tempfile.TemporaryDirectory() as t:
            s, c = p.round_1(Path(t), storage=optuna.storages.InMemoryStorage())
            p.study_of(s).set_user_attr("lizyml:round:" + "1" * digits, {})
            cells.append(p.outcome(call, s, c))
    print("key", digits, "|", " | ".join(cells))
