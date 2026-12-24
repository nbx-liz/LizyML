"""#464 / H-0155: the base result of each acceptance case of the Proposal.

    PYTHONPATH=docs/audits/2026-12-i464:. python \
        docs/audits/2026-12-i464/probe_acceptance.py > probe_acceptance.txt

``left`` says what the call left: run directories of ``fit``, or whether the
storage file exists after a tune-family call on a new path.
"""

from __future__ import annotations

import logging
import sys
import tempfile
import warnings
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import optuna
from probe_seeds import (
    BIN,
    GROUPS,
    KFOLD,
    REG,
    TIME,
    cfg,
    fit,
    isotonic,
    outcome,
    stored,
)
from seed_rule import ENTRY_POINTS

from lizyml import Model

SPELLINGS = ("seed", "random_state", "random_seed")
FIELDS = ("training.seed", "split.random_state", "inner_valid.random_state", *SPELLINGS)


def with_seed(field: str, value: Any) -> dict[str, Any]:
    split, seed, inner, params = dict(KFOLD), 42, {"method": "holdout"}, {}
    if field == "training.seed":
        seed = value
    elif field == "split.random_state":
        split["random_state"] = value
    elif field == "inner_valid.random_state":
        inner["random_state"] = value
    else:
        params[field] = value
    return cfg(
        "binary",
        split,
        seed=seed,
        inner=inner,
        calibration=isotonic(**params),
        tuning=True,
    )


STUDY = {"storage": f"sqlite:///{tempfile.mkdtemp()}/s.db", "study_name": "s"}


def call(name: str, config: dict[str, Any] | Model) -> str:
    out, db = Path(tempfile.mkdtemp()), Path(tempfile.mkdtemp()) / "n.db"
    model = config if isinstance(config, Model) else Model(config, output_dir=out)
    kw: dict[str, Any] = {}
    if name == "tune":
        kw = {"storage": f"sqlite:///{db}", "study_name": "n"}
    elif name == "restore_tuning":
        kw = STUDY
    got = outcome(lambda: type(getattr(model, name)(data=BIN, **kw)).__name__)
    left = f"{len(list(out.iterdir()))} run directories" if name == "fit" else ""
    if name == "tune":
        left = f"storage file: {db.exists()}"
    return f"{got}{'; left ' + left if left else ''}"


def show(name: str, run: Callable[[], str]) -> None:
    print(f"{name}: {run()}")


def fields() -> None:
    print("== cases 1, 4, 5: each entry point and field, -1 and 2**32")
    for name in ENTRY_POINTS:
        for field in FIELDS:
            for label, value in (("-1", -1), ("2**32", 2**32)):
                config = with_seed(field, value)
                show(f"{name} | {field} = {label}", lambda n=name, c=config: call(n, c))


def unused() -> None:
    print("== case 2: settings that do not use the seed")
    config = cfg("regression", KFOLD, inner={"method": "holdout", "random_state": -1})
    config["training"]["early_stopping"]["enabled"] = False
    show("early stopping off, inner -1", lambda: outcome(lambda: fit(config)))
    for label, split in (("group_kfold", GROUPS), ("time_series", TIME)):
        c = cfg("regression", split, seed=-1)
        show(f"{label}, training.seed -1", lambda c=c: outcome(lambda: fit(c)))


def calibration_values() -> None:
    print("== cases 5, 6: calibration.params.seed in fit, by digit limit")
    cycle: dict[str, Any] = {}
    cycle["again"] = cycle
    values: dict[str, Any] = {
        "1.5": 1.5,
        "'7'": "7",
        "True": True,
        "-0.5": -0.5,
        "Path('7')": Path("7"),
        "np.int64(7)": np.int64(7),
        "np.int64(-1)": np.int64(-1),
        "None": None,
        "'x'": "x",
        "inf": float("inf"),
        "nan": float("nan"),
        "b'7'": b"7",
        "[7]": [7],
        "a cyclic dict": cycle,
        "641 characters": "0" * 640 + "7",
        "Path of 641 characters": Path("0" * 640 + "7"),
        "10**640": 10**640,
    }
    for limit in (4300, 0, 640):
        sys.set_int_max_str_digits(limit)
        for label, value in values.items():
            config = cfg("binary", KFOLD, calibration=isotonic(seed=value))
            show(f"limit {limit}, {label}", lambda c=config: call("fit", c))
    sys.set_int_max_str_digits(4300)
    platt = cfg("binary", KFOLD, calibration={"method": "platt", "params": {"seed": 1}})
    show("platt, seed 1", lambda: call("fit", platt))
    for params in ({"seed": 7, "random_seed": -1}, {"seed": 7, "random_seed": 8}):
        config = with_seed("training.seed", 42)  # the stored study's config
        config["calibration"] = isotonic(**params)
        for name in ("fit", "tune", "restore_tuning"):
            show(f"{params} {name}", lambda n=name, c=config: call(n, c))
    config = cfg("binary", KFOLD, calibration=isotonic(seed=-1))
    few = BIN.iloc[:18]
    show("18 rows, seed -1", lambda: outcome(lambda: bool(Model(config).fit(data=few))))


def long_seed() -> None:
    print("== case 8: fit with a training.seed of 641 digits, by digit limit")
    for limit in (4300, 0, 640):
        sys.set_int_max_str_digits(limit)
        config = with_seed("training.seed", 10**640)
        show(f"limit {limit}", lambda c=config: call("fit", c))
    sys.set_int_max_str_digits(4300)


def loaded() -> None:
    print("== case 9: a saved model with such a seed")
    for seed in (-1, 2**32):
        model = Model(cfg("regression", TIME, seed=seed))
        model.fit(data=REG)
        root = Path(tempfile.mkdtemp())
        model.export(root / "m")
        again = Model.load(root / "m")
        steps: dict[str, Callable[[], Any]] = {
            "predict": lambda m=again: len(m.predict(REG).pred),
            "evaluate": lambda m=again: bool(m.evaluate()),
            "export": lambda m=again, r=root: m.export(r / "n") and "written",
            "export_code": lambda m=again, r=root: m.export_code(r / "c") and "written",
            "fit": lambda m=again: bool(m.fit(data=REG)),
        }
        for name, step in steps.items():
            show(f"seed {seed}, {name}", lambda s=step: outcome(s))


def mutated() -> None:
    print("== case 11: a config changed after validation")
    for name in ENTRY_POINTS:
        for label in ("inner_valid = 5", "training.seed = 1.5", "config = object()"):
            model = Model(with_seed("training.seed", 42))
            if label.startswith("inner"):
                model._cfg.training.early_stopping.inner_valid = 5
            elif label.startswith("training"):
                model._cfg.training.seed = 1.5
            else:
                model._cfg = object()
            show(f"{name} | {label}", lambda n=name, m=model: call(n, m))


def main() -> None:
    warnings.simplefilter("ignore")
    logging.disable(logging.CRITICAL)
    optuna.logging.set_verbosity(optuna.logging.CRITICAL)
    Model(with_seed("training.seed", 42)).tune(data=BIN, **STUDY)
    for part in (fields, unused, calibration_values, long_seed, loaded, mutated):
        part()
    print("== a stored study read with another seed")
    show("resume, seed 0", lambda: outcome(lambda: stored(0, "resume")))


if __name__ == "__main__":
    main()
