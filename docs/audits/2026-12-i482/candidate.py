"""The sampler seed rules the probes compare, applied in this process only.

current  the shipped code: a loaded study gets ``make_tpe_sampler(seed)`` again
started  H-0156: ``(seed + stored trials that are not WAITING) % 2**32``
all      the same with every stored trial counted (a rejected variant)

``install`` patches the three places that attach a stored study in order to run
trials: ``Model.tune`` (reattach), ``Model.restore_tuning`` and ``Tuner.tune``.
Imported as a pytest plugin (``-p candidate``) it installs ``$SEED_RULE``.
"""

from __future__ import annotations

import os
from typing import Any

from lizyml.core import _model_tuning, _tune_planning
from lizyml.tuning import tuner

RULES = ("current", "started", "all")
#: How often a stored study was attached, and with how many trials counted > 0.
counts = {"attached": 0, "seed_changed": 0}

_locate = _tune_planning.locate_study
_restore = _model_tuning.read_restorable
_tune = tuner.Tuner.tune
_check_direction = tuner.check_study_direction


def derived_seed(seed: int, trials: Any, rule: str) -> int:
    n = sum(rule == "all" or t.state.name != "WAITING" for t in trials)
    return (seed + n) % 2**32


def reseed(study: Any, seed: int, rule: str) -> None:
    counts["attached"] += 1
    if rule == "current":
        return
    new = derived_seed(seed, study.trials, rule)
    if new != seed:
        counts["seed_changed"] += 1
        study.sampler = tuner.make_tpe_sampler(new)


def install(rule: str) -> None:
    assert rule in RULES

    def locate_study(**kw: Any) -> Any:
        target = _locate(**kw)
        if target.kind == "reattach":
            reseed(target.study, kw["seed"], rule)
        return target

    def read_restorable(cfg: Any, *args: Any, **kw: Any) -> Any:
        restored = _restore(cfg, *args, **kw)
        reseed(restored.study, cfg.training.seed, rule)
        return restored

    attaching: list[int] = []

    def tune(self: Any, *args: Any, **kw: Any) -> Any:
        if kw.get("study") is None and self.storage is not None:
            attaching.append(self.seed)
        try:
            return _tune(self, *args, **kw)
        finally:
            attaching.clear()

    def check_study_direction(study: Any, direction: Any) -> None:
        """``Tuner.tune`` calls this right after it attaches the study, so the rule
        applies after its refusals and before it reads the trials."""
        _check_direction(study, direction)
        if attaching:
            reseed(study, attaching.pop(), rule)

    _tune_planning.locate_study = locate_study
    _model_tuning.read_restorable = read_restorable
    tuner.Tuner.tune = tune
    tuner.check_study_direction = check_study_direction


if "SEED_RULE" in os.environ:
    install(os.environ["SEED_RULE"])


def pytest_terminal_summary(terminalreporter: Any) -> None:
    terminalreporter.write_line(f"seed rule {os.environ.get('SEED_RULE')}: {counts}")
