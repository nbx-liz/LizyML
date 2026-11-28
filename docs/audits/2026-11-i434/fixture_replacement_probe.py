"""Check replacement inputs for the H-0150 fixtures that H-0151 refuses.

Run from the repository root:
    .venv/bin/python docs/audits/2026-11-i434/fixture_replacement_probe.py

Each case builds the space with the H-0150 test helpers and prints the
estimate's status, failures, unresolved names, n_candidates and whether an
envelope exists, so the replacement can be chosen from what actually happens.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from tests.test_core.test_h0150_estimate_tune_memory import (  # noqa: E402
    _cfg,
    _df,
    _estimate,
    _space,
)

CASES = {
    "n_estimators [-1, 40] (mixed)": _space(
        n_estimators={"type": "categorical", "choices": [-1, 40]}
    ),
    "n_estimators [-1] (single)": _space(
        n_estimators={"type": "categorical", "choices": [-1]}
    ),
    "n_estimators [-1] x max_bin [63, 255] (two failing points)": _space(
        n_estimators={"type": "categorical", "choices": [-1]},
        max_bin={"type": "categorical", "choices": [63, 255]},
    ),
}

for label, space in CASES.items():
    try:
        est = _estimate(_cfg(space=space), _df("regression"))
    except Exception as exc:  # noqa: BLE001 - report every outcome
        print(f"{label}: raised {type(exc).__name__}: {exc}")
        continue
    print(
        f"{label}: status={est.status} failures={list(est.failures)} "
        f"unresolved={est.unresolved} n_candidates={est.n_candidates} "
        f"envelope={'yes' if est.envelope is not None else 'no'}"
    )
