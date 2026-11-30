"""What refuses the surface-14 payloads (metric kwargs, calibration params)?"""

from __future__ import annotations

import sys
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from lizyml import Model  # noqa: E402
from tests._helpers import make_config  # noqa: E402
from tests.test_tuning._resume_helpers import fast_config, frame  # noqa: E402


def show(label: str, fn) -> None:
    try:
        fn()
        print(label, "-> accepted")
    except Exception as e:  # noqa: BLE001
        frames = [f for f in traceback.extract_tb(e.__traceback__) if "/lizyml/" in f.filename]
        w = f"{Path(frames[-1].filename).relative_to(ROOT)}:{frames[-1].lineno}" if frames else "?"
        um = getattr(e, "user_message", str(e))
        print(label, "->", type(e).__name__, getattr(e, "code", ""), "|", um[:140], "|", w)


df = frame("regression", 80)
dfb = frame("binary", 80)
for name, v in (("10**639", 10**639), ("10**640", 10**640), ("3", 3)):
    def metrics() -> None:
        c = fast_config("regression", n_trials=1)
        c["evaluation"] = {"metrics": [{"precision_at_k": {"k": v}}]}
        m = Model(c)
        m.fit(df)
        m.evaluate()

    def cal() -> None:
        c = make_config("binary", n_estimators=3, n_splits=2, calibration="platt",
                        calibration_n_splits=2, calibration_params={"max_iter": v})
        Model(c).fit(dfb)

    show(f"14a precision_at_k k={name}", metrics)
    show(f"14b platt max_iter={name}", cal)
