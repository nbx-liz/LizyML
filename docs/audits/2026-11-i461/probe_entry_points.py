"""Probe: what each user entry point does today with a huge int (#461).

Run from the repository root:
    bash docs/audits/2026-09-defect-discovery/instruments/heavy.sh i461probe 3000 \
        .venv/bin/python docs/audits/2026-11-i461/probe_entry_points.py

Parent mode (no args) spawns one subprocess per digit-limit setting; child mode
(``--child <setting>``) sets the limit first and writes
``probe_entry_points.<setting>.json``. The parent writes ``probe_summary.md``.
"""

from __future__ import annotations

import copy
import json
import signal
import subprocess
import sys
import tempfile
import traceback
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
SETTINGS = ["4300", "0", "640"]
VALUES = {"10**640": 10**640, "10**639": 10**639, "10**4300": 10**4300}


class _Hang(BaseException):
    pass


def _on_alarm(signum: int, frame: Any) -> None:
    raise _Hang


signal.signal(signal.SIGALRM, _on_alarm)


def classify(exc: BaseException) -> dict[str, Any]:
    from lizyml.core.exceptions import LizyMLError

    if isinstance(exc, LizyMLError):
        ctx = getattr(exc, "context", None) or {}
        return {
            "class": "lizyml_error",
            "code": str(getattr(exc, "code", "?")),
            "context_keys": sorted(ctx) if isinstance(ctx, dict) else [],
        }
    try:
        msg = str(exc)[:100]
    except Exception as e:  # noqa: BLE001 - message itself may be unprintable
        msg = f"<str() failed: {type(e).__name__}>"
    frames = [
        f
        for f in traceback.extract_tb(exc.__traceback__)
        if "/lizyml/" in f.filename.replace("\\", "/")
        and "/site-packages/" not in f.filename
    ]
    where = f"{Path(frames[-1].filename).relative_to(ROOT)}:{frames[-1].lineno}" if frames else "no lizyml frame"
    return {"class": "bare", "type": type(exc).__name__, "msg": msg, "frame": where}


def child(setting: str) -> None:
    sys.set_int_max_str_digits(int(setting))
    sys.path.insert(0, str(ROOT))
    import optuna

    optuna.logging.set_verbosity(optuna.logging.CRITICAL)
    import warnings

    warnings.filterwarnings("ignore")
    import yaml

    from lizyml import Model
    from lizyml.config.loader import load_config
    from lizyml.config.schema import LizyMLConfig
    from tests.test_tuning._resume_helpers import fast_config, frame

    df = frame("regression", 80)
    dfb = frame("binary", 80)

    def cfg(**kw: Any) -> dict[str, Any]:
        return fast_config("regression", n_trials=1)

    def with_params(v: int) -> dict[str, Any]:
        c = cfg()
        c["model"]["params"]["max_depth"] = v
        return c

    # surfaces: name -> fn(v)
    S: dict[str, Any] = {}

    S["1 load_config(dict) model.params.max_depth"] = lambda v: load_config(with_params(v))
    S["2 Model(dict) + tune(n_trials=1)"] = lambda v: Model(with_params(v)).tune(df, n_trials=1)
    S["3 Model(LizyMLConfig instance) + tune"] = lambda v: Model(
        LizyMLConfig.model_validate(with_params(v))
    ).tune(df, n_trials=1)

    def path_json(v: int) -> Any:
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "c.json"
            # json.dumps is itself subject to the digit limit: write the literal by hand
            p.write_text(json.dumps(with_params(1)).replace('"max_depth": 1', f'"max_depth": {v}'))
            return load_config(p)

    def path_yaml(v: int) -> Any:
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "c.yaml"
            p.write_text(yaml.safe_dump(with_params(1)).replace("max_depth: 1\n", f"max_depth: {v}\n"))
            return load_config(p)

    S["4a load_config(.json path) literal"] = path_json
    S["4b load_config(.yaml path) literal"] = path_yaml

    def cv(v: int) -> Any:
        c = cfg()
        c["config_version"] = v
        return load_config(c)

    S["5 config_version"] = cv

    def seed(v: int) -> Any:
        c = cfg()
        c["training"]["seed"] = v
        return Model(c).tune(df, n_trials=1)

    S["6 training.seed + tune"] = seed

    def key_fit(v: int) -> Any:
        c = cfg()
        c["model"]["params"] = {v: 1}
        return Model(c).fit(df)

    def key_tune(v: int) -> Any:
        c = cfg()
        c["model"]["params"] = {v: 1}
        return Model(c).tune(df, n_trials=1)

    S["7a model.params dict KEY + fit"] = key_fit
    S["7b model.params dict KEY + tune"] = key_tune

    def cfg_space_cat(v: int) -> Any:
        c = cfg()
        c["tuning"]["optuna"]["space"]["max_depth"] = {"type": "categorical", "choices": [3, v]}
        return Model(c).tune(df, n_trials=1)

    S["8 config space categorical choice + tune"] = cfg_space_cat

    def cfg_space_int_high(v: int) -> Any:
        c = cfg()
        c["tuning"]["optuna"]["space"]["max_depth"] = {"type": "int", "low": 3, "high": v}
        return Model(c).tune(df, n_trials=1)

    def cfg_space_float_low(v: int) -> Any:
        c = cfg()
        c["tuning"]["optuna"]["space"]["learning_rate"] = {"type": "float", "low": -v, "high": 0.3}
        return Model(c).tune(df, n_trials=1)

    S["9a config space int high + tune"] = cfg_space_int_high
    S["9b config space float low=-v + tune"] = cfg_space_float_low

    S["10a tune(space=) categorical choice"] = lambda v: Model(cfg()).tune(
        df, n_trials=1, space={"max_depth": {"type": "categorical", "choices": [3, v]}}
    )
    S["10b tune(space=) int high"] = lambda v: Model(cfg()).tune(
        df, n_trials=1, space={"max_depth": {"type": "int", "low": 3, "high": v}}
    )
    S["11 estimate_tune_memory(space=) categorical choice"] = lambda v: Model(cfg()).estimate_tune_memory(
        df, n_trials=1, space={"max_depth": {"type": "categorical", "choices": [3, v]}}
    )
    S["11b estimate_tune_memory(n_trials=v)"] = lambda v: Model(cfg()).estimate_tune_memory(df, n_trials=v)
    S["12 fit(params={max_depth: v})"] = lambda v: Model(cfg()).fit(df, params={"max_depth": v})
    S["13 tune(n_trials=v)"] = lambda v: Model(cfg()).tune(df, n_trials=v)

    def metrics_kw(v: int) -> Any:
        c = cfg()
        c["evaluation"] = {"metrics": [{"precision_at_k": {"k": v}}]}
        m = Model(c)
        m.fit(df)
        return m.evaluate()

    S["14a evaluation.metrics kwargs (load + fit + evaluate)"] = metrics_kw

    def cal_params(v: int) -> Any:
        from tests._helpers import make_config

        c = make_config("binary", n_estimators=3, n_splits=2, calibration="platt",
                        calibration_n_splits=2, calibration_params={"max_iter": v})
        return Model(c).fit(dfb)

    S["14b calibration.params (binary, platt) + fit"] = cal_params

    out: dict[str, Any] = {"setting": setting, "py": sys.version.split()[0], "results": {}}
    for sname, fn in S.items():
        for vname, v in VALUES.items():
            signal.alarm(60)
            try:
                fn(v)
                res: dict[str, Any] = {"class": "accepted"}
            except _Hang:
                res = {"class": "hang"}
            except BaseException as e:  # noqa: BLE001 - probe records everything
                if isinstance(e, (KeyboardInterrupt, SystemExit)):
                    raise
                res = classify(e)
            finally:
                signal.alarm(0)
            out["results"][f"{sname} | {vname}"] = res
    (HERE / f"probe_entry_points.{setting}.json").write_text(json.dumps(out, indent=1))


def cell(r: dict[str, Any]) -> str:
    if r["class"] == "accepted":
        return "accepted"
    if r["class"] == "hang":
        return "HANG(60s)"
    if r["class"] == "lizyml_error":
        return f"LizyMLError {r['code']}"
    return f"BARE {r['type']} @ {r['frame']}"


def parent() -> None:
    for s in SETTINGS:
        p = subprocess.run(
            [sys.executable, str(Path(__file__).resolve()), "--child", s],
            cwd=ROOT, capture_output=True, text=True, timeout=3000,
        )
        print(s, p.returncode, p.stderr[-500:])
    data = {s: json.loads((HERE / f"probe_entry_points.{s}.json").read_text()) for s in SETTINGS}
    keys = list(data[SETTINGS[0]]["results"])
    lines = ["# probe_summary", "", "Columns: limit setting 4300 / 0 / 640.", "",
             "| surface | value | 4300 | 0 | 640 |", "|---|---|---|---|---|"]
    for k in keys:
        sname, vname = k.split(" | ")
        lines.append(f"| {sname} | {vname} | " + " | ".join(cell(data[s]["results"][k]) for s in SETTINGS) + " |")
    bare = sorted({
        (cell(data[s]["results"][k]), data[s]["results"][k].get("msg", ""))
        for s in SETTINGS for k in keys if data[s]["results"][k]["class"] == "bare"
    })
    lines += ["", "## bare outcomes (distinct)", ""] + [f"- {c} :: {m}" for c, m in bare]
    (HERE / "probe_summary.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--child":
        child(sys.argv[2])
    else:
        parent()
