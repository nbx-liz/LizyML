"""Probe: load_config(path) with a huge int literal in a .json / .yaml file (#461).

The literal is built from strings, never formatted from an int (the old rows
4a/4b of probe_entry_points.py formatted ``v`` with an f-string first, so
their failure was the probe's own).

Run from the repository root:
    .venv/bin/python docs/audits/2026-11-i461/probe_load_config_path.py
"""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import traceback
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
SETTINGS = ["4300", "0", "640"]
DIGITS = [640, 641, 4301]


def literal(digits: int) -> str:
    return "1" + "0" * (digits - 1)


def classify(exc: BaseException) -> dict[str, Any]:
    from lizyml.core.exceptions import LizyMLError

    if isinstance(exc, LizyMLError):
        return {
            "class": "lizyml_error",
            "code": str(exc.code),
            "user_message": exc.user_message[:160],
        }
    frames = [
        f
        for f in traceback.extract_tb(exc.__traceback__)
        if "/lizyml/" in f.filename and "/site-packages/" not in f.filename
    ]
    where = (
        f"{Path(frames[-1].filename).relative_to(ROOT)}:{frames[-1].lineno}"
        if frames
        else "no lizyml frame"
    )
    all_frames = traceback.extract_tb(exc.__traceback__)
    last = f"{Path(all_frames[-1].filename).name}:{all_frames[-1].lineno}" if all_frames else "?"
    return {
        "class": "bare",
        "type": type(exc).__name__,
        "msg": str(exc)[:100],
        "innermost_lizyml_frame": where,
        "innermost_frame": last,
    }


def child(setting: str) -> None:
    sys.set_int_max_str_digits(int(setting))
    sys.path.insert(0, str(ROOT))
    from lizyml import load_config
    from tests.test_tuning._resume_helpers import fast_config

    base = fast_config("regression", n_trials=1)
    base["model"]["params"]["max_depth"] = 1  # placeholder swapped as text
    json_text = json.dumps(base)
    assert '"max_depth": 1,' in json_text or '"max_depth": 1}' in json_text
    # yaml written by hand: only the one key matters, others come from json_text
    import yaml

    yaml_text = yaml.safe_dump(base)
    assert "max_depth: 1\n" in yaml_text
    out: dict[str, Any] = {"setting": setting, "results": {}}
    for fmt in ("json", "yaml"):
        for digits in DIGITS:
            lit = literal(digits)
            if fmt == "json":
                text = json_text.replace('"max_depth": 1', f'"max_depth": {lit}', 1)
            else:
                text = yaml_text.replace("max_depth: 1\n", f"max_depth: {lit}\n", 1)
            with tempfile.TemporaryDirectory() as d:
                p = Path(d) / f"c.{fmt}"
                p.write_text(text)
                try:
                    cfg = load_config(p)
                    v = cfg.model.params["max_depth"]
                    res: dict[str, Any] = {
                        "class": "accepted",
                        "value_is_int_of_digits": digits
                        if type(v) is int and v == int(lit)
                        else None,
                    }
                except BaseException as e:  # noqa: BLE001 - probe records everything
                    if isinstance(e, (KeyboardInterrupt, SystemExit)):
                        raise
                    res = classify(e)
            out["results"][f"{fmt} | {digits} digits"] = res
    (HERE / f"probe_load_config_path.{setting}.json").write_text(json.dumps(out, indent=1))


def cell(r: dict[str, Any]) -> str:
    if r["class"] == "accepted":
        return "accepted"
    if r["class"] == "lizyml_error":
        return f"LizyMLError {r['code']}"
    return f"BARE {r['type']} @ {r['innermost_lizyml_frame']} (innermost {r['innermost_frame']})"


def parent() -> None:
    data = {}
    for s in SETTINGS:
        p = subprocess.run(
            [sys.executable, str(Path(__file__).resolve()), "--child", s],
            cwd=ROOT, capture_output=True, text=True, timeout=600,
        )
        print(s, p.returncode, p.stderr[-400:])
        data[s] = json.loads((HERE / f"probe_load_config_path.{s}.json").read_text())
    (HERE / "probe_load_config_path.json").write_text(json.dumps(data, indent=1))
    keys = list(data[SETTINGS[0]]["results"])
    lines = [
        "",
        "## load_config(path), literal built from strings (supersedes rows 4a/4b above)",
        "",
        "Rows 4a and 4b of the table above formatted the int with an f-string before",
        "load_config ran, so their bare errors came from the probe itself and are",
        "superseded by this table (`probe_load_config_path.py`, `probe_load_config_path.json`).",
        "",
        "| file | digits | limit 4300 | limit 0 | limit 640 |",
        "|---|---|---|---|---|",
    ]
    for k in keys:
        fmt, dg = k.split(" | ")
        lines.append(f"| {fmt} | {dg} | " + " | ".join(cell(data[s]["results"][k]) for s in SETTINGS) + " |")
    with (HERE / "probe_summary.md").open("a") as f:
        f.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--child":
        child(sys.argv[2])
    else:
        parent()
