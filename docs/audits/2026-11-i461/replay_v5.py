"""Run the v5 replay over the whole suite in three shards and merge the counts.

Every test file goes to exactly one shard, so the shards share no test and the
counts add up. Run it through heavy.sh with HEAVY_THREADS=2 (three shards of
two threads each).

    replay_v5.py <work-dir>
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
SHARDS = 3


def _shards() -> list[list[str]]:
    files = sorted(Path("tests").rglob("test_*.py"), key=lambda p: (-p.stat().st_size, str(p)))
    shards: list[list[str]] = [[] for _ in range(SHARDS)]
    load = [0] * SHARDS
    for f in files:
        i = load.index(min(load))
        shards[i].append(str(f))
        load[i] += f.stat().st_size
    return shards


def _add(a: Any, b: Any, key: str = "") -> Any:
    """Merge two shard values: counts add, name lists unite, constants must match."""
    if key in ("rule", "bound", "schema_types_count"):
        if a != b:
            raise ValueError(f"shards disagree on {key}")
        return a
    if isinstance(a, dict):
        return {
            k: _add(a[k], b[k], k) if k in a and k in b else a.get(k, b.get(k))
            for k in sorted({*a, *b})
        }
    if isinstance(a, list):
        return sorted({*a, *b})
    return a + b


def main() -> int:
    work = Path(sys.argv[1]).resolve()
    work.mkdir(parents=True, exist_ok=True)
    running = []
    for i, files in enumerate(_shards()):
        env = dict(os.environ, PYTHONPATH=str(HERE), FIRING_OUT=str(work / f"shard{i}.json"))
        (work / f"shard{i}.json").unlink(missing_ok=True)
        log = (work / f"shard{i}.log").open("w")
        cmd = [sys.executable, "-m", "pytest", "-q", "-m", "", "-p", "no:cacheprovider"]
        cmd += ["-p", "firing_plugin_v5", *files]
        running.append(subprocess.Popen(cmd, env=env, stdout=log, stderr=subprocess.STDOUT))
    codes = [p.wait() for p in running]
    for i, code in enumerate(codes):
        lines = (work / f"shard{i}.log").read_text().splitlines()
        print(f"shard {i}: exit {code}: {lines[-1]}")
        print("\n".join(line for line in lines if line.startswith(("FAILED", "ERROR"))))
    if any(code not in (0, 1) for code in codes):
        return 2  # a shard did not finish; its counts are not usable
    merged = json.loads((work / "shard0.json").read_text())
    for i in range(1, SHARDS):
        merged = _add(merged, json.loads((work / f"shard{i}.json").read_text()))
    (HERE / "firing_v5.json").write_text(json.dumps(merged, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
