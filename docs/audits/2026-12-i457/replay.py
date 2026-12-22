"""Run ``firing_plugin`` over the whole suite in three shards and add the counts.

Every test file is in exactly one shard. From the repository root, through
heavy.sh with HEAVY_THREADS=2:

    .venv/bin/python docs/audits/2026-12-i457/replay.py <work-dir>
"""

from __future__ import annotations

import collections
import json
import os
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def main() -> int:
    work = Path(sys.argv[1])
    work.mkdir(parents=True, exist_ok=True)
    files = sorted(
        Path("tests").rglob("test_*.py"), key=lambda p: (-p.stat().st_size, str(p))
    )
    shards: list[list[str]] = [[], [], []]
    load = [0, 0, 0]
    for f in files:
        i = load.index(min(load))
        shards[i].append(str(f))
        load[i] += f.stat().st_size
    procs = []
    for i, shard in enumerate(shards):
        env = {
            **os.environ,
            "PYTHONPATH": str(HERE),
            "FIRING_OUT": str(work / f"s{i}.json"),
        }
        command = [sys.executable, "-m", "pytest", "-q", "-m", ""]
        command += ["-p", "no:cacheprovider", "-p", "firing_plugin", *shard]
        with (work / f"s{i}.log").open("w") as log:
            procs.append(
                subprocess.Popen(command, env=env, stdout=log, stderr=subprocess.STDOUT)
            )
    codes = [p.wait() for p in procs]
    counts: collections.Counter[str] = collections.Counter()
    tests: dict[str, list[str]] = {}
    summary = []
    for i in range(3):
        part = json.loads((work / f"s{i}.json").read_text())
        counts.update(part["counts"])
        for key, names in part["tests"].items():
            tests[key] = sorted({*tests.get(key, []), *names})
        lines = (work / f"s{i}.log").read_text().splitlines()
        summary.append(lines[-1])
        print(f"shard {i}: exit {codes[i]}: {lines[-1]}")
        print("\n".join(x for x in lines if x.startswith(("FAILED", "ERROR"))))
    out = {"pytest": summary, "counts": dict(sorted(counts.items())), "tests": tests}
    (HERE / "firing.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out["counts"], indent=1))
    return max(codes)


if __name__ == "__main__":
    sys.exit(main())
