"""Best value of the synthetic objective after 20 trials (smaller is better).

    probe_quality.py run <first seed> <seeds> <stop>   one JSON line per call
    probe_quality.py report <file>...                  means and paired differences

A seed's three runs share the trials before the stop. The interval is a 95 %
percentile bootstrap of the mean paired difference (4000 draws).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

RULES = ("held", "current", "started")


def measure(first: int, count: int, stop: int) -> None:
    import optuna
    from probe_sampler import run

    rows = [
        [min(t.value for t in run(seed, rule, [stop], 20)) for rule in RULES]
        for seed in range(first, first + count)
    ]
    print(
        json.dumps(
            {
                "optuna": optuna.__version__,
                "first": first,
                "stop": stop,
                "rules": RULES,
                "rows": rows,
            }
        )
    )


def report(names: list[str]) -> None:
    groups: dict[tuple[str, int], dict[int, list[float]]] = {}
    for name in names:
        data = json.loads(Path(name).read_text())
        seeds = groups.setdefault((data["optuna"], data["stop"]), {})
        for i, row in enumerate(data["rows"]):
            assert data["first"] + i not in seeds
            seeds[data["first"] + i] = row
    rng = np.random.default_rng(0)
    for (version, stop), by_seed in sorted(groups.items()):
        a = np.array(list(by_seed.values()))
        print(f"optuna {version}, stop after {stop} of 20, {len(a)} seeds")
        for i, rule in enumerate(RULES):
            print(f"  {rule:8s} mean {a[:, i].mean():.4f}")
        for i, j in ((1, 0), (2, 0), (2, 1)):
            d = a[:, i] - a[:, j]
            boot = d[rng.integers(0, len(d), (4000, len(d)))].mean(axis=1)
            lo, hi = np.percentile(boot, [2.5, 97.5])
            print(
                f"  {RULES[i]} - {RULES[j]}: {d.mean():+.4f} [{lo:+.4f}, {hi:+.4f}]"
            )


if __name__ == "__main__":
    if sys.argv[1] == "run":
        measure(*(int(a) for a in sys.argv[2:5]))
    else:
        report(sys.argv[2:])
