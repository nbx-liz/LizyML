"""Static evaluation of the H-0151 predicate v3 over declared training dims.

Run from the repository root:
    .venv/bin/python docs/audits/2026-11-i434/static_spaces.py

Predicate v3 is ``firing_rate_plugin.branch``: only categorical choices are
judged; numeric ranges are recorded with ``refused: false`` because v3 never
refuses a range.

Sources:
1. the LightGBM provider's default space (``LGBMProvider.default_space``);
2. every notebook under ``notebooks/`` (literal dicts in code cells);
3. Python code blocks in ``docs/*.md`` (blocks that do not parse are listed
   under ``skipped``, so this source is a lower bound);
4. LizyStudio: its catalog default ranges are written below by hand from
   LizyStudio ``4b171f2`` ``src/lizystudio/backends/lizyml_ui_schema.py``
   (``early_stopping.rounds`` 50..200, ``validation_ratio`` 0.1..0.3); its UI
   clamps ranges to the bounds it reads at runtime from lizyml's
   ``LGBMProvider.parameter_bounds``, so the bound extremes are taken from the
   installed lizyml.
"""

from __future__ import annotations

import ast
import json
import re
import sys
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))

from firing_rate_plugin import branch  # noqa: E402

from lizyml.estimators.lgbm.provider import LGBMProvider  # noqa: E402
from lizyml.tuning.search_space import parse_space  # noqa: E402

TRAINING = {"early_stopping_rounds", "validation_ratio"}
results: list[dict[str, Any]] = []
skipped: list[dict[str, Any]] = []


def record(source: str, label: str, name: str, kind: str, values: list[Any]) -> None:
    branches = (
        sorted({b for v in values if (b := branch(name, v))})
        if kind == "categorical"
        else []
    )
    results.append(
        {
            "source": source,
            "label": label,
            "name": name,
            "kind": kind,
            "values": [repr(v) for v in values],
            "branches": branches,
            "refused": bool(branches),
        }
    )


def judge(source: str, label: str, dim: Any) -> None:
    kind = type(dim).__name__.replace("Dim", "").lower()
    values = list(dim.choices) if kind == "categorical" else [dim.low, dim.high]
    record(source, label, dim.name, kind, values)


def scan_source(src: str, source: str, label: str) -> None:
    try:
        tree = ast.parse(src)
    except SyntaxError:
        skipped.append({"source": source, "label": label, "why": "syntax"})
        return
    for node in ast.walk(tree):
        if not isinstance(node, ast.Dict):
            continue
        for k, v in zip(node.keys, node.values):
            if not (isinstance(k, ast.Constant) and k.value in TRAINING):
                continue
            if not isinstance(v, ast.Dict):
                continue
            try:
                spec = ast.literal_eval(v)
            except Exception:  # noqa: BLE001 - recorded as skipped
                skipped.append(
                    {"source": source, "label": label, "why": "non-literal"}
                )
                continue
            if spec.get("category") != "training":
                continue
            try:
                (dim,) = parse_space({k.value: spec})
            except Exception as e:  # noqa: BLE001 - recorded as skipped
                skipped.append(
                    {"source": source, "label": label, "why": f"parse: {e}"[:120]}
                )
                continue
            judge(source, label, dim)


# 1. provider defaults
for task in ("regression", "binary", "multiclass"):
    for d in LGBMProvider().default_space(task):
        if d.category == "training":
            judge("lgbm_defaults", task, d)

# 2. notebooks
for nb in sorted((ROOT / "notebooks").glob("*.ipynb")):
    for i, c in enumerate(json.loads(nb.read_text())["cells"]):
        if c["cell_type"] == "code":
            scan_source("".join(c["source"]), f"notebook:{nb.name}", f"cell{i}")

# 3. docs/*.md
for md in sorted((ROOT / "docs").glob("*.md")):
    for j, m in enumerate(
        re.finditer(r"```(?:python|py)\n(.*?)```", md.read_text(), re.S)
    ):
        scan_source(m.group(1), f"doc:{md.name}", f"block{j}")

# 4. LizyStudio: catalog defaults (transcribed) and bound extremes (installed lizyml)
record("studio_default", "4b171f2", "early_stopping_rounds", "int", [50, 200])
record("studio_default", "4b171f2", "validation_ratio", "float", [0.1, 0.3])
for task in ("regression", "binary", "multiclass"):
    bounds = LGBMProvider().parameter_bounds(task)
    for name, kind in (("early_stopping_rounds", "int"), ("validation_ratio", "float")):
        b = bounds[name]
        record("studio_bounds", task, name, kind, [b["min"], b["max"]])

(HERE / "static_spaces.json").write_text(
    json.dumps(
        {"predicate": "v3", "results": results, "skipped": skipped},
        indent=1,
        default=str,
    )
)
print(
    f"dims={len(results)} categorical="
    f"{sum(r['kind'] == 'categorical' for r in results)} "
    f"refused={sum(r['refused'] for r in results)} skipped={len(skipped)}"
)
