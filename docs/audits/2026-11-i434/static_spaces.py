"""Static evaluation of the H-0151 predicate over declared training dims."""
from __future__ import annotations

import ast
import json
import re
import sys
from pathlib import Path
from types import SimpleNamespace

ROOT = Path("/home/rem/repos/LizyML")
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).parent))

from firing_rate_plugin import verdict  # noqa: E402

from lizyml.estimators.lgbm.provider import LGBMProvider  # noqa: E402
from lizyml.tuning.search_space import parse_space  # noqa: E402

TRAINING = {"early_stopping_rounds", "validation_ratio"}
results: list[dict] = []
skipped: list[dict] = []


def judge(source: str, label: str, dim) -> None:
    kind = type(dim).__name__.replace("Dim", "").lower()
    refused, why = verdict(dim.name, kind, dim)
    vals = list(dim.choices) if kind == "categorical" else [dim.low, dim.high]
    results.append(
        {"source": source, "label": label, "name": dim.name, "kind": kind,
         "values": vals, "refused": refused, "reason": why}
    )


def sd(name, kind, **kw):
    return SimpleNamespace(name=name, **kw) if kind else None


def range_dim(name, low, high):
    return SimpleNamespace(name=name, low=low, high=high)


class IntDim(SimpleNamespace): ...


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
            except Exception:  # noqa: BLE001
                skipped.append({"source": source, "label": label, "why": "non-literal", "name": k.value})
                continue
            if spec.get("category") != "training":
                continue
            try:
                (dim,) = parse_space({k.value: spec})
            except Exception as e:  # noqa: BLE001
                skipped.append({"source": source, "label": label, "why": f"parse: {e}"[:120]})
                continue
            judge(source, label, dim)


# 1. provider defaults
for task in ("regression", "binary", "multiclass"):
    for d in LGBMProvider().default_space(task):
        if d.category == "training":
            judge("lgbm_defaults", task, d)

# 2. notebooks
for nb in sorted((ROOT / "notebooks").glob("*.ipynb")):
    cells = json.loads(nb.read_text())["cells"]
    for i, c in enumerate(cells):
        if c["cell_type"] == "code":
            scan_source("".join(c["source"]), f"notebook:{nb.name}", f"cell{i}")

# 3. docs/*.md
for md in sorted((ROOT / "docs").glob("*.md")):
    text = md.read_text()
    for j, m in enumerate(re.finditer(r"```(?:python|py)\n(.*?)```", text, re.S)):
        scan_source(m.group(1), f"doc:{md.name}", f"block{j}")
    n = len(re.findall(r"category[\"']?\s*[:=]\s*[\"']training", text))
    if n:
        skipped.append({"source": f"doc:{md.name}", "label": "mentions", "why": f"{n} textual 'category: training' mention(s)"})

# 4. LizyStudio catalog defaults and bounds
bounds = {t: dict(LGBMProvider().parameter_bounds(t)) for t in ("regression", "binary", "multiclass")}
studio_cases = []
studio_cases.append(("studio_default", "early_stopping_rounds", 50, 200))
studio_cases.append(("studio_default", "validation_ratio", 0.1, 0.3))
for t, b in bounds.items():
    for nm, lo_hi in (("early_stopping_rounds", None), ("validation_ratio", None)):
        bb = b.get(nm)
        studio_cases.append((f"studio_bounds:{t}", nm, bb, None))
for src, nm, lo, hi in studio_cases:
    if hi is None and isinstance(lo, dict) or (hi is None and lo is None):
        entry = {"source": src, "name": nm, "bound": lo}
        if isinstance(lo, dict):
            L, H = lo.get("min"), lo.get("max")
            entry["extremes"] = [L, H]
            entry["refused"] = nm == "validation_ratio" and not (0 < L and H < 1)
        results.append(entry)
    elif hi is not None:
        d = range_dim(nm, lo, hi)
        r, why = verdict(nm, "float" if nm == "validation_ratio" else "int", d)
        results.append({"source": src, "name": nm, "values": [lo, hi], "refused": r, "reason": why})
# the pinned fixed values in the catalog test defaults (50 and 0.05) are fixed, not ranges
(Path(__file__).parent / "static_spaces.json").write_text(
    json.dumps({"bounds": bounds, "results": results, "skipped": skipped}, indent=1, default=str)
)
by = {}
for r in results:
    by.setdefault(r["source"], []).append((r["name"], r.get("values", r.get("extremes")), r.get("refused")))
for s, v in by.items():
    print(s, v)
print("skipped", skipped)
