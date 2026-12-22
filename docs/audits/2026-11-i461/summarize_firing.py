"""Print the per-argument table of a firing json (default firing_v2.json)."""

import json
import sys
from pathlib import Path

name = sys.argv[1] if len(sys.argv) > 1 else "firing_v2.json"
d = json.loads((Path(__file__).parent / name).read_text())
print("parse_space patched:", d.get("parse_space_patched"))
print(f"{'entry':30} {'argument':24} {'calls':>6} {'tests':>6} {'hits':>5} {'hit_tests':>9}")
for entry, args in d["entries"].items():
    for arg, v in args.items():
        print(
            f"{entry:30} {arg:24} {v['calls']:6} {v['distinct_tests']:6} "
            f"{v['hits']:5} {v['distinct_hit_tests']:9}"
        )
print("\nhit ids:")
for entry, args in d["entries"].items():
    for arg, v in args.items():
        for t in v["hit_tests"]:
            print(f"  {entry} / {arg}: {t}")
print("distinct hit tests:", len(d["all_hit_tests"]))
