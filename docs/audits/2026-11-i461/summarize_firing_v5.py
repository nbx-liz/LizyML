"""Print a firing_v5 json (default firing_v5.json)."""

import json
import sys
from pathlib import Path

name = sys.argv[1] if len(sys.argv) > 1 else "firing_v5.json"
d = json.loads((Path(__file__).parent / name).read_text())
print("argument names seen:", json.dumps(d["argument_names_seen"]))
for m, v in d["methods"].items():
    print(f"\n{m}: calls={v['calls']} tests={v['distinct_tests']} hit_tests={v['distinct_hit_tests']}")
    print("  walk_errors:", v["walk_errors"])
    print("  opaque (root:type -> count):", v["opaque_by_root_and_type"])
    print("  config_not_exact:", v["config_not_exact_by_type"], "schema_models_entered:", v["schema_models_entered"])
    for root, r in v["roots"].items():
        print(f"  root {root:24} checked={r['checked']:5} hits={r['hits']}")
    for t in v["hit_tests"]:
        print("  HIT", t)
