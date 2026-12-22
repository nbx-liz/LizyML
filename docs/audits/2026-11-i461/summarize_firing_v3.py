"""Print a firing_v3 json (default firing_v3.json)."""

import json
import sys
from pathlib import Path

name = sys.argv[1] if len(sys.argv) > 1 else "firing_v3.json"
d = json.loads((Path(__file__).parent / name).read_text())
print("argument names seen:", json.dumps(d["argument_names_seen"]))
for m, v in d["methods"].items():
    print(f"\n{m}: calls={v['calls']} tests={v['distinct_tests']} hit_tests={v['distinct_hit_tests']}")
    print("  walk_errors:", v["walk_errors"])
    for root, r in v["roots"].items():
        print(f"  root {root:24} checked={r['checked']:5} hits={r['hits']}")
    for t in v["hit_tests"]:
        print("  HIT", t)
print("\nload_config path-source:", json.dumps({k: v for k, v in d["load_config_path_source"].items()}))
