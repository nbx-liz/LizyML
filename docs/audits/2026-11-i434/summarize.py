"""Print a compact view of a probe JSON: summarize.py <json>."""

import json
import sys

d = json.load(open(sys.argv[1]))
print(d["versions"])
for sec in ("choices", "ranges", "inner_valid"):
    for k, v in d[sec].items():
        tr = v.get("tune_raised") or {}
        print(
            k,
            "|",
            v["classification"],
            v.get("states"),
            v.get("drawn"),
            "|",
            tr.get("message", "")[:100],
            "|",
            tr.get("first_error", "")[:100],
            "|",
            (v.get("first_fail") or "")[:100],
            "|",
            v.get("inner_valid_class", ""),
            v.get("error", ""),
        )
