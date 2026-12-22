"""Static scan: digit runs of 641+ characters in tracked text files (read-only git)."""

from __future__ import annotations

import json
import re
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
RUN = re.compile(r"\d{641,}")
files = subprocess.run(
    ["git", "ls-files"], cwd=ROOT, capture_output=True, text=True, check=True
).stdout.splitlines()
hits = []
scanned = 0
for f in files:
    p = ROOT / f
    if not p.is_file():
        continue
    try:
        text = p.read_text(encoding="utf-8")
    except (UnicodeDecodeError, OSError):
        continue
    scanned += 1
    for m in RUN.finditer(text):
        hits.append({"file": f, "len": len(m.group()), "line": text.count("\n", 0, m.start()) + 1})
out = {"scanned_text_files": scanned, "hits": len(hits), "detail": hits}
(Path(__file__).parent / "static_scan.json").write_text(json.dumps(out, indent=1))
print(json.dumps({k: v for k, v in out.items() if k != "detail"}), [h["file"] for h in hits])
