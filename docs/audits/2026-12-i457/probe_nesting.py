"""#457: which nesting depth makes the integer scan or a record decoder raise."""

from lizyml.core.magnitude import _find_long_int
from lizyml.tuning.lineage_records import decode_round, decode_study

for depth in (5, 500, 900, 2000, 100_000):
    nested = []
    for _ in range(depth):
        nested = [nested]
    for label, call in (
        ("scan", lambda: _find_long_int({"nested": nested}, (), set())),
        ("round", lambda: decode_round({"nested": nested})),
        ("declaration", lambda: decode_round({"declaration": nested})),
        ("study", lambda: decode_study({"schema": 1, "nested": nested})),
    ):
        try:
            print(depth, label, "->", type(call()).__name__)
        except Exception as e:
            print(depth, label, "raises", type(e).__name__)
