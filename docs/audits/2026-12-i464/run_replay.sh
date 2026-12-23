#!/usr/bin/env bash
# Run the whole test suite under replay_seed_entries.py, in three shards.
#
#   HEAVY_THREADS=2 bash .../heavy.sh replay464 5400 \
#       bash docs/audits/2026-12-i464/run_replay.sh <output-dir>
set -uo pipefail
OUT="${1:?output directory}"
mkdir -p "$OUT"
export PYTHONPATH="docs/audits/2026-12-i464:."
pids=()
for shard in 0 1 2; do
    SEED_REPLAY_SHARD="$shard/3" SEED_REPLAY_OUT="$OUT/shard$shard.json" \
        .venv/bin/python -m pytest tests/ -m "" -p replay_seed_entries -q \
        -p no:cacheprovider >"$OUT/shard$shard.log" 2>&1 &
    pids+=("$!")
done
status=0
for pid in "${pids[@]}"; do
    wait "$pid" || status=1
done
tail -n 3 "$OUT"/shard?.log
exit "$status"
