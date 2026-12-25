#!/usr/bin/env bash
# Run from the repository root, through heavy.sh. Each part runs its processes at
# the same time, one thread each.
#
#   run_probes.sh versions <output-dir> <version>=<site-dir>...
#       probe_model.py, probe_sampler.py and probe_seed.py on each Optuna. <site-dir> goes first on
#       PYTHONPATH; it holds that Optuna (and cmaes, which 3.1.0 imports).
#   run_probes.sh quality <output-dir>
#   run_probes.sh suite <output-dir>
#       every test file that names a storage or a study, under the H-0156 rule
set -uo pipefail
HERE="docs/audits/2026-12-i482"
PART="${1:?part}"
OUT="${2:?output directory}"
shift 2
mkdir -p "$OUT"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 LIGHTGBM_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1
PY=.venv/bin/python
pids=()
status=0
case "$PART" in
versions)
    [ "$#" -gt 0 ] || { echo "versions needs <version>=<site-dir>" >&2; exit 2; }
    for item in "$@"; do
        version="${item%%=*}"
        path="${item#*=}:$HERE:."
        for probe in model sampler seed; do
            PYTHONPATH="$path" $PY -W ignore "$HERE/probe_$probe.py" \
                >"$OUT/$probe-$version.txt" 2>"$OUT/$probe-$version.err" &
            pids+=("$!")
        done
    done
    ;;
quality)
    for stop in 5 9; do
        for first in 1000 1150; do
            PYTHONPATH="$HERE:." $PY -W ignore "$HERE/probe_quality.py" \
                run "$first" 150 "$stop" >"$OUT/quality-$stop-$first.json" &
            pids+=("$!")
        done
    done
    ;;
suite)
    export SEED_RULE=started PYTHONPATH="$HERE:."
    mapfile -t files < <(grep -rlE "storage|study_name" tests --include="test_*.py" | sort)
    for shard in 0 1 2 3; do
        part=()
        for i in "${!files[@]}"; do
            [ $((i % 4)) = "$shard" ] && part+=("${files[$i]}")
        done
        $PY -m pytest "${part[@]}" -m "" -p candidate -q -p no:cacheprovider \
            >"$OUT/suite-$shard.log" 2>&1 &
        pids+=("$!")
    done
    ;;
*)
    echo "unknown part $PART" >&2
    exit 2
    ;;
esac
for pid in "${pids[@]}"; do
    wait "$pid" || status=1
done
if [ "$PART" = quality ]; then
    $PY "$HERE/probe_quality.py" report "$OUT"/quality-*.json || status=1
fi
[ "$PART" = suite ] && tail -n 4 "$OUT"/suite-*.log
exit "$status"
