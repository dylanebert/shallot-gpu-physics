#!/usr/bin/env bash
# Run from the scratch physics checkout. One attempt; an invalid run ends it.
set -eu
root=$(pwd)
export BENCH_ROOT_PID=$$
mode=${1:?usage: bash bench/qualify.sh warp|port}
case "$mode" in warp|port) ;; *) exit 2 ;; esac
marker="$root/qualification.done"
rm -f "$marker"
finish() {
    status=$?
    printf '%s mode=%s exit=%s\n' "$(date -u +%FT%TZ)" "$mode" "$status" > "$marker"
}
trap finish EXIT
trap 'exit 143' TERM
trap 'exit 130' INT
if [ "$mode" = warp ] && [ -f "$root/warp-pair.qualified" ]; then
    echo 'Reusing qualified Warp pair'; exit 0
fi
if [ "$mode" = port ]; then
    test -f "$root/warp-pair.qualified" || { echo 'Qualify the Warp pair first'; exit 1; }
    rm -f "$root/port-pair.qualified"
fi
while ! bun -e 'import { hostLoad } from "./bench/load"; const load = hostLoad(); console.log(JSON.stringify(load)); process.exit(load.competingCpu > 100 ? 1 : 0);'; do
    sleep 60
done
for run in 1 2; do
    if [ "$mode" = port ]; then
        bun bench/cartpole.ts > "$root/port-$run.log" 2>&1
    else
        (
            cd "$HOME/kex/reference/mujoco-warp"
            .venv/bin/python "$root/bench/warp.py" \
                "$HOME/kex/reference/mujoco-playground/mujoco_playground/_src/dm_control_suite/xmls/cartpole.xml"
        ) > "$root/warp-$run.log" 2>&1
    fi
done
python3 - "$mode" <<'PY'
import json
import sys
from pathlib import Path
mode = sys.argv[1]
def rows(run):
    result = {}
    count = None
    for line in Path(f"{mode}-{run}.log").read_text().splitlines():
        try:
            data = json.loads(line)
        except ValueError:
            continue
        if mode == "warp":
            if "diagnostic" in data:
                count = data["count"]
            if "steps_per_second" in data and "step" not in data:
                result[count] = data["steps_per_second"]
        elif "worldStepsPerSecond" in data:
            result[(data["count"], data["boundary"])] = data["worldStepsPerSecond"]
    return result
first, second = rows(1), rows(2)
assert len(first) == (8 if mode == "warp" else 16) and first.keys() == second.keys(), "incomplete pair"
for key in first:
    difference = abs(first[key] - second[key]) / min(first[key], second[key])
    print(key, first[key], second[key], difference * 100, flush=True)
    assert difference <= 0.05, f"{key}: pair differs by >5%"
Path(f"{mode}-pair.qualified").write_text("Both runs load-valid; throughput rows agree within 5%.\n")
PY
