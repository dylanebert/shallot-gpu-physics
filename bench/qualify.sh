#!/usr/bin/env bash
# Run from the scratch physics checkout. One attempt; an invalid run ends it.
set -u
root=$(pwd)
marker="$root/qualification.done"
rm -f "$marker"
finish() {
    status=$?
    printf '%s exit=%s\n' "$(date -u +%FT%TZ)" "$status" > "$marker"
}
trap finish EXIT
while ! bun -e 'import { hostLoad } from "./bench/load"; const load = hostLoad(); console.log(JSON.stringify(load)); process.exit(load.competingCpu > 100 ? 1 : 0);'; do
    sleep 60
done
for run in 1 2; do
    bun bench/cartpole.ts > "$root/port-$run.log" 2>&1 || exit $?
    (
        cd "$HOME/kex/reference/mujoco-warp" || exit
        .venv/bin/python "$root/bench/warp.py" \
            "$HOME/kex/reference/mujoco-playground/mujoco_playground/_src/dm_control_suite/xmls/cartpole.xml"
    ) > "$root/warp-$run.log" 2>&1 || exit $?
done
