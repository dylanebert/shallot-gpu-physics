#!/usr/bin/env bash
# Fixed four attempts on the unchanged port; never retry an invalid or slow attempt.
set -u
printf '%s\n' 'Port 2b98f33; exactly four attempts; humanoid 2048 worlds; 1000 steps; unchanged synchronized boundary.'
printf '%s\n' 'CPU: competing interval CPU >100% invalidates. GPU: any foreign PID SM >5% in a pmon sample invalidates the whole run.'
printf '%s\n' 'GPU policy covers the whole monitor lifetime, including warmup/profile/drain. Warp recorded runs are not GPU-gated or remeasured.'
printf '%s\n' 'Check: two lowest load-valid synchronized rates agree within 5%, lowest >15167 sim-s/s. No fifth attempt.'
sha256sum src/batch.ts src/contacts.ts src/broadphase.ts bench/cartpole.ts bench/gpu-load.ts
nvidia-smi --query-gpu=timestamp,pstate,clocks.sm,clocks.mem,temperature.gpu,power.draw,utilization.gpu --format=csv -lms 100 > four-clocks.csv &
clock=$!
trap 'kill "$clock" 2>/dev/null || true' EXIT
for run in 1 2 3 4; do
    date -u +%FT%TZ > "four-$run.time"
    timeout 3600 bun bench/cartpole.ts humanoid 2048 > "four-$run.log" 2>&1
    status=$?
    printf 'exit=%s\n' "$status" >> "four-$run.time"
    date -u +%FT%TZ >> "four-$run.time"
    printf 'attempt=%s exit=%s\n' "$run" "$status"
done
