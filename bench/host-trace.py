"""Linux per-thread scheduling samples, a separate observer included in the CPU load gate.
Usage: python3 bench/host-trace.py BENCH_PID COMPOSITOR_PID
No scheduling, clock, priority or compositor settings are changed.
"""
import json
import os
from pathlib import Path
import sys
import time

pids = [int(p) for p in sys.argv[1:]]
previous = {}
print(json.dumps({"pids": pids, "intervalSeconds": 0.02, "clockTicks": os.sysconf("SC_CLK_TCK")}), flush=True)
while Path(f"/proc/{pids[0]}").exists():
    start = time.time_ns()
    rows = []
    # The benchmark may be launched through timeout; include its descendants.
    observed = set(pids)
    pending = [pids[0]]
    while pending:
        parent = pending.pop()
        try:
            children = Path(f"/proc/{parent}/task/{parent}/children").read_text().split()
        except FileNotFoundError:
            continue
        for child in map(int, children):
            if child not in observed:
                observed.add(child)
                pending.append(child)
    for pid in observed:
        try:
            tasks = list(Path(f"/proc/{pid}/task").iterdir())
        except FileNotFoundError:
            continue
        for task in tasks:
            try:
                raw = (task / "stat").read_text()
                fields = raw[raw.rfind(")") + 2:].split()
                ticks = int(fields[11]) + int(fields[12])
                runtime, waiting, schedules = map(int, (task / "schedstat").read_text().split())
                values = (ticks, runtime, waiting, schedules)
                key = (pid, int(task.name))
                old = previous.get(key, values)
                previous[key] = values
                delta = [a - b for a, b in zip(values, old)]
                if any(delta):
                    rows.append({"pid": pid, "tid": key[1], "name": raw[raw.find("(")+1:raw.rfind(")")], "state": fields[0], "cpu": int(fields[36]), "deltaTicksRuntimeWaitSchedules": delta})
            except (FileNotFoundError, ProcessLookupError):
                continue
    print(json.dumps({"timeMs": start / 1e6, "scanMs": (time.time_ns() - start) / 1e6, "threads": rows}), flush=True)
    time.sleep(max(0, 0.02 - (time.time_ns() - start) / 1e9))
