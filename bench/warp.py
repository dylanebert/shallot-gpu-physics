"""Run unmodified testspeed throughput, then its separate event-trace diagnostic.

Usage: <mujoco-warp venv>/bin/python bench/warp.py <cartpole.xml> [world counts...]
Run from the pinned mujoco-warp checkout so its git revision is recorded.
"""

import importlib.metadata
import json
import os
import platform
import subprocess
import sys
from datetime import datetime, timezone


def command(*args):
    return subprocess.check_output(args, text=True).strip()


invalid = False


def load(label):
    global invalid
    processes = []
    root_pid = int(os.environ.get("BENCH_ROOT_PID", os.getpid()))
    for line in command("ps", "-axo", "pid=,ppid=,%cpu=,args=").splitlines():
        pid, ppid, cpu, args = line.split(maxsplit=3)
        processes.append(dict(pid=int(pid), ppid=int(ppid), cpu=float(cpu), args=args))
    own = {root_pid}
    previous = 0
    while previous != len(own):
        previous = len(own)
        for process in processes:
            if process["ppid"] in own:
                own.add(process["pid"])
    processes = sorted((p for p in processes if p["pid"] not in own), key=lambda p: p["cpu"], reverse=True)[:5]
    total = sum(p["cpu"] for p in processes)
    invalid |= total > 100
    print(json.dumps(dict(label=label, time=datetime.now(timezone.utc).isoformat(),
                          load1=os.getloadavg()[0], benchmarkRootPid=root_pid,
                          processes=processes, competingCpu=total)), flush=True)
    return total


def clocks():
    print(command("nvidia-smi", "--query-gpu=name,driver_version,clocks.sm,clocks.mem,pstate,temperature.gpu,power.draw,utilization.gpu", "--format=csv"), flush=True)


if load("start") > 100:
    raise SystemExit("Competing CPU exceeds 100%; refusing to start")
clocks()
print(json.dumps(dict(host=platform.node(), platform=platform.platform(), python=sys.version,
                      revision=command("git", "rev-parse", "HEAD"),
                      versions={p: importlib.metadata.version(p) for p in ["mujoco-warp", "mujoco", "warp-lang", "numpy"]})), flush=True)
print("Boundary: unmodified testspeed defaults, 1000 steps, per-step captured graph launch+synchronize wall intervals summed; callback readbacks outside intervals. Event trace is a separate invocation. Compilation excluded. No model overrides.", flush=True)
for count in map(int, sys.argv[2:] or [1024, 2048, 4096, 8192, 16384, 32768, 65536, 131072]):
    for trace in [False, True]:
        args = [sys.executable, "-m", "mujoco_warp.testspeed", sys.argv[1], "--nworld", str(count), "--format=json"]
        if trace:
            args.append("--event_trace")
        print(json.dumps(dict(count=count, diagnostic=trace, command=args)), flush=True)
        subprocess.run(args, check=True)
        load(f"after {count} trace={trace}")
load("end")
clocks()
print("Run INVALID" if invalid else "Run valid", flush=True)
sys.exit(int(invalid))
