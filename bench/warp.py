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


def command(*args):
    return subprocess.check_output(args, text=True).strip()


invalid = False


def load(label):
    global invalid
    from pathlib import Path

    env = dict(os.environ, BENCH_ROOT_PID=os.environ.get("BENCH_ROOT_PID", str(os.getpid())))
    snapshot = json.loads(subprocess.check_output(
        ["bun", str(Path(__file__).with_name("load.ts"))], text=True, env=env))
    invalid |= snapshot["competingCpu"] > 100
    print(json.dumps(dict(label=label, **snapshot)), flush=True)
    return snapshot["competingCpu"]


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
