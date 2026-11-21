"""Run pinned Warp testspeed and export its exact controls and contact counts.

From the Warp checkout: .venv/bin/python -P <script> <output.f32> <scene> <testspeed flags>
-P keeps this directory's warp.py from shadowing NVIDIA Warp. The output is little-endian float32 in step, world, actuator order. The
additional callback runs after each timed CUDA graph replay and synchronization.
"""

import json
import runpy
import sys

import numpy as np
from mujoco_warp._src import cli

output = sys.argv.pop(1)
unroll = cli.unroll


def export(fn, model, data, render, callback, ctrls):
    histogram = np.zeros(0, dtype=np.int64)
    step_means = []
    with open(output, "wb") as stream:
        def sample(step, trace, latency):
            nonlocal histogram
            callback(step, trace, latency)
            data.ctrl.numpy().astype("<f4", copy=False).tofile(stream)
            count = min(int(data.nacon.numpy()[0]), data.naconmax)
            worlds = data.contact.worldid.numpy()[:count]
            per_world = np.bincount(worlds, minlength=data.nworld)
            bins = np.bincount(per_world)
            if bins.size > histogram.size:
                histogram = np.pad(histogram, (0, bins.size - histogram.size))
            histogram[:bins.size] += bins
            step_means.append(count / data.nworld)

        result = unroll(fn, model, data, render, sample, ctrls)
    print(json.dumps({
        "worlds": data.nworld,
        "steps": len(step_means),
        "contactPointsHistogram": histogram.tolist(),
        "meanPointsBySimSecond": [
            float(np.mean(step_means[i:i + 500])) for i in range(0, len(step_means), 500)
        ],
    }))
    return result


cli.unroll = export
runpy.run_module("mujoco_warp.testspeed", run_name="__main__")
