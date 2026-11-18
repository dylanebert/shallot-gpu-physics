import { expect, test } from "bun:test";
import { openGpuApp } from "@dylanebert/shallot/testing/gpu";
import { GO1_HOME, Go1Batch, go1Model } from "../src";
import { BODY_FLOATS } from "../src/scene";

const count = 8192;

test("Go1 reset: 4096 worlds take per-world state; 4096 remain bit-equal to an unreset run", async () => {
    const app = await openGpuApp({
        defaults: false,
        plugins: [{ name: "Go1 reset test", gpu: {} }],
    });
    const device = app.world.gpu.device;
    device.pushErrorScope("validation");
    const batch = new Go1Batch(device, count);
    const unreset = new Go1Batch(device, count);
    const fresh = new Go1Batch(device, count);
    const model = go1Model();
    const states = new Float32Array(count * model.length * 16);
    try {
        for (let step = 0; step < 6; step++) {
            const targets = Float32Array.from(
                { length: count * 12 },
                (_, i) => GO1_HOME[i % 12] + 0.1 * Math.sin(i + step),
            );
            for (const b of [batch, unreset]) {
                device.queue.writeBuffer(b.targets, 0, targets);
                b.step();
            }
        }
        for (let w = 0; w < count; w++) {
            for (const [i, b] of model.entries()) {
                const o = (w * model.length + i) * 16;
                states.set(
                    [
                        b.position[0] + w / 65536,
                        b.position[1] + 0.05,
                        b.position[2],
                        0,
                        ...b.rotation,
                        w / 32768,
                        0.04,
                        -0.03,
                        0,
                        0.04,
                        0.03,
                        -0.02,
                        0,
                    ],
                    o,
                );
            }
        }
        device.queue.writeBuffer(
            batch.resetMask,
            0,
            Uint32Array.from({ length: count }, (_, w) => Number(w % 2 === 0)),
        );
        device.queue.writeBuffer(fresh.resetMask, 0, new Uint32Array(count).fill(1));
        const reset = device.createCommandEncoder();
        for (const b of [batch, fresh]) {
            device.queue.writeBuffer(b.resetStates, 0, states);
            b.encodeReset(reset);
        }
        device.queue.submit([reset.finish()]);
        for (let step = 0; step <= 4; step++) {
            const a = await batch.rows(),
                u = await unreset.rows(),
                f = await fresh.rows();
            for (const key of ["bodies", "joints", "contacts", "broad"] as const) {
                const stride = a[key].length / count;
                for (let w = 0; w < count; w++) {
                    const reference = (w % 2 === 0 ? f : u)[key];
                    const start = w * stride;
                    for (let i = start; i < start + stride; i++)
                        if (a[key][i] !== reference[i])
                            throw new Error(
                                `step ${step}, world ${w}, ${key} word ${i - start} changed`,
                            );
                }
            }
            if (step === 0) {
                const bodies = new Float32Array(a.bodies.buffer);
                for (let w = 0; w < count; w += 2)
                    for (let b = 0; b < model.length; b++) {
                        const row = (w * (1 + model.length) + 1 + b) * BODY_FLOATS;
                        const state = (w * model.length + b) * 16;
                        for (const [offset, lane, n] of [
                            [60, 0, 3],
                            [4, 4, 4],
                            [8, 8, 3],
                            [12, 12, 3],
                        ]) {
                            for (let k = 0; k < n; k++)
                                if (bodies[row + offset + k] !== states[state + lane + k])
                                    throw new Error(
                                        `world ${w}, body ${b}, reset does not install lane ${lane + k}`,
                                    );
                        }
                    }
            }
            const targets = Float32Array.from(
                { length: count * 12 },
                (_, i) => GO1_HOME[i % 12] + 0.1 * Math.cos(i + step),
            );
            for (const b of [batch, unreset, fresh]) {
                device.queue.writeBuffer(b.targets, 0, targets);
                if (step < 4) b.step();
            }
        }
        expect((await device.popErrorScope())?.message).toBeUndefined();
    } finally {
        for (const b of [batch, unreset, fresh]) b.dispose();
        app.dispose();
    }
}, 120_000);
