import { test as bunTest, expect } from "bun:test";
import { GO1_HOME, go1Model } from "../src";
import { BODY_FLOATS } from "../src/scene";
import { GO1_BACKENDS } from "./go1-backend";

const count = 8192;

for (const backend of GO1_BACKENDS) {
    const test = bunTest.skipIf(backend.skip ?? false);
    test(`${backend.name}: Go1 reset: 4096 worlds take per-world state; 4096 remain bit-equal to an unreset run`, async () => {
        const batch = await backend.open(count);
        const unreset = await backend.open(count);
        const fresh = await backend.open(count);
        const model = go1Model();
        const states = new Float32Array(count * model.length * 16);
        try {
            for (let step = 0; step < 6; step++) {
                const targets = Float32Array.from(
                    { length: count * 12 },
                    (_, i) => GO1_HOME[i % 12] + 0.1 * Math.sin(i + step),
                );
                for (const b of [batch, unreset]) {
                    b.setTargets(targets);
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
            batch.reset(
                Uint32Array.from({ length: count }, (_, w) => Number(w % 2 === 0)),
                states,
            );
            fresh.reset(new Uint32Array(count).fill(1), states);
            for (let step = 0; step <= 4; step++) {
                // Compare every word, without retaining gigabytes of dense contact readbacks.
                const window = 128;
                for (let first = 0; first < count; first += window) {
                    const a = await batch.rows(window, first),
                        u = await unreset.rows(window, first),
                        f = await fresh.rows(window, first);
                    for (const key of ["bodies", "joints", "contacts", "broad"] as const) {
                        const stride = a[key].length / window;
                        const actual = Buffer.from(a[key].buffer);
                        const unresetBytes = Buffer.from(u[key].buffer);
                        const freshBytes = Buffer.from(f[key].buffer);
                        for (let w = 0; w < window; w++) {
                            const reset = (first + w) % 2 === 0;
                            const start = w * stride,
                                end = start + stride;
                            const reference = reset ? freshBytes : unresetBytes;
                            if (
                                actual.compare(
                                    reference,
                                    4 * start,
                                    4 * end,
                                    4 * start,
                                    4 * end,
                                ) === 0
                            )
                                continue;
                            const words = (reset ? f : u)[key];
                            for (let i = start; i < end; i++)
                                if (a[key][i] !== words[i])
                                    throw new Error(
                                        `step ${step}, world ${first + w}, ${key} word ${i - start} changed`,
                                    );
                        }
                    }
                }
                if (step === 0) {
                    const bodies = new Float32Array((await batch.bodyRows()).buffer);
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
                    b.setTargets(targets);
                    if (step < 4) b.step();
                }
            }
            for (const b of [batch, unreset, fresh])
                expect(await b.validationError()).toBeUndefined();
        } finally {
            for (const b of [batch, unreset, fresh]) b.dispose();
        }
    }, 120_000);
}
