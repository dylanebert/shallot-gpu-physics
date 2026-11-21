import { test as bunTest, expect } from "bun:test";
import { BERKELEY_HOME, berkeleyModel } from "../src/berkeley-rows";
import { CudaBerkeleyHumanoidBatch, cudaAvailable } from "../src/cuda";
import { axisAngle, qmul, rotate } from "../src/humanoid-rows";
import { BODY_FLOATS } from "../src/scene";

const count = 8192;

const test = bunTest.skipIf(!cudaAvailable());
test(`CUDA: Berkeley reset: 4096 worlds take per-world state; 4096 remain bit-equal to an unreset run`, async () => {
    const batch = new CudaBerkeleyHumanoidBatch(count);
    const unreset = new CudaBerkeleyHumanoidBatch(count);
    const fresh = new CudaBerkeleyHumanoidBatch(count);
    const model = berkeleyModel();
    const states = new Float32Array(count * model.length * 16);
    try {
        for (let step = 0; step < 6; step++) {
            const targets = Float32Array.from(
                { length: count * 12 },
                (_, i) => BERKELEY_HOME[i % 12] + 0.1 * Math.sin(i + step),
            );
            for (const b of [batch, unreset]) {
                b.setTargets(targets);
                b.step();
            }
        }
        for (let w = 0; w < count; w++) {
            const yaw = axisAngle([0, 1, 0], w / 8192);
            for (const [i, b] of model.entries()) {
                const p = rotate(yaw, b.position);
                const o = (w * model.length + i) * 16;
                states.set(
                    [
                        p[0] + w / 65536,
                        p[1] + 0.05,
                        p[2],
                        0,
                        ...qmul(yaw, b.rotation),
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
            const a = batch.rows(),
                u = unreset.rows(),
                f = fresh.rows();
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
                (_, i) => BERKELEY_HOME[i % 12] + 0.1 * Math.cos(i + step),
            );
            for (const b of [batch, unreset, fresh]) {
                b.setTargets(targets);
                if (step < 4) b.step();
            }
        }
        for (const b of [batch, unreset, fresh]) expect(b.validationError()).toBeUndefined();
    } finally {
        for (const b of [batch, unreset, fresh]) b.dispose();
    }
}, 120_000);
