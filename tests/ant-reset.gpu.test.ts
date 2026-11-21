import { test } from "bun:test";
import { antModel } from "../src/ant-rows";
import { CudaAntBatch, cudaAvailable } from "../src/cuda";
import { axisAngle, qmul, rotate } from "../src/humanoid-rows";
import { BODY_FLOATS } from "../src/scene";

const count = 4096;
for (const scale of [1, 0.585]) {
    test.skipIf(!cudaAvailable())(
        `CUDA Ant at ${scale}: per-world reset isolates half of ${count} worlds`,
        () => {
            const batch = new CudaAntBatch(count, scale);
            const unreset = new CudaAntBatch(count, scale);
            const fresh = new CudaAntBatch(count, scale);
            const { bodies, units } = antModel(scale);
            const states = new Float32Array(count * bodies.length * 16);
            const actions = (step: number) =>
                Float32Array.from({ length: count * 8 }, (_, i) => 0.003 * Math.sin(i + step));
            try {
                for (let step = 0; step < 6; step++) {
                    const a = actions(step);
                    for (const b of [batch, unreset]) {
                        b.setActions(a);
                        b.step();
                    }
                }
                const a = actions(6);
                for (const b of [batch, unreset, fresh]) b.setActions(a);
                for (let w = 0; w < count; w++) {
                    const q = axisAngle([0, 1, 0], w / 65536);
                    for (const [i, b] of bodies.entries()) {
                        const [x, y, z] = rotate(q, b.position);
                        states.set(
                            [
                                x + (w / 65536) * units.length,
                                y + 0.05 * units.length,
                                z,
                                0,
                                ...qmul(q, b.rotation),
                                ...[w / 32768, 0.04, -0.03].map((v) => v * units.linearVelocity),
                                0,
                                ...[0.04, 0.03, -0.02].map((v) => v * units.angularVelocity),
                                0,
                            ],
                            (w * bodies.length + i) * 16,
                        );
                    }
                }
                batch.reset(
                    Uint32Array.from({ length: count }, (_, i) => Number(i % 2 === 0)),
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
                            const expected = (w % 2 ? u : f)[key];
                            const start = w * stride;
                            for (let i = start; i < start + stride; i++)
                                if (a[key][i] !== expected[i])
                                    throw new Error(
                                        `step ${step} world ${w} ${key} word ${i - start} changed`,
                                    );
                        }
                    }
                    if (step === 0) {
                        const floats = new Float32Array(a.bodies.buffer);
                        for (let w = 0; w < count; w += 2)
                            for (let b = 0; b < bodies.length; b++) {
                                const row = (w * (1 + bodies.length) + 1 + b) * BODY_FLOATS;
                                const state = (w * bodies.length + b) * 16;
                                for (const [offset, lane, n] of [
                                    [60, 0, 3],
                                    [4, 4, 4],
                                    [8, 8, 3],
                                    [12, 12, 3],
                                ])
                                    for (let k = 0; k < n; k++)
                                        if (floats[row + offset + k] !== states[state + lane + k])
                                            throw new Error(
                                                `world ${w}, body ${b}, reset lost lane ${lane + k}`,
                                            );
                            }
                    }
                    if (step < 4) for (const b of [batch, unreset, fresh]) b.step();
                }
                for (const b of [batch, unreset, fresh]) b.synchronize();
            } finally {
                for (const b of [batch, unreset, fresh]) b.dispose();
            }
        },
        15_000,
    );
}
