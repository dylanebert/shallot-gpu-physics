import { test } from "bun:test";
import { BROAD_HEADER } from "../src/broadphase";
import { CudaOp3Batch, cudaAvailable } from "../src/cuda";
import { OP3_HOME, op3Model, op3Scale } from "../src/op3-rows";
import { BODY_FLOATS } from "../src/scene";

const count = 8192;
for (const scale of [1, 1.83]) {
    test.skipIf(!cudaAvailable())(
        `cuda: OP3 ${scale}x reset isolates 4096 other worlds`,
        () => {
            const batch = new CudaOp3Batch(count, scale);
            const unreset = new CudaOp3Batch(count, scale);
            const fresh = new CudaOp3Batch(count, scale);
            const model = op3Model(scale);
            const factors = op3Scale(scale);
            const stride = model.length * 16;
            const states = new Float32Array(count * stride);
            const mask = Uint32Array.from({ length: count }, (_, w) => Number(w % 2 === 0));
            try {
                const step = (batches: CudaOp3Batch[], frame: number) => {
                    const targets = Float32Array.from(
                        { length: count * OP3_HOME.length },
                        (_, i) => OP3_HOME[i % OP3_HOME.length] + 0.01 * Math.cos(i + frame),
                    );
                    for (const b of batches) {
                        b.setTargets(targets);
                        b.applyTargets();
                        b.step();
                    }
                };
                step([batch, unreset], 0);
                for (let w = 0; w < count; w++)
                    for (const [i, b] of model.entries()) {
                        states.set(
                            [
                                b.position[0] + (w * scale) / 65536,
                                b.position[1] + 0.5 * scale,
                                b.position[2],
                                0,
                                ...b.rotation,
                                (w * factors.linearVelocity) / 32768,
                                0.04,
                                -0.03,
                                0,
                                0.04 * factors.angularVelocity,
                                0.03,
                                -0.02,
                                0,
                            ],
                            w * stride + i * 16,
                        );
                    }
                batch.reset(mask, states);
                fresh.reset(new Uint32Array(count).fill(1), states);
                for (let frame = 0; frame <= 4; frame++) {
                    const r = batch.rows(),
                        u = unreset.rows(),
                        f = fresh.rows();
                    for (const name of ["bodies", "joints", "contacts", "broad"] as const) {
                        const size = r[name].length / count;
                        for (let w = 0; w < count; w++) {
                            const reference = (mask[w] ? f : u)[name];
                            for (let i = w * size; i < (w + 1) * size; i++)
                                if (r[name][i] !== reference[i])
                                    throw new Error(
                                        `frame ${frame} world ${w}: ${name}[${i % size}]`,
                                    );
                        }
                    }
                    if (frame === 0) {
                        const fat = new Float32Array(r.broad.buffer);
                        for (let w = 0; w < count; w += 2)
                            for (let s = 1; s <= 4; s++) {
                                const lowerY =
                                    fat[(w * fat.length) / count + BROAD_HEADER + 8 * s + 1];
                                if (!(lowerY > 0.3 * scale))
                                    throw new Error(
                                        `world ${w} sole ${s}: stale reset bounds (${lowerY})`,
                                    );
                            }
                        const bodies = new Float32Array(r.bodies.buffer);
                        for (let w = 0; w < count; w += 2)
                            for (let i = 0; i < model.length; i++) {
                                const row = (w * (model.length + 1) + i + 1) * BODY_FLOATS;
                                const state = w * stride + i * 16;
                                for (const [lane, word, n] of [
                                    [60, 0, 3],
                                    [4, 4, 4],
                                    [8, 8, 3],
                                    [12, 12, 3],
                                ])
                                    for (let k = 0; k < n; k++)
                                        if (bodies[row + lane + k] !== states[state + word + k])
                                            throw new Error(
                                                `world ${w} body ${i}: omitted reset lane ${word + k}`,
                                            );
                            }
                    }
                    if (frame < 4) step([batch, unreset, fresh], frame + 1);
                }
            } finally {
                for (const b of [batch, unreset, fresh]) b.dispose();
            }
        },
        60_000,
    );
}
