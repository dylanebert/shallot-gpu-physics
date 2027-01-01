import { expect, test } from "bun:test";
import { createApp, Transform } from "@dylanebert/shallot";
import { AntPlugin, spawnAnt } from "../src";
import { antModel } from "../src/ant-rows";
import { CudaAntBatch, cudaAvailable } from "../src/cuda";
import { rotate } from "../src/humanoid-rows";
import { BODY_FLOATS, readPose } from "../src/scene";

for (const scale of [1, 0.585]) {
    test.skipIf(!cudaAvailable())(
        `CUDA Ant at ${scale}: clamped motor torque follows its MJCF axis and action`,
        () => {
            const inputs = [-1.25, 1.25, -0.375, 0.625];
            const batch = new CudaAntBatch(inputs.length, scale);
            try {
                const { motors, bodies } = antModel(scale);
                for (const [i, { a, b, axis }] of motors.entries()) {
                    const actions = new Float32Array(inputs.length * motors.length);
                    for (const [w, u] of inputs.entries()) actions[w * motors.length + i] = u;
                    batch.setActions(actions);
                    batch.applyActions();
                    const f = new Float32Array(batch.rows().bodies.buffer);
                    const dir = rotate(bodies[a - 1].rotation, axis);
                    for (const [w, u] of [-1, 1, -0.375, 0.625].entries())
                        for (const [body, sign] of [
                            [a, -1],
                            [b, 1],
                        ]) {
                            const o = (w * (bodies.length + 1) + body) * BODY_FLOATS + 56;
                            const t = dir.map((x) => sign * u * 150 * scale ** 4 * x);
                            expect(Math.hypot(...t.map((x, k) => x - f[o + k]))).toBeLessThan(1e-4);
                        }
                }
            } finally {
                batch.dispose();
            }
        },
    );
}

test.skipIf(!cudaAvailable())(
    "Ant reset into the ground is pushed out as on standard physics",
    async () => {
        const scale = 0.585;
        const sink = 0.2 * scale;
        let entities: number[] = [];
        const app = await createApp({
            defaults: false,
            plugins: [AntPlugin],
            setup(world) {
                entities = spawnAnt(world, scale);
            },
        });
        const batch = new CudaAntBatch(1, scale);
        try {
            const { bodies } = antModel(scale);
            const t = app.world.storage(Transform);
            const states = bodies.flatMap(({ position: [x, y, z], rotation }, i) => {
                t.translation.y.set(entities[i + 1], y - sink);
                return [x, y - sink, z, 0, ...rotation, 0, 0, 0, 0, 0, 0, 0, 0];
            });
            batch.reset(Uint32Array.of(1), Float32Array.from(states));
            app.world.tick();
            batch.step();
            const f = new Float32Array(batch.rows().bodies.buffer);
            const rise = bodies.flatMap(({ position, rotation, foot }, i) => {
                if (!foot) return [];
                const pose = readPose(f, (i + 1) * BODY_FLOATS);
                const start = position[1] - sink + rotate(rotation, foot)[1];
                return [60 * (pose.position[1] + rotate(pose.rotation, foot)[1] - start)];
            });
            const speed = Math.max(...rise);
            expect(speed).toBeGreaterThan(0);
            expect(speed).toBeLessThanOrEqual(3 * Math.sqrt(scale));
            for (const [i, e] of entities.entries()) {
                const { position, rotation } = readPose(f, i * BODY_FLOATS);
                const p = [t.translation.x, t.translation.y, t.translation.z].map((v) => v.get(e));
                const q = [t.rotation.x, t.rotation.y, t.rotation.z, t.rotation.w].map((v) =>
                    v.get(e),
                );
                const sign = q.reduce((s, x, k) => s + x * rotation[k], 0) < 0 ? -1 : 1;
                expect(Math.hypot(...p.map((x, k) => x - position[k]))).toBeLessThan(1e-3);
                expect(2 * Math.hypot(...q.map((x, k) => x - sign * rotation[k]))).toBeLessThan(
                    1e-3,
                );
            }
        } finally {
            batch.dispose();
            app.dispose();
        }
    },
);
