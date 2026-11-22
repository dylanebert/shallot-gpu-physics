import { expect, test } from "bun:test";
import { createApp, Transform } from "@dylanebert/shallot";
import { getMassData } from "@dylanebert/shallot/standard/physics";
import { TIMEOUT } from "@dylanebert/shallot/testing";
import { AntPlugin, applyAntActions, spawnAnt } from "../src";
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
        TIMEOUT.gpu,
    );
}

for (const [scale, sink] of [
    [1, 0],
    [0.585, 0],
    [0.585, 0.2],
] as const) {
    const scenario = sink ? "penetrating reset" : "public spawn";
    test.skipIf(!cudaAvailable())(
        `CUDA Ant at ${scale}: ${scenario} matches CUDA`,
        async () => {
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
                if (sink) {
                    const states = new Float32Array(bodies.length * 16);
                    const t = app.world.storage(Transform);
                    for (const [i, b] of bodies.entries()) {
                        const y = b.position[1] - sink * scale;
                        t.translation.y.set(entities[i + 1], y);
                        states.set([b.position[0], y, b.position[2], 0, ...b.rotation], i * 16);
                    }
                    batch.reset(Uint32Array.of(1), states);
                }
                for (let step = 0; step < (sink ? 1 : 6); step++) {
                    if (step > 0) {
                        const actions = Float32Array.from(
                            { length: 8 },
                            (_, i) => 0.004 * Math.sin(i + step),
                        );
                        applyAntActions(app.world, entities, actions, scale);
                        batch.setActions(actions);
                    }
                    app.world.tick();
                    batch.step();
                    const f = new Float32Array(batch.rows().bodies.buffer);
                    const t = app.world.storage(Transform);
                    if (sink) {
                        const footSpeed = Math.max(
                            ...bodies.flatMap((b, i) => {
                                if (!b.foot) return [];
                                const pose = readPose(f, (i + 1) * BODY_FLOATS);
                                const startY =
                                    b.position[1] - sink * scale + rotate(b.rotation, b.foot)[1];
                                return [
                                    60 *
                                        (pose.position[1] +
                                            rotate(pose.rotation, b.foot)[1] -
                                            startY),
                                ];
                            }),
                        );
                        if (!(0 < footSpeed && footSpeed <= 3 * Math.sqrt(scale)))
                            throw new Error(`Ant foot rose at ${footSpeed} m/s`);
                    }
                    for (const [i, e] of entities.entries()) {
                        const { position, rotation } = readPose(f, i * BODY_FLOATS);
                        const p = [
                            t.translation.x.get(e),
                            t.translation.y.get(e),
                            t.translation.z.get(e),
                        ];
                        const q = [
                            t.rotation.x.get(e),
                            t.rotation.y.get(e),
                            t.rotation.z.get(e),
                            t.rotation.w.get(e),
                        ];
                        const sign = q.reduce((s, x, k) => s + x * rotation[k], 0) < 0 ? -1 : 1;
                        expect(Math.hypot(...p.map((x, k) => x - position[k]))).toBeLessThan(1e-3);
                        expect(
                            2 * Math.hypot(...q.map((x, k) => x - sign * rotation[k])),
                        ).toBeLessThan(1e-3);
                    }
                }
                if (sink) return;
                for (const [i, b] of bodies.entries()) {
                    const mass = getMassData(app.world, entities[i + 1]);
                    if (!mass) throw new Error(`Missing Ant mass data for body ${i}`);
                    expect(mass.mass).toBeCloseTo(b.mass, 6);
                    expect(mass.inertia.cx.x + mass.inertia.cy.y + mass.inertia.cz.z).toBeCloseTo(
                        b.inertia[0][0] + b.inertia[1][1] + b.inertia[2][2],
                        6,
                    );
                }
            } finally {
                batch.dispose();
                app.dispose();
            }
        },
        TIMEOUT.gpu,
    );
}
