import { expect, test } from "bun:test";
import { createApp, RevoluteJoint, Shape, Transform } from "@dylanebert/shallot";
import { getMassData } from "@dylanebert/shallot/standard/physics";
import { CudaOp3Batch, cudaAvailable } from "../src/cuda";
import { rotate } from "../src/humanoid-rows";
import { applyOp3Targets, OP3_HOME, Op3Plugin, op3Model, spawnOp3 } from "../src/op3";
import { BODY_FLOATS, readPose } from "../src/scene";

for (const [scale, sink] of [
    [1, 0],
    [1.83, 0],
    [1.83, 0.08],
] as const) {
    const scenario = sink ? "penetrating reset" : "public spawn";
    test.skipIf(!cudaAvailable())(`cuda: OP3 ${scenario} at ${scale}x`, async () => {
        let entities: number[] = [];
        const app = await createApp({
            defaults: false,
            plugins: [Op3Plugin],
            setup(world) {
                entities = spawnOp3(world, scale);
            },
        });
        const { world } = app;
        const batch = new CudaOp3Batch(1, scale);
        const model = op3Model(scale);
        const t = world.storage(Transform);
        try {
            if (sink) {
                const states = new Float32Array(model.length * 16);
                for (const [i, b] of model.entries()) {
                    const y = b.position[1] - sink * scale;
                    t.translation.y.set(entities[i + 1], y);
                    states.set([b.position[0], y, b.position[2], 0, ...b.rotation], i * 16);
                }
                batch.reset(Uint32Array.of(1), states);
            }
            for (let step = 0; step < (sink ? 1 : 2); step++) {
                if (step > 0) {
                    const targets = Float32Array.from(OP3_HOME, (q, i) => q + 0.002 * Math.sin(i));
                    applyOp3Targets(world, entities, targets, scale);
                    batch.setTargets(targets);
                    batch.applyTargets();
                }
                world.tick();
                batch.step();
                const bodies = new Float32Array(batch.rows().bodies.buffer);
                if (sink) {
                    const footSpeed = Math.max(
                        ...model.flatMap((b, i) => {
                            const pose = readPose(bodies, (i + 1) * BODY_FLOATS);
                            return b.feet.map(({ center }) => {
                                const startY =
                                    b.position[1] - sink * scale + rotate(b.rotation, center)[1];
                                return (
                                    60 *
                                    (pose.position[1] + rotate(pose.rotation, center)[1] - startY)
                                );
                            });
                        }),
                    );
                    // The 3 m/s bias cap makes this fixture's soles rise at only 3.44 m/s.
                    // Foot motion includes rotation, so the measured rise is not the solver bias.
                    if (!(3.6 < footSpeed && footSpeed <= 3 * Math.sqrt(scale)))
                        throw new Error(`OP3 foot rose at ${footSpeed} m/s`);
                }
                for (const [i, e] of entities.entries()) {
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
                    const { position, rotation } = readPose(bodies, i * BODY_FLOATS);
                    const sign = q.reduce((s, x, j) => s + x * rotation[j], 0) < 0 ? -1 : 1;
                    const meters = Math.hypot(...p.map((x, j) => x - position[j]));
                    const radians = 2 * Math.hypot(...q.map((x, j) => x - sign * rotation[j]));
                    if (!(meters < 1e-3 && radians < 1e-3))
                        throw new Error(
                            `spawn step ${step} body ${i}: ${meters} m, ${radians} rad`,
                        );
                }
            }
            if (sink) return;
            const joints = world.storage(RevoluteJoint);
            const shapes = world.storage(Shape);
            const colliders = [...world.query([Shape])];
            const parents = colliders.map((e) => shapes.body.get(e) || e);
            expect(parents.toSorted((a, b) => a - b)).toEqual(
                [
                    entities[0],
                    ...model.flatMap((b, i) => b.geometries.map(() => entities[i + 1])),
                ].toSorted((a, b) => a - b),
            );
            // Shape masks allow distinct bodies to collide. Joints and explicit exclusions
            // filter body pairs separately.
            for (const [i, a] of colliders.entries())
                for (let j = i + 1; j < colliders.length; j++) {
                    if (parents[i] === parents[j]) continue;
                    const b = colliders[j];
                    expect(shapes.filterCategoryLow.get(a) & shapes.filterMaskLow.get(b)).not.toBe(
                        0,
                    );
                    expect(shapes.filterCategoryLow.get(b) & shapes.filterMaskLow.get(a)).not.toBe(
                        0,
                    );
                }
            const revolutes = [...world.query([RevoluteJoint])];
            expect(revolutes.length).toBe(20);
            for (const e of revolutes) expect(joints.enableLimit.get(e)).toBe(0);
            for (const [i, b] of model.entries()) {
                const m = getMassData(world, entities[i + 1])!;
                expect(m.mass).toBeCloseTo(b.mass, 5);
                expect(m.inertia.cx.x + m.inertia.cy.y + m.inertia.cz.z).toBeCloseTo(
                    b.inertia[0][0] + b.inertia[1][1] + b.inertia[2][2],
                    5,
                );
            }
        } finally {
            batch.dispose();
            await app.dispose();
        }
    });
}
