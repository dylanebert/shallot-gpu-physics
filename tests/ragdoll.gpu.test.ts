import { expect, setDefaultTimeout, test } from "bun:test";
import { createApp, StandardPhysicsPlugin, Transform } from "@dylanebert/shallot";
import { PhysicsEvents } from "@dylanebert/shallot/standard/physics";
import { TIMEOUT } from "@dylanebert/shallot/testing";
import { type Pose, spawnRagdoll } from "../src";
import { CudaRagdollBatch, cudaAvailable } from "../src/cuda";
import { BODY_FLOATS, readPose } from "../src/scene";

setDefaultTimeout(Math.max(TIMEOUT.gpu, 120_000));

function error(a: Pose, b: Pose): [number, number] {
    const position = Math.hypot(...a.position.map((v, i) => v - b.position[i]));
    const sign = a.rotation.reduce((s, v, i) => s + v * b.rotation[i], 0) < 0 ? -1 : 1;
    const delta = Math.hypot(...a.rotation.map((v, i) => v - sign * b.rotation[i]));
    const sum = Math.hypot(...a.rotation.map((v, i) => v + sign * b.rotation[i]));
    return [position, 4 * Math.atan2(delta, sum)];
}

for (const count of [1, 1024]) {
    test.skipIf(!cudaAvailable())(
        `cuda: ${count} ragdolls: free-flight parity and grounded at three seconds`,
        async () => {
            let entities: number[] = [];
            const app = await createApp({
                defaults: false,
                plugins: [StandardPhysicsPlugin],
                setup(world) {
                    entities = spawnRagdoll(world, true);
                },
            });
            const batch = new CudaRagdollBatch(count);
            const values = () => new Float32Array(batch.rows().bodies.buffer);
            const readPoses = () => {
                const rows = values();
                return Array.from({ length: rows.length / BODY_FLOATS }, (_, i) =>
                    readPose(rows, i * BODY_FLOATS),
                );
            };
            let maxPosition = 0,
                maxRotation = 0,
                initialPosition = 0,
                initialRotation = 0,
                firstContact = 0,
                firstGroundContact = 0;
            try {
                batch.capture();
                let poses: Pose[] = [],
                    initial: Pose[] = [],
                    firstStep: Pose[] = [];
                for (let step = 0; step <= 180; step++) {
                    if (step) {
                        app.world.tick();
                        batch.step();
                    }
                    poses = readPoses();
                    if (step === 0) initial = poses;
                    if (step === 1) firstStep = poses;
                    const begins = app.world.resource(PhysicsEvents).contactBegin;
                    if (!firstContact && begins.count > 0) firstContact = step;
                    for (let i = 0; i < begins.count; i++) {
                        const event = begins.records[i];
                        if (
                            !firstGroundContact &&
                            (app.world.resolve(event.bodyA) === entities[0] ||
                                app.world.resolve(event.bodyB) === entities[0])
                        )
                            firstGroundContact = step;
                    }
                    // human.c starts with torso self-contacts. Strengthen the unit's
                    // pre-contact check to cover the entire fall until ground contact.
                    if (firstGroundContact) continue;
                    const t = app.world.storage(Transform);
                    const reference: Pose[] = entities.map((e) => ({
                        position: [
                            t.translation.x.get(e),
                            t.translation.y.get(e),
                            t.translation.z.get(e),
                        ],
                        rotation: [
                            t.rotation.x.get(e),
                            t.rotation.y.get(e),
                            t.rotation.z.get(e),
                            t.rotation.w.get(e),
                        ],
                    }));
                    expect(poses.length).toBe(count * entities.length);
                    for (let world = 0; world < count; world++)
                        for (let body = 0; body < entities.length; body++) {
                            const [position, rotation] = error(
                                poses[world * entities.length + body],
                                reference[body],
                            );
                            maxPosition = Math.max(maxPosition, position);
                            maxRotation = Math.max(maxRotation, rotation);
                            if (!(position <= 1e-3 && rotation <= 1e-3))
                                throw new Error(
                                    JSON.stringify({
                                        step,
                                        world,
                                        body,
                                        position,
                                        rotation,
                                        gpu: poses[world * entities.length + body],
                                        reference: reference[body],
                                    }),
                                );
                        }
                    if (step === 0) {
                        initialPosition = maxPosition;
                        initialRotation = maxRotation;
                    }
                }
                expect(firstContact).toBeGreaterThan(0);
                expect(firstGroundContact).toBeGreaterThan(1);
                expect(firstGroundContact).toBeLessThan(180);
                expect(values().every(Number.isFinite)).toBe(true);
                const t = app.world.storage(Transform);
                const referencePelvis = t.translation.y.get(entities[1]);
                console.log(
                    JSON.stringify({
                        worlds: count,
                        firstContact,
                        firstGroundContact,
                        initialPosition,
                        initialRotation,
                        maxPosition,
                        maxRotation,
                        gpuPelvis: poses[1].position[1],
                        referencePelvis,
                        adapter: { backend: "cuda" },
                    }),
                );
                for (let world = 0; world < count; world++) {
                    for (let body = 1; body < entities.length; body++) {
                        const pose = poses[world * entities.length + body];
                        expect([...pose.position, ...pose.rotation].every(Number.isFinite)).toBe(
                            true,
                        );
                        expect(pose.position[1]).toBeGreaterThan(0);
                    }
                    expect(
                        Math.abs(poses[world * entities.length + 1].position[1] - referencePelvis),
                    ).toBeLessThanOrEqual(0.05);
                }
                batch.restore();
                expect(readPoses()).toEqual(initial);
                batch.step();
                expect(readPoses()).toEqual(firstStep);
                expect(batch.validationError()).toBeUndefined();
            } finally {
                batch.dispose();
                app.dispose();
            }
        },
    );
}
