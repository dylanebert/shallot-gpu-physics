import { expect, setDefaultTimeout, test } from "bun:test";
import { StandardPhysicsPlugin, Transform } from "@dylanebert/shallot";
import { PhysicsEvents } from "@dylanebert/shallot/standard/physics";
import { TIMEOUT } from "@dylanebert/shallot/testing";
import { openGpuApp } from "@dylanebert/shallot/testing/gpu";
import { type Pose, RagdollBatch, spawnRagdoll } from "../src";

setDefaultTimeout(Math.max(TIMEOUT.gpu, 120_000));

function error(a: Pose, b: Pose): [number, number] {
    const position = Math.hypot(...a.position.map((v, i) => v - b.position[i]));
    const sign = a.rotation.reduce((s, v, i) => s + v * b.rotation[i], 0) < 0 ? -1 : 1;
    const delta = Math.hypot(...a.rotation.map((v, i) => v - sign * b.rotation[i]));
    const sum = Math.hypot(...a.rotation.map((v, i) => v + sign * b.rotation[i]));
    return [position, 4 * Math.atan2(delta, sum)];
}

for (const count of [1, 1024]) {
    test(`${count} ragdolls: free-flight parity and grounded at three seconds`, async () => {
        let entities: number[] = [];
        const app = await openGpuApp({
            defaults: false,
            plugins: [StandardPhysicsPlugin, { name: "ragdoll GPU test", gpu: {} }],
            setup(world) {
                entities = spawnRagdoll(world, true);
            },
        });
        const device = app.world.gpu.device;
        const errors: string[] = [];
        const onError = (event: GPUUncapturedErrorEvent) => errors.push(event.error.message);
        device.addEventListener("uncapturederror", onError);
        device.pushErrorScope("validation");
        const batch = new RagdollBatch(device, count);
        let maxPosition = 0,
            maxRotation = 0,
            initialPosition = 0,
            initialRotation = 0,
            firstContact = 0,
            firstGroundContact = 0;
        try {
            const constructionError = await device.popErrorScope();
            if (constructionError) throw new Error(constructionError.message);
            device.pushErrorScope("validation");
            let poses: Pose[] = [],
                initial: Pose[] = [],
                firstStep: Pose[] = [];
            for (let step = 0; step <= 180; step++) {
                if (step) {
                    app.world.tick();
                    batch.step();
                }
                poses = await batch.poses();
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
            expect((await batch.values()).every(Number.isFinite)).toBe(true);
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
                    adapter: app.world.gpu.adapter,
                }),
            );
            for (let world = 0; world < count; world++) {
                for (let body = 1; body < entities.length; body++) {
                    const pose = poses[world * entities.length + body];
                    expect([...pose.position, ...pose.rotation].every(Number.isFinite)).toBe(true);
                    expect(pose.position[1]).toBeGreaterThan(0);
                }
                expect(
                    Math.abs(poses[world * entities.length + 1].position[1] - referencePelvis),
                ).toBeLessThanOrEqual(0.05);
            }
            batch.reset();
            expect(await batch.poses()).toEqual(initial);
            batch.step();
            expect(await batch.poses()).toEqual(firstStep);
            const validationError = await device.popErrorScope();
            if (validationError) throw new Error(validationError.message);
            expect(errors).toEqual([]);
        } finally {
            batch.dispose();
            device.removeEventListener("uncapturederror", onError);
            app.dispose();
        }
    });
}
