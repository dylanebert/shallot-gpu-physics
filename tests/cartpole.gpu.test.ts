import { expect, setDefaultTimeout, test } from "bun:test";
import {
    applyForceToCenter,
    StandardPhysicsPlugin,
    StepPhysicsSystem,
    Transform,
} from "@dylanebert/shallot";
import { TIMEOUT } from "@dylanebert/shallot/testing";
import { openGpuApp } from "@dylanebert/shallot/testing/gpu";
import { type Pose, spawnCartpole } from "../src";
import { CARTPOLE_BACKENDS } from "./cartpole-backend";

setDefaultTimeout(10 * TIMEOUT.gpu);

function poseError(a: Pose, b: Pose): [number, number] {
    const distance = Math.hypot(...a.position.map((x, i) => x - b.position[i]));
    // Quaternion distance is sign-independent and remains accurate near zero.
    const sign = a.rotation.reduce((s, x, i) => s + x * b.rotation[i], 0) < 0 ? -1 : 1;
    const delta = Math.hypot(...a.rotation.map((x, i) => x - sign * b.rotation[i]));
    const sum = Math.hypot(...a.rotation.map((x, i) => x + sign * b.rotation[i]));
    return [distance, 4 * Math.atan2(delta, sum)];
}

for (const backend of CARTPOLE_BACKENDS)
    for (const count of [1, 1024]) {
        test.skipIf(!!backend.skip)(
            `${backend.name}: ${count} cartpoles: every body in every world agrees with standard physics for all 600 forced steps through both limits`,
            async () => {
                let entities: number[] = [];
                const app = await openGpuApp({
                    defaults: false,
                    plugins: [StandardPhysicsPlugin, { name: "GPU cartpole test", gpu: {} }],
                    setup(world) {
                        entities = spawnCartpole(world);
                    },
                });
                const device = app.world.gpu.device;
                const errors: string[] = [];
                const onError = (event: GPUUncapturedErrorEvent) =>
                    errors.push(event.error.message);
                device.addEventListener("uncapturederror", onError);
                device.pushErrorScope("validation");
                const batch = await backend.open(count, app.world.gpu);
                let maxPosition = 0;
                let maxRotation = 0;
                try {
                    const constructionError = await device.popErrorScope();
                    if (constructionError) throw new Error(constructionError.message);
                    device.pushErrorScope("validation");
                    const initial = await batch.poses();
                    const gpu = app.world.gpu;
                    await expect(backend.open(0, gpu)).rejects.toThrow("positive safe integer");
                    await expect(backend.open(0.5, gpu)).rejects.toThrow("positive safe integer");
                    await expect(backend.open(Number.MAX_SAFE_INTEGER, gpu)).rejects.toThrow(
                        "device limits",
                    );
                    let firstStep: Pose[] = [];
                    let minX = 0,
                        maxX = 0;
                    for (let step = 1; step <= 600; step++) {
                        const force = step <= 150 ? 10 : -10;
                        // Materialize the reference bodies before applying the first force.
                        if (step === 1) {
                            for (const system of StandardPhysicsPlugin.systems!) {
                                if (system === StepPhysicsSystem) break;
                                system.update?.(app.world);
                            }
                        }
                        applyForceToCenter(app.world, entities[1], { x: force, y: 0, z: 0 });
                        batch.setForces(
                            Float32Array.from({ length: count }, (_, w) =>
                                w % 2 === 0 ? force : -force,
                            ),
                        );
                        app.world.tick();
                        batch.step();
                        const poses = await batch.poses();
                        if (step === 1) firstStep = poses;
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
                        minX = Math.min(minX, reference[1].position[0]);
                        maxX = Math.max(maxX, reference[1].position[0]);
                        expect(poses.length).toBe(count * 3);
                        for (let world = 0; world < count; world++) {
                            for (let body = 0; body < 3; body++) {
                                // Reflection in x gives the standard-physics solution for
                                // the opposite force; alternate worlds exercise force indexing.
                                const expected: Pose =
                                    world % 2 === 0
                                        ? reference[body]
                                        : {
                                              position: [
                                                  -reference[body].position[0],
                                                  reference[body].position[1],
                                                  reference[body].position[2],
                                              ],
                                              rotation: [
                                                  reference[body].rotation[0],
                                                  -reference[body].rotation[1],
                                                  -reference[body].rotation[2],
                                                  reference[body].rotation[3],
                                              ],
                                          };
                                const [position, rotation] = poseError(
                                    poses[world * 3 + body],
                                    expected,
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
                                            gpu: poses[world * 3 + body],
                                            reference: expected,
                                        }),
                                    );
                            }
                        }
                    }
                    expect(minX).toBeLessThanOrEqual(-1.79);
                    expect(maxX).toBeGreaterThanOrEqual(1.79);
                    batch.reset();
                    expect(await batch.poses()).toEqual(initial);
                    batch.setForces(
                        Float32Array.from({ length: count }, (_, w) => (w % 2 === 0 ? 10 : -10)),
                    );
                    batch.step();
                    expect(await batch.poses()).toEqual(firstStep);
                    const validationError = await device.popErrorScope();
                    if (validationError) throw new Error(validationError.message);
                    expect(errors).toEqual([]);
                    expect(await batch.validationError()).toBeUndefined();
                    console.log(
                        JSON.stringify({
                            worlds: count,
                            steps: 600,
                            minX,
                            maxX,
                            maxPosition,
                            maxRotation,
                            backend: backend.name,
                            adapter: batch.adapter,
                        }),
                    );
                } finally {
                    batch.dispose();
                    device.removeEventListener("uncapturederror", onError);
                    app.dispose();
                }
            },
        );
    }
