import { expect, test } from "bun:test";
import { RevoluteJoint, Transform } from "@dylanebert/shallot";
import { getMassData } from "@dylanebert/shallot/standard/physics";
import { openGpuApp } from "@dylanebert/shallot/testing/gpu";
import { applyGo1Targets, GO1_HOME, Go1Plugin, go1Model, spawnGo1 } from "../src";
import { go1Rows, go1Torques } from "../src/go1";
import { conjugate, qmul, rotate } from "../src/humanoid";
import { BODY_FLOATS, JOINT_FLOATS, readPose } from "../src/scene";
import { GO1_BACKENDS, type Go1Backend } from "./go1-backend";

async function checkPositionDrive(batch: Go1Backend) {
    // Playground d59156e0: go1/joystick.py default_config sets Kp=35 and Kd=.5;
    // go1/base.py installs Kp on the actuator and Kd on the hinge's DOF.
    // FR calf at its -1.8 rad home pose, with only that hinge moving. The target
    // -1.6 rad is in range and yields 7 N m before passive terms, below 35.55.
    const model = go1Model();
    const calf = 4 * BODY_FLOATS;
    const axis = rotate(model[2].rotation, [0, 1, 0]);
    const rate = axis.map((x) => x * 1.25);
    const targets = Float32Array.from(GO1_HOME);
    batch.writeBodies(calf + 12, Float32Array.from(rate));
    const rotations = model.map((b) => b.rotation);
    // Literal MJCF range [-2.818, -.888] and force cap ±35.55 N m.
    for (const [target, expected] of [
        [-1.6, 35 * (Math.fround(-1.6) + 1.8)],
        [-0.85, 35 * (-0.888 + 1.8)], // Outside target range, below force cap even unclipped.
        [-2.817, -35.55], // Inside target range, past force cap.
    ]) {
        targets[2] = target;
        batch.setTargets(targets);
        batch.applyTargets();
        const { bodies } = await batch.rows();
        const gpu = new Float32Array(bodies.buffer);
        const cpu = go1Torques(rotations, targets);
        for (const torque of [gpu.subarray(calf + 56, calf + 59), cpu[3]]) {
            const axial = axis.reduce((sum, x, k) => sum + x * torque[k], 0);
            expect(Math.abs(axial - expected)).toBeLessThan(1e-4);
        }
    }
}

test("Go1 joint rows carry MJCF damping and friction loss", () => {
    // Playground d59156e0: joystick.py Kd=.5, go1_mjx_feetonly.xml frictionloss.
    const { bodies, joints, jointCount } = go1Rows();
    const ids = new Uint32Array(joints.buffer);
    for (let i = 0; i < jointCount; i++) {
        const j = i * JOINT_FLOATS;
        const diagonal = i % 3 === 0 ? 40 : 45; // Local +X for abduction, +Y otherwise.
        const mobility =
            bodies[ids[j] * BODY_FLOATS + diagonal] + bodies[ids[j + 1] * BODY_FLOATS + diagonal];
        const damping = (2 * joints[j + 57] * (2 * Math.PI * joints[j + 56])) / mobility;
        expect(Math.abs(damping / 0.5 - 1)).toBeLessThan(1e-6);
        expect(joints[j + 58]).toBe(Math.fround(i % 3 === 2 ? 1 : 0.3));
    }
});

for (const backend of GO1_BACKENDS) {
    test.skipIf(backend.skip ?? false)(
        `${backend.name}: Go1 position drive`,
        async () => {
            const batch = await backend.open(1);
            try {
                await checkPositionDrive(batch);
                const validation = await batch.validationError();
                if (validation) throw new Error(validation);
            } finally {
                batch.dispose();
            }
        },
        60_000,
    );

    test.skipIf(backend.skip ?? false)(
        `${backend.name}: one spawned Go1 installs MJCF mass and armature and agrees with the port`,
        async () => {
            let entities: number[] = [];
            const app = await openGpuApp({
                defaults: false,
                plugins: [Go1Plugin, { name: "Go1 test", gpu: {} }],
                setup(world) {
                    entities = spawnGo1(world);
                },
            });
            const device = app.world.gpu.device;
            device.pushErrorScope("validation");
            let batch: Go1Backend | undefined;
            try {
                batch = await backend.open(1);
                for (let step = 0; step < 4; step++) {
                    if (step > 0) {
                        const targets = Float32Array.from(
                            GO1_HOME,
                            (q, i) => q + 0.02 * Math.sin(i + step),
                        );
                        applyGo1Targets(app.world, entities, targets);
                        batch.setTargets(targets);
                    }
                    app.world.tick();
                    batch.step();
                    const { bodies } = await batch.rows();
                    const gpu = new Float32Array(bodies.buffer);
                    const t = app.world.storage(Transform);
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
                        const { position, rotation } = readPose(gpu, i * BODY_FLOATS);
                        const sign = q.reduce((s, x, j) => s + x * rotation[j], 0) < 0 ? -1 : 1;
                        expect(Math.hypot(...p.map((x, j) => x - position[j]))).toBeLessThan(1e-3);
                        expect(
                            2 * Math.hypot(...q.map((x, j) => x - sign * rotation[j])),
                        ).toBeLessThan(1e-3);
                    }
                }
                const batchValidation = await batch.validationError();
                if (batchValidation) throw new Error(batchValidation);
                const validation = await device.popErrorScope();
                if (validation) throw new Error(validation.message);
                const { joints } = go1Rows();
                const storage = app.world.storage(RevoluteJoint);
                const seen = new Set<number>();
                for (const entity of app.world.query([RevoluteJoint])) {
                    const i = entities.indexOf(storage.b.get(entity)) - 2;
                    expect(i).toBeGreaterThanOrEqual(0);
                    expect(i).toBeLessThan(12);
                    seen.add(i);
                    const j = i * JOINT_FLOATS;
                    expect(storage.enableSpring.get(entity)).toBe(1);
                    expect(storage.hertz.get(entity)).toBe(joints[j + 56]);
                    expect(storage.dampingRatio.get(entity)).toBe(joints[j + 57]);
                    expect(storage.enableMotor.get(entity)).toBe(1);
                    expect(storage.motorSpeed.get(entity)).toBe(0);
                    expect(storage.maxMotorTorque.get(entity)).toBe(joints[j + 58]);
                }
                expect(seen.size).toBe(12);
                const expectedMass = [5.204, 0.68, 1.009, 0.195862];
                const expectedTrace = [
                    [0.0716565, 0.0630105, 0.0168101],
                    [0.000734064, 0.000468438, 0.000398719],
                    [0.00478717, 0.00460903, 0.000709268],
                    [0.00149767, 0.00148468, 0.0000358427],
                ].map((moments, kind) =>
                    moments.reduce(
                        (trace, moment) => trace + Math.max(moment, 2e-4),
                        kind ? 0.005 : 0,
                    ),
                );
                for (const [i, e] of entities.slice(1).entries()) {
                    const mass = getMassData(app.world, e)!;
                    const kind = i === 0 ? 0 : 1 + ((i - 1) % 3);
                    expect(Math.abs(mass.mass - expectedMass[kind])).toBeLessThan(1e-6);
                    expect(
                        Math.abs(
                            mass.inertia.cx.x +
                                mass.inertia.cy.y +
                                mass.inertia.cz.z -
                                expectedTrace[kind],
                        ),
                    ).toBeLessThan(1e-6);
                }
            } finally {
                batch?.dispose();
                app.dispose();
            }
        },
        60_000,
    );

    test.skipIf(backend.skip ?? false)(
        `${backend.name}: Go1 stands for 60 frames at the home targets`,
        async () => {
            const batch = await backend.open(1);
            try {
                for (let step = 0; step < 60; step++) {
                    batch.step();
                    const bodies = new Float32Array((await batch.rows()).bodies.buffer);
                    const poses = Array.from({ length: bodies.length / BODY_FLOATS }, (_, i) =>
                        readPose(bodies, i * BODY_FLOATS),
                    );
                    expect(poses[1].position[1]).toBeGreaterThan(0.24);
                    for (const i of [4, 7, 10, 13]) {
                        // MJCF thigh-to-calf rotation about local +Y, with no rest-frame offset.
                        // Playground d59156e0 at sim_dt=1/240 settles near -1.93/-2.00 rad.
                        const relative = qmul(conjugate(poses[i - 1].rotation), poses[i].rotation);
                        const sign = relative[3] < 0 ? -1 : 1;
                        const angle = 2 * Math.atan2(sign * relative[1], Math.abs(relative[3]));
                        expect(angle).toBeGreaterThanOrEqual(-2.15);
                        expect(angle).toBeLessThanOrEqual(-1.75);
                    }
                }
            } finally {
                batch.dispose();
            }
        },
        3000,
    );
}
