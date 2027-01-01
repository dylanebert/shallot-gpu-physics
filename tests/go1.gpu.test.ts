import { expect, test } from "bun:test";
import { GO1_HOME, go1Model } from "../src";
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

test("Go1 links carry MJCF mass and floored moments, and each hinge its rotor", () => {
    const masses = [5.204, 0.68, 1.009, 0.195862];
    const traces = [
        [0.0716565, 0.0630105, 0.0168101],
        [0.000734064, 0.000468438, 0.000398719],
        [0.00478717, 0.00460903, 0.000709268],
        [0.00149767, 0.00148468, 0.0000358427],
    ].map((moments, kind) =>
        moments.reduce((trace, moment) => trace + Math.max(moment, 2e-4), kind ? 0.005 : 0),
    );
    for (const [i, { mass, inertia }] of go1Model().entries()) {
        const kind = i === 0 ? 0 : 1 + ((i - 1) % 3);
        expect(mass).toBe(masses[kind]);
        expect(inertia[0][0] + inertia[1][1] + inertia[2][2]).toBeCloseTo(traces[kind], 9);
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
