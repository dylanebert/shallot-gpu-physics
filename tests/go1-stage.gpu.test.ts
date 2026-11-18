import { expect, test } from "bun:test";
import { openGpuApp } from "@dylanebert/shallot/testing/gpu";
import { SOLVER_STAGES, type SolverStage, type StepScene } from "box3d-oracle/bin/step.ts";
import {
    GO1_FOOT,
    GO1_GROUND_HALF_EXTENT,
    GO1_HOME,
    go1Joints,
    go1Model,
    go1Rows,
    go1Torques,
} from "../src/go1";
import { conjugate, qmul, rotate, twistAngle } from "../src/humanoid";
import { BODY_FLOATS, JOINT_FLOATS } from "../src/scene";
import { StageGo1Batch, sharedRows } from "./go1-shared";
import { BOX3D_SHA, openStepOracle, portResult, portState } from "./step-oracle";

const model = go1Model();
const rows = go1Rows();
const scene: StepScene = {
    world: { gravity: [0, -9.81, 0], timeStep: 1 / 60, subStepCount: 4 },
    bodies: [
        { type: "static", position: [0, -1, 0], rotation: [0, 0, 0, 1] },
        ...model.map((b) => ({
            type: "dynamic" as const,
            position: b.position,
            rotation: b.rotation,
            massData: {
                mass: b.mass,
                center: b.center,
                inertia: [
                    b.inertia[0][0],
                    b.inertia[0][1],
                    b.inertia[0][2],
                    b.inertia[1][1],
                    b.inertia[1][2],
                    b.inertia[2][2],
                ] as [number, number, number, number, number, number],
            },
        })),
    ],
    shapes: [
        {
            body: 0,
            kind: "box",
            halfExtents: [GO1_GROUND_HALF_EXTENT, 1, GO1_GROUND_HALF_EXTENT],
            friction: GO1_FOOT.friction,
            categoryBits: 1n,
            maskBits: 2n,
        },
        ...model.flatMap((b, i) =>
            b.foot
                ? [
                      {
                          body: i + 1,
                          kind: "sphere" as const,
                          center: [...GO1_FOOT.center] as [number, number, number],
                          radius: GO1_FOOT.radius,
                          friction: GO1_FOOT.friction,
                          categoryBits: 2n,
                          maskBits: 1n,
                      },
                  ]
                : [],
        ),
    ],
    joints: go1Joints(model).map((j) => ({
        kind: "revolute",
        bodyA: j.a,
        bodyB: j.b,
        localFrameA: { p: j.anchorA, q: j.frameA },
        localFrameB: { p: j.anchorB, q: j.frameB },
        enableLimit: true,
        lowerAngle: j.lower,
        upperAngle: j.upper,
    })),
};

const distance = (actual: ArrayLike<number>, expected: readonly number[]) =>
    Math.hypot(...expected.map((x, i) => x - actual[i]));
const joints = go1Joints(model);
const revoluteImpulses = [40, 41, 42, 44, 45, 64, 68, 72, 73];
const stops = Array.from({ length: 4 }, (_, substep) =>
    (Object.keys(SOLVER_STAGES) as SolverStage[]).map((stage) => ({ substep, stage })),
).flat();
// First settle at home, then alternate lateral and longitudinal support and
// drive the hinges between their control endpoints. One bit per actuator.
const patterns = [
    0b000011001111, 0b111100110000, 0b101010101010, 0b010101010101, 0b111111111111, 0,
    0b011100111000, 0b100011000111,
];
const block = 40;

for (const count of [1, 8192]) {
    test(`${count} Go1: Box3D stages from the same rows`, async () => {
        const app = await openGpuApp({
            defaults: false,
            plugins: [{ name: "Go1 stage test", gpu: {} }],
        });
        const device = app.world.gpu.device;
        device.pushErrorScope("validation");
        const batch = new StageGo1Batch(device, count);
        const oracle = await openStepOracle(BOX3D_SHA, scene, undefined, { lanes: 0 });
        const shared = sharedRows(device, batch);
        try {
            let previous = oracle.initial;
            const lows = new Set<number>(),
                highs = new Set<number>(),
                feet = new Set<number>();
            const negativeForce = new Set<number>(),
                positiveForce = new Set<number>();
            const gpuLows = new Set<number>(),
                gpuHighs = new Set<number>();
            let lowestUp = 1,
                maxPosition = 0,
                maxRotation = 0,
                maxStage = 0;
            const steps = 10 + block * patterns.length;
            for (let step = 0; step < steps; step++) {
                const targets = Float32Array.from({ length: count * 12 }, (_, i) => {
                    const j = i % 12;
                    if (step < 10) return GO1_HOME[j];
                    return model[1 + j].hinge!.range[
                        (patterns[Math.floor((step - 10) / block)] >> j) & 1
                    ];
                });
                device.queue.writeBuffer(batch.targets, 0, targets);
                const drive = device.createCommandEncoder();
                batch.encodeTargets(drive);
                shared.capture(drive);
                const before = await shared.read(drive, step, "input");
                const state = portState(rows, before, 0, 0, previous);
                for (const [i, j] of joints.entries()) {
                    const hinge = model[i + 1].hinge!;
                    const a = state.bodies[j.a],
                        b = state.bodies[j.b];
                    const qa = qmul(a.rotation, j.frameA),
                        qb = qmul(b.rotation, j.frameB);
                    const angle = twistAngle(qmul(conjugate(qa), qb)) + model[i + 1].midpoint;
                    const demand = 35 * (targets[i] - angle);
                    if (demand < -hinge.maxForce) negativeForce.add(i);
                    if (demand > hinge.maxForce) positiveForce.add(i);
                }
                const dynamic = state.bodies.slice(1);
                const torques = go1Torques(
                    dynamic.map((b) => b.rotation),
                    dynamic.map((b) => b.angularVelocity),
                    targets,
                );
                for (const [i, t] of torques.entries())
                    expect(distance(dynamic[i].torque!, t)).toBeLessThan(1e-3);
                for (const stop of stops) {
                    const stage = `${stop.substep}/${stop.stage}`;
                    const encoder = device.createCommandEncoder();
                    shared.restore(encoder);
                    batch.encode(encoder, undefined, stop);
                    const [reference, r] = await Promise.all([
                        oracle.step({ ...state, stop }),
                        shared.read(encoder, step, stage),
                    ]);
                    const result = reference.stage!;
                    const f = new Float32Array(r.bodies.buffer);
                    const jointFloats = new Float32Array(r.joints.buffer);
                    for (const [i, expected] of result.joints.entries()) {
                        const actual = revoluteImpulses.map(
                            (lane) => jointFloats[i * JOINT_FLOATS + lane],
                        );
                        const error =
                            distance(actual, expected) / Math.max(1, Math.hypot(...expected));
                        if (!(error < 1e-3))
                            throw new Error(
                                `step ${step} ${stage} joint ${i} impulse error: ${error}`,
                            );
                    }
                    for (const [i, b] of result.bodies.entries()) {
                        if (!b) continue;
                        const o = i * BODY_FLOATS;
                        for (const [offset, expected] of [
                            [8, b.linearVelocity],
                            [12, b.angularVelocity],
                            [16, b.deltaPosition],
                            [20, b.deltaRotation],
                        ] as const) {
                            const error = distance(f.subarray(o + offset), expected);
                            const scaled =
                                offset < 16
                                    ? error / Math.max(240, Math.hypot(...expected))
                                    : error * (offset === 20 ? 2 : 1);
                            maxStage = Math.max(maxStage, scaled);
                            if (!(scaled < 1e-3)) {
                                throw new Error(
                                    `step ${step} ${stage} body ${i} lane ${offset}: ${error}`,
                                );
                            }
                        }
                    }
                }
                const encoder = device.createCommandEncoder();
                shared.restore(encoder);
                batch.encode(encoder);
                const [final, endRows] = await Promise.all([
                    oracle.step(state),
                    shared.read(encoder, step, "final"),
                ]);
                previous = final;
                const { result: port } = portResult(rows, endRows, 0);
                const contacts = (r: typeof port) =>
                    r.contacts.map((c) => [
                        c.id,
                        c.shapeA,
                        c.shapeB,
                        c.color,
                        c.touching,
                        c.manifold?.points.map((p) => p.featureId) ?? [],
                    ]);
                expect(contacts(port)).toEqual(contacts(previous));
                if (step === 0) {
                    // The 50 m hull's first shallow contact has a native float32
                    // witness normal measurably off the analytic top-face normal.
                    const native = previous.contacts[0].manifold!.normal;
                    const actual = port.contacts[0].manifold!.normal;
                    expect(Math.hypot(native[0], native[2])).toBeGreaterThan(4e-4);
                    expect(distance(actual, native)).toBeLessThan(1e-4);
                }
                expect(port.joints.map((j) => j.color)).toEqual(
                    previous.joints.map((j) => j.color),
                );
                for (const [i, j] of port.joints.entries()) {
                    if (j.impulses[7] > 0) gpuLows.add(i);
                    if (j.impulses[8] > 0) gpuHighs.add(i);
                }
                for (const [i, b] of port.bodies.entries()) {
                    const ref = previous.bodies[i];
                    const sign =
                        b.rotation.reduce((s, x, k) => s + x * ref.rotation[k], 0) < 0 ? -1 : 1;
                    const position = distance(b.center, ref.center);
                    const rotation =
                        2 *
                        distance(
                            b.rotation,
                            ref.rotation.map((x) => sign * x),
                        );
                    maxPosition = Math.max(maxPosition, position);
                    maxRotation = Math.max(maxRotation, rotation);
                    if (!(position < 1e-3 && rotation < 1e-3))
                        throw new Error(
                            `step ${step} final body ${i}: ${position} m, ${rotation} rad`,
                        );
                }
                for (const d of previous.decisions) {
                    if (d.quantity > d.threshold) continue;
                    if (d.kind === "revolute-lower") lows.add(d.id);
                    if (d.kind === "revolute-upper") highs.add(d.id);
                }
                for (const c of previous.contacts) {
                    expect(c.shapeA).toBe(0);
                    if (c.touching) feet.add(c.shapeB);
                }
                lowestUp = Math.min(
                    lowestUp,
                    Math.max(
                        rotate(previous.bodies[1].rotation, [0, 0, 1])[1],
                        rotate(port.bodies[1].rotation, [0, 0, 1])[1],
                    ),
                );
            }
            const validation = await device.popErrorScope();
            if (validation) throw new Error(validation.message);
            expect(negativeForce.size).toBe(12);
            expect(positiveForce.size).toBe(12);
            expect(feet.size).toBe(4);
            expect(lowestUp).toBeLessThan(0);
            expect(lows.size).toBe(12);
            expect(highs.size).toBe(12);
            expect(gpuLows.size).toBe(12);
            expect(gpuHighs.size).toBe(12);
            console.log(
                JSON.stringify({
                    worlds: count,
                    steps,
                    maxStage,
                    maxPosition,
                    maxRotation,
                    lowestUp,
                    limits: [lows.size, highs.size, gpuLows.size, gpuHighs.size],
                    forceCaps: [negativeForce.size, positiveForce.size],
                    feet: feet.size,
                }),
            );
        } finally {
            shared.dispose();
            oracle.close();
            batch.dispose();
            app.dispose();
        }
    }, 120_000);
}
