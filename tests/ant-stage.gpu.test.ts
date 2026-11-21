import { expect, test } from "bun:test";
import { SOLVER_STAGES, type SolverStage, type StepScene } from "box3d-oracle/bin/step.ts";
import { ANT_FRICTION, ANT_GROUND_HALF_EXTENT, antModel, antRows } from "../src/ant-rows";
import { CudaAntBatch, cudaAvailable } from "../src/cuda";
import { rotate } from "../src/humanoid-rows";
import { BODY_FLOATS, JOINT_FLOATS } from "../src/scene";
import { BOX3D_SHA, openStepOracle, portResult, portState } from "./step-oracle";

const distance = (actual: ArrayLike<number>, ref: readonly number[]) =>
    Math.hypot(...ref.map((x, i) => x - actual[i]));
const stops = Array.from({ length: 4 }, (_, substep) =>
    (Object.keys(SOLVER_STAGES) as SolverStage[]).map((stage) => ({ substep, stage })),
).flat();

function sceneAt(scale: number): StepScene {
    const { bodies, joints, radius } = antModel(scale);
    const extent = ANT_GROUND_HALF_EXTENT * scale;
    return {
        world: { gravity: [0, -9.81, 0], timeStep: 1 / 60, subStepCount: 4 },
        bodies: [
            { type: "static", position: [0, -scale, 0], rotation: [0, 0, 0, 1] },
            ...bodies.map((b) => ({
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
                halfExtents: [extent, scale, extent],
                friction: ANT_FRICTION,
                categoryBits: 1n,
                maskBits: 2n,
            },
            ...bodies.flatMap((b, i) =>
                b.foot
                    ? [
                          {
                              body: i + 1,
                              kind: "sphere" as const,
                              center: b.foot,
                              radius,
                              friction: ANT_FRICTION,
                              categoryBits: 2n,
                              maskBits: 1n,
                          },
                      ]
                    : [],
            ),
        ],
        joints: joints.map((j) => ({
            kind: "revolute",
            bodyA: j.a,
            bodyB: j.b,
            localFrameA: { p: j.anchorA, q: j.frameA },
            localFrameB: { p: [0, 0, 0], q: j.frameB },
            enableLimit: true,
            lowerAngle: j.lower,
            upperAngle: j.upper,
            enableSpring: true,
            hertz: j.hertz,
            dampingRatio: j.dampingRatio,
        })),
    };
}

for (const scale of [1, 0.585])
    for (const count of [1, 4096]) {
        test.skipIf(!cudaAvailable())(
            `CUDA Ant stages: ${count} worlds at ${scale}`,
            async () => {
                const rows = antRows(scale);
                const model = antModel(scale);
                const batch = new CudaAntBatch(count, scale);
                const oracle = await openStepOracle(BOX3D_SHA, sceneAt(scale), undefined, {
                    lanes: 0,
                });
                try {
                    let previous = oracle.initial;
                    const feet = new Set<number>();
                    const low = new Set<number>();
                    const high = new Set<number>();
                    const nativeLow = new Set<number>();
                    const nativeHigh = new Set<number>();
                    const velocityCrossings = new Set<string>();
                    let up = 1,
                        maxPos = 0,
                        maxRot = 0,
                        maxVelocity = 0,
                        maxImpulse = 0;
                    // With floored link moments, the original 164-step ±0.01
                    // schedule no longer reaches all the limits or inverts at 1x.
                    for (let step = 0; step < 240; step++) {
                        const actions = Float32Array.from(
                            { length: count * 8 },
                            (_, i) =>
                                0.015 *
                                (Math.floor(step / 25) % 2 ? -1 : 1) *
                                (i % 4 === 0 || i % 4 === 3 ? -1 : 1),
                        );
                        batch.setActions(actions);
                        batch.applyActions();
                        batch.capture();
                        const state = portState(rows, batch.shared(step, "input"), 0, 0, previous);
                        const torques = state.bodies.map(() => [0, 0, 0]);
                        for (const [i, { a, b, axis }] of model.motors.entries()) {
                            const t = rotate(state.bodies[a].rotation, axis).map(
                                (x) => x * model.units.gear * Math.max(-1, Math.min(1, actions[i])),
                            );
                            for (let k = 0; k < 3; k++) {
                                torques[a][k] -= t[k];
                                torques[b][k] += t[k];
                            }
                        }
                        for (let i = 1; i < torques.length; i++)
                            expect(distance(state.bodies[i].torque!, torques[i])).toBeLessThan(
                                1e-3,
                            );
                        for (const stop of stops) {
                            batch.restore();
                            batch.step(stop);
                            const r = batch.shared(step, `${stop.substep}/${stop.stage}`);
                            const ref = (await oracle.step({ ...state, stop })).stage!;
                            const f = new Float32Array(r.bodies.buffer);
                            const jf = new Float32Array(r.joints.buffer);
                            for (const [i, b] of ref.bodies.entries()) {
                                if (!b) continue;
                                for (const [offset, target] of [
                                    [8, b.linearVelocity],
                                    [12, b.angularVelocity],
                                    [16, b.deltaPosition],
                                    [20, b.deltaRotation],
                                ] as const) {
                                    const error = distance(
                                        f.subarray(i * BODY_FLOATS + offset),
                                        target,
                                    );
                                    const scaled =
                                        offset < 16
                                            ? error / Math.max(240, Math.hypot(...target))
                                            : offset === 20
                                              ? 2 * error
                                              : error;
                                    if (offset < 16) {
                                        maxVelocity = Math.max(maxVelocity, scaled);
                                        if (scaled >= 1e-3)
                                            velocityCrossings.add(
                                                `${step}/${stop.substep}/${stop.stage}`,
                                            );
                                    }
                                    // As in Go1, velocity above 1e-3 is diagnostic; 1e-2 is a
                                    // gross-error guard, not a claim about float spread.
                                    if (!(scaled < (offset < 16 ? 1e-2 : 1e-3)))
                                        throw new Error(
                                            `${step}/${stop.substep}/${stop.stage}: body ${i} lane ${offset} error ${error}`,
                                        );
                                }
                            }
                            for (const [i, target] of ref.joints.entries()) {
                                const actual = [40, 41, 42, 44, 45, 64, 68, 72, 73].map(
                                    (k) => jf[i * JOINT_FLOATS + k],
                                );
                                const error =
                                    distance(actual, target) / Math.max(1, Math.hypot(...target));
                                maxImpulse = Math.max(maxImpulse, error);
                                if (!(error < 1e-3))
                                    throw new Error(
                                        `${step}/${stop.substep}/${stop.stage}: joint ${i} impulse error ${error}`,
                                    );
                            }
                        }
                        batch.restore();
                        batch.step();
                        previous = await oracle.step(state);
                        for (const d of previous.decisions) {
                            if (d.quantity > d.threshold) continue;
                            if (d.kind === "revolute-lower") nativeLow.add(d.id);
                            if (d.kind === "revolute-upper") nativeHigh.add(d.id);
                        }
                        const actual = portResult(rows, batch.shared(step, "final"), 0).result;
                        for (const [i, b] of actual.bodies.entries()) {
                            const ref = previous.bodies[i];
                            const sign =
                                b.rotation.reduce((s, x, j) => s + x * ref.rotation[j], 0) < 0
                                    ? -1
                                    : 1;
                            maxPos = Math.max(maxPos, distance(b.center, ref.center));
                            maxRot = Math.max(
                                maxRot,
                                2 *
                                    distance(
                                        b.rotation,
                                        ref.rotation.map((x) => sign * x),
                                    ),
                            );
                            if (!(maxPos < 1e-3 && maxRot < 1e-3))
                                throw new Error(`${step}: pose error ${maxPos} m ${maxRot} rad`);
                        }
                        const contacts = (r: typeof actual) =>
                            r.contacts.map((c) => [
                                c.shapeA,
                                c.shapeB,
                                c.color,
                                c.touching,
                                c.manifold?.points.map((p) => p.featureId) ?? [],
                            ]);
                        expect(contacts(actual)).toEqual(contacts(previous));
                        for (const c of actual.contacts) {
                            expect([c.shapeA, c.shapeB >= 1 && c.shapeB <= 4]).toEqual([0, true]);
                            if (c.touching) feet.add(c.shapeB);
                        }
                        expect(actual.joints.map((j) => j.color)).toEqual(
                            previous.joints.map((j) => j.color),
                        );
                        for (const [i, j] of actual.joints.entries()) {
                            if (j.impulses[7] > 0) low.add(i);
                            if (j.impulses[8] > 0) high.add(i);
                        }
                        up = Math.min(
                            up,
                            Math.max(
                                rotate(actual.bodies[1].rotation, [0, 0, 1])[1],
                                rotate(previous.bodies[1].rotation, [0, 0, 1])[1],
                            ),
                        );
                    }
                    console.log({
                        scale,
                        count,
                        maxPos,
                        maxRot,
                        maxVelocity,
                        velocityCrossings: velocityCrossings.size,
                        maxImpulse,
                        up,
                        feet: [...feet],
                        low: [...low],
                        high: [...high],
                    });
                    expect([
                        feet.size,
                        low.size,
                        high.size,
                        nativeLow.size,
                        nativeHigh.size,
                    ]).toEqual([4, 8, 8, 8, 8]);
                    expect(up).toBeLessThan(-0.97);
                } finally {
                    oracle.close();
                    batch.dispose();
                }
            },
            120_000,
        );
    }
