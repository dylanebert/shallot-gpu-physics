import { expect, test } from "bun:test";
import { SOLVER_STAGES, type SolverStage } from "box3d-oracle/bin/step.ts";
import {
    BERKELEY_HOME,
    BERKELEY_SUB_STEP_COUNT,
    berkeleyFootHalfExtents,
    berkeleyJoints,
    berkeleyModel,
    berkeleyRows,
    berkeleyTorques,
} from "../src/berkeley-rows";
import { CudaBerkeleyHumanoidBatch, CudaPositionBatch, cudaAvailable } from "../src/cuda";
import { axisAngle, conjugate, qmul, rotate, UP } from "../src/humanoid-rows";
import { BODY_FLOATS, JOINT_FLOATS } from "../src/scene";
import { berkeleyScene } from "./berkeley-scene";
import { BOX3D_SHA, openStepOracle, portResult, portState } from "./step-oracle";

const rows = berkeleyRows();
const model = berkeleyModel();
const joints = berkeleyJoints(model);
const scene = berkeleyScene();
const distance = (a: ArrayLike<number>, b: readonly number[]) =>
    Math.hypot(...b.map((x, i) => a[i] - x));
const HOLD_STEPS = 2;
const jointLanes = [40, 41, 42, 44, 45, 64, 68, 72, 73];
const substepRate = 60 * BERKELEY_SUB_STEP_COUNT;
const stops = Array.from({ length: BERKELEY_SUB_STEP_COUNT }, (_, substep) =>
    (Object.keys(SOLVER_STAGES) as SolverStage[]).map((stage) => ({ substep, stage })),
).flat();

function limitSetup(side: number, widest: boolean) {
    const sign = side ? 1 : -1;
    const hinges = model.slice(1).map((b) => b.hinge!);
    const q = hinges.map((h) => h.range[side] - (widest ? 0 : sign * 0.002));
    const start: [number, number, number] = [0, 2, 0];
    const pose = berkeleyModel(q, UP, start);
    const eps = 1e-6;
    const advanced = berkeleyModel(
        q.map((x) => x + 6 * sign * eps),
        UP,
        start,
    );
    const velocities = pose.map((b, i) => {
        const next = advanced[i];
        const delta = qmul(next.rotation, conjugate(b.rotation));
        const a = rotate(b.rotation, b.center),
            c = rotate(next.rotation, next.center);
        return {
            linear: b.position.map((x, k) => (next.position[k] - x + c[k] - a[k]) / eps),
            angular: delta.slice(0, 3).map((x) => (2 * x) / eps),
        };
    });
    return {
        pose,
        targets: hinges.map((h) => (widest ? h.range[1 - side] - sign : h.range[side])),
        limits: widest ? undefined : side,
        widest,
        velocities: widest ? undefined : velocities,
    };
}

// Shared, kinematically assembled starting states isolate the hard cases without
// requiring a particular uncontrolled fall to visit them all.
const crossFootFixture: Record<number, number> = { 0: -0.375, 1: 0.1, 6: 0.345, 7: -0.11 };
const crossFootAngles = BERKELEY_HOME.map((q, i) => crossFootFixture[i] ?? q);
const schedule = [
    ...[0, 1].flatMap((side) => [limitSetup(side, true), limitSetup(side, false)]),
    ...[6, 12].flatMap((foot) =>
        [0, -0.36, 0.36].map((pitch) => {
            const root = qmul(
                axisAngle([0, 0, 1], pitch),
                qmul(axisAngle([1, 0, 0], -Math.PI / 2), qmul(conjugate(model[foot].rotation), UP)),
            );
            const pose = berkeleyModel(BERKELEY_HOME, root, [0, 0, 0]);
            const b = pose[foot];
            const depth = berkeleyFootHalfExtents.reduce(
                (sum, e, k) =>
                    sum +
                    Math.abs(
                        rotate(b.rotation, [Number(k === 0), Number(k === 1), Number(k === 2)])[1],
                    ) *
                        e,
                0,
            );
            return {
                pose: berkeleyModel(BERKELEY_HOME, root, [0, depth - b.position[1] - 0.002, 0]),
                targets: BERKELEY_HOME,
                foot,
                pitch,
            };
        }),
    ),
    {
        pose: berkeleyModel(crossFootAngles, UP, [0, 2, 0]),
        targets: crossFootAngles,
        crossFoot: true,
    },
    {
        pose: berkeleyModel(BERKELEY_HOME, qmul(axisAngle([1, 0, 0], 3.1), UP), [0, 2, 0]),
        targets: BERKELEY_HOME,
        inverted: true,
    },
];

for (const worlds of [1, 8192]) {
    test.skipIf(!cudaAvailable())(
        `CUDA: Berkeley stages from shared inputs in ${worlds} worlds`,
        async () => {
            // Replay every substep in one world, and 0/5/10/15 at batch width.
            const batchStops =
                worlds === 1 ? stops : stops.filter(({ substep }) => substep % 5 === 0);
            const batch = new CudaBerkeleyHumanoidBatch(worlds);
            const oracle = await openStepOracle(BOX3D_SHA, scene, undefined, { lanes: 0 });
            try {
                const mask = new Uint32Array(worlds).fill(1);
                let worstStage = 0,
                    worstJoint = 0,
                    worstPosition = 0,
                    worstAngle = 0;
                let previous = oracle.initial;
                for (let step = 0; step < schedule.length * HOLD_STEPS; step++) {
                    const scenario = Math.floor(step / HOLD_STEPS);
                    const first = step % HOLD_STEPS === 0;
                    const setup = schedule[scenario];
                    const { pose, targets } = setup;
                    if (first) {
                        const reset = Float32Array.from(
                            pose.flatMap((b, i) => {
                                const c = rotate(b.rotation, b.center);
                                const velocity =
                                    "inverted" in setup
                                        ? {
                                              linear: [
                                                  0,
                                                  -6 * (b.position[2] + c[2]),
                                                  6 * (b.position[1] + c[1] - 2),
                                              ],
                                              angular: [6, 0, 0],
                                          }
                                        : "velocities" in setup
                                          ? setup.velocities?.[i]
                                          : undefined;
                                return [
                                    ...b.position,
                                    0,
                                    ...b.rotation,
                                    ...(velocity?.linear ?? [0, -0.1, 0]),
                                    0,
                                    ...(velocity?.angular ?? [0, 0, 0]),
                                    0,
                                ];
                            }),
                        );
                        const states = new Float32Array(worlds * reset.length);
                        const commands = new Float32Array(worlds * targets.length);
                        for (let w = 0; w < worlds; w++) {
                            states.set(reset, w * reset.length);
                            commands.set(targets, w * targets.length);
                        }
                        batch.reset(mask, states);
                        batch.setTargets(commands);
                        previous = oracle.initial;
                    }
                    batch.applyTargets();
                    batch.capture();
                    const state = portState(rows, batch.shared(step, "input"), 0, 0, previous);
                    const dynamic = state.bodies.slice(1);
                    const torques = berkeleyTorques(
                        dynamic.map((b) => b.rotation),
                        targets,
                    );
                    for (const [i, t] of torques.entries())
                        expect(distance(dynamic[i].torque!, t)).toBeLessThan(1e-4);
                    if (first && "widest" in setup && setup.widest) {
                        // Recover each opposing joint couple by summing the distal body's torques.
                        for (const [i, j] of berkeleyJoints().entries()) {
                            const axis = rotate(
                                qmul(state.bodies[j.a].rotation, j.frameA),
                                [0, 0, 1],
                            );
                            const expected = [20, 20, 30, 30, 20, 1.047198][i % 6];
                            let torque = 0;
                            for (let b = j.b; b <= (i < 6 ? 7 : 13); b++)
                                torque += state.bodies[b].torque!.reduce(
                                    (sum, x, k) => sum + x * axis[k],
                                    0,
                                );
                            expect(torque).toBeCloseTo((scenario ? -1 : 1) * expected, 4);
                        }
                    }
                    const limits = first && "limits" in setup ? setup.limits : undefined;
                    const limited = new Set<number>();
                    for (const stop of batchStops) {
                        batch.restore();
                        batch.step(stop);
                        const label = `${stop.substep}/${stop.stage}`;
                        const r = batch.shared(step, label);
                        const ref = (await oracle.step({ ...state, stop })).stage!;
                        const f = new Float32Array(r.bodies.buffer);
                        const js = new Float32Array(r.joints.buffer);
                        for (const [i, b] of ref.bodies.entries()) {
                            if (!b) continue;
                            for (const [offset, expected] of [
                                [8, b.linearVelocity],
                                [12, b.angularVelocity],
                                [16, b.deltaPosition],
                                [20, b.deltaRotation],
                            ] as const) {
                                const error = distance(
                                    f.subarray(i * BODY_FLOATS + offset),
                                    expected,
                                );
                                const scale =
                                    offset < 16
                                        ? Math.max(1, Math.hypot(...expected))
                                        : offset === 20
                                          ? 0.5
                                          : 1;
                                worstStage = Math.max(worstStage, error / scale);
                                if (!(error < 1e-3 * scale))
                                    throw new Error(
                                        `${step} ${label} body ${i}/${offset} error ${error}`,
                                    );
                            }
                        }
                        for (const [i, expected] of ref.joints.entries()) {
                            const actual = jointLanes.map((k) => js[i * JOINT_FLOATS + k]);
                            if (
                                limits !== undefined &&
                                Math.min(actual[7 + limits], expected[7 + limits]) > 1e-6
                            )
                                limited.add(i);
                            if (
                                stop.substep === 0 &&
                                stop.stage === "solve" &&
                                Math.abs(actual[6] - expected[6]) >=
                                    (0.5 * joints[i].maxMotorTorque) / substepRate
                            )
                                throw new Error(
                                    `${step} ${label} joint ${i}: friction motor ${actual[6]} vs ${expected[6]}`,
                                );
                            const error =
                                distance(actual, expected) / Math.max(1, Math.hypot(...expected));
                            worstJoint = Math.max(worstJoint, error);
                            if (!(error < 1e-3))
                                throw new Error(
                                    `${step} ${label} joint ${i} scaled error ${error}`,
                                );
                        }
                    }
                    batch.restore();
                    batch.step();
                    const { result: actual } = portResult(rows, batch.shared(step, "final"), 0);
                    const ref = await oracle.step(state);
                    previous = ref;
                    const contacts = (r: typeof actual) =>
                        r.contacts.map((c) => [
                            c.shapeA,
                            c.shapeB,
                            c.color,
                            c.touching,
                            c.manifold?.points.map((p) => p.featureId) ?? [],
                        ]);
                    expect(contacts(actual)).toEqual(contacts(ref));
                    expect(actual.joints.map((j) => j.color)).toEqual(
                        ref.joints.map((j) => j.color),
                    );
                    for (const [i, contact] of actual.contacts.entries()) {
                        expect(["0/1", "0/2", "1/2"]).toContain(
                            `${contact.shapeA}/${contact.shapeB}`,
                        );
                        if (!contact.touching) continue;
                        const a = contact.manifold!,
                            b = ref.contacts[i].manifold!;
                        expect(distance(a.normal, b.normal)).toBeLessThan(2e-5);
                        expect(a.friction).toBe(b.friction);
                        for (const [k, p] of a.points.entries()) {
                            const q = b.points[k];
                            expect(distance(p.anchorA, q.anchorA)).toBeLessThan(2e-5);
                            expect(distance(p.anchorB, q.anchorB)).toBeLessThan(2e-5);
                            expect(Math.abs(p.separation - q.separation)).toBeLessThan(2e-5);
                        }
                    }
                    for (const [i, expected] of ref.bodies.entries()) {
                        const b = actual.bodies[i];
                        const pos = distance(b.center, expected.center);
                        const rot =
                            2 *
                            Math.min(
                                distance(b.rotation, expected.rotation),
                                distance(
                                    b.rotation,
                                    expected.rotation.map((x) => -x),
                                ),
                            );
                        worstPosition = Math.max(worstPosition, pos);
                        worstAngle = Math.max(worstAngle, rot);
                        expect(pos).toBeLessThan(1e-3);
                        expect(rot).toBeLessThan(1e-3);
                    }
                    if (limits !== undefined) expect(limited.size).toBe(12);
                    if (first && "foot" in setup) {
                        const contact = actual.contacts.find(
                            (c) => c.shapeB === (setup.foot === 6 ? 1 : 2),
                        );
                        expect(contact?.touching).toBe(true);
                        const loaded = contact!.manifold!.points.filter((p) => p.separation < 0);
                        expect(loaded.length).toBe(setup.pitch === 0 ? 4 : 2);
                        if (setup.pitch !== 0) {
                            const b = state.bodies[setup.foot + 1];
                            for (const p of loaded) {
                                const local = rotate(
                                    conjugate(b.rotation),
                                    p.anchorB.map((x, k) => x + b.center[k] - b.origin[k]),
                                );
                                expect(-Math.sign(setup.pitch) * local[0]).toBeGreaterThan(0.07);
                            }
                        }
                    }
                    if (first && "crossFoot" in setup) {
                        const touching = actual.contacts.filter((c) => c.touching);
                        expect(touching.map((c) => [c.shapeA, c.shapeB])).toEqual([[1, 2]]);
                        expect(touching[0].manifold!.points.some((p) => p.separation < 0)).toBe(
                            true,
                        );
                    }
                    if (first && "inverted" in setup) {
                        expect(rotate(state.bodies[1].rotation, [0, 0, 1])[2]).toBeGreaterThan(0);
                        const up = rotate(actual.bodies[1].rotation, [0, 0, 1]);
                        expect(up[1]).toBeLessThan(-0.99);
                        expect(up[2]).toBeLessThan(0);
                    }
                }
                expect(batch.validationError()).toBeUndefined();
                console.log({
                    worlds,
                    scenarios: schedule.length,
                    stageStops: schedule.length * HOLD_STEPS * batchStops.length,
                    worstStage,
                    worstJoint,
                    worstPosition,
                    worstAngle,
                });
            } finally {
                oracle.close();
                batch.dispose();
            }
        },
        120_000,
    );
}

test.skipIf(!cudaAvailable())(
    "CUDA: FAA clamp saturates at ±5 N m under synthetic control range",
    () => {
        const joints = berkeleyJoints(model);
        const batch = new CudaPositionBatch(1, rows, joints, BERKELEY_HOME, (i) => ({
            ...model[i].hinge!,
            midpoint: model[i].midpoint,
            // Deliberately not a legal task control range. Leave kp and the torque cap unchanged.
            range: model[i].foot ? [-10, 10] : model[i].hinge!.range,
        }));
        try {
            batch.capture();
            for (const sign of [-1, 1]) {
                batch.restore();
                batch.setTargets(
                    Float32Array.from(BERKELEY_HOME, (q, i) => (model[i + 1].foot ? 10 * sign : q)),
                );
                batch.applyTargets();
                const f = new Float32Array(batch.rows().bodies.buffer);
                for (const i of [5, 11]) {
                    const j = joints[i];
                    const axis = rotate(qmul(model[j.a - 1].rotation, j.frameA), [0, 0, 1]);
                    expect(
                        axis.reduce((t, x, k) => t + x * f[j.b * BODY_FLOATS + 56 + k], 0),
                    ).toBeCloseTo(5 * sign, 5);
                }
            }
        } finally {
            batch.dispose();
        }
    },
);
