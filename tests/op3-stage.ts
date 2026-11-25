import { expect, test } from "bun:test";
import {
    openStepOracle,
    SOLVER_STAGES,
    type SolverStage,
    type StepScene,
} from "box3d-oracle/bin/step.ts";
import { SHAPE_FLOATS } from "../src/contacts";
import { CudaOp3Batch, cudaAvailable } from "../src/cuda";
import { axisAngle, conjugate, qmul, rotate, twistAngle, UP } from "../src/humanoid-rows";
import {
    OP3_CONTACT_EXCLUDES,
    OP3_CONTROL,
    OP3_FRICTION,
    OP3_GROUND_HALF_EXTENT,
    OP3_HOME,
    OP3_JOINT_HERTZ,
    OP3_SUB_STEP_COUNT,
    op3Joints,
    op3Model,
    op3Rows,
    op3Scale,
    op3Torques,
} from "../src/op3-rows";
import { BODY_FLOATS, JOINT_FLOATS } from "../src/scene";
import { menagerieSceneShapes } from "./menagerie-scene";
import { BOX3D_SHA, portResult, portState } from "./step-oracle";

export function op3Scene(scale: number, selfContacts = true): StepScene {
    const model = op3Model(scale);
    const bodyId = (name: string) => model.findIndex((body) => body.name === name) + 1;
    return {
        world: {
            gravity: [0, -9.81, 0],
            timeStep: 1 / 240,
            subStepCount: OP3_SUB_STEP_COUNT,
            contactSpeed: op3Scale(scale).contactSpeed,
        },
        bodies: [
            { type: "static", position: [0, -scale, 0], rotation: [0, 0, 0, 1] },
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
                halfExtents: [
                    OP3_GROUND_HALF_EXTENT * scale,
                    scale,
                    OP3_GROUND_HALF_EXTENT * scale,
                ],
                friction: OP3_FRICTION,
                categoryBits: 1n,
                maskBits: 2n,
            },
            ...menagerieSceneShapes(model, OP3_FRICTION).map((shape) =>
                selfContacts ? shape : { ...shape, maskBits: 1n },
            ),
        ],
        joints: [
            ...op3Joints(scale, model).map((j): StepScene["joints"][number] => ({
                kind: "revolute",
                bodyA: j.a,
                bodyB: j.b,
                localFrameA: { p: j.anchor, q: j.frame },
                localFrameB: { p: [0, 0, 0], q: j.frame },
                enableLimit: false,
                enableSpring: true,
                hertz: j.hertz,
                dampingRatio: j.dampingRatio,
                enableMotor: true,
                maxMotorTorque: j.frictionLoss,
                constraintHertz: OP3_JOINT_HERTZ,
            })),
            ...OP3_CONTACT_EXCLUDES.map(([a, b]): StepScene["joints"][number] => ({
                kind: "filter",
                bodyA: bodyId(a),
                bodyB: bodyId(b),
            })),
        ],
    };
}

const distance = (a: ArrayLike<number>, b: readonly number[]) =>
    Math.hypot(...b.map((x, i) => x - a[i]));
const substepRate = 240 * OP3_SUB_STEP_COUNT;
const stops = Array.from({ length: OP3_SUB_STEP_COUNT }, (_, substep) =>
    (Object.keys(SOLVER_STAGES) as SolverStage[]).map((stage) => ({ substep, stage })),
).flat();
const impulses = [40, 41, 42, 44, 45, 64, 68, 72, 73];
type V3 = [number, number, number];
const add = (a: V3, b: V3) => a.map((v, k) => v + b[k]) as V3;
const sub = (a: V3, b: V3) => a.map((v, k) => v - b[k]) as V3;
const cross = ([x, y, z]: V3, [a, b, c]: V3): V3 => [y * c - z * b, z * a - x * c, x * b - y * a];

// Each case is a fixed articulated initial state, not an edited solver row.
// Isolate wraps so a tumble or another joint cannot mask a missing crossing.
function schedule(scale: number) {
    const model = op3Model(scale);
    return [-6, -5, -4, -3, -2, -1, ...OP3_HOME.map((_, j) => j)]
        .map((probe) => {
            const angles = [...OP3_HOME] as number[];
            const floor = probe === -3 || probe === -2;
            if (floor || probe === -6) angles.fill(0);
            if (probe === -6) {
                angles[9] = angles[13] = 0.17;
                angles[15] = angles[19] = -0.17;
                angles[8] = 0.04;
                angles[18] = 0.02;
            } else if (probe < 8) {
                // Separate the soles for the floor, cap and inversion probes.
                angles[9] = angles[13] = -0.16;
                angles[15] = angles[19] = 0.16;
            }
            if (probe >= 0)
                angles[probe] = Math.PI - (probe === 10 || probe === 16 ? 0.000005 : 0.00025);
            // Start close enough to cross inversion at 1.5 rad/s in one 1/240 s step.
            const rootAngle = probe === -2 ? 0.25 : probe === -1 ? Math.PI - 0.003 : 0;
            const turns = model.map((_, i) =>
                i === 0 ? probe === -1 : i === probe + 1 && probe >= 0,
            );
            const rootRotation = qmul(axisAngle([0, 0, 1], rootAngle), UP);
            const positions: V3[] = [],
                rotations: (typeof UP)[] = [];
            const jointVelocities: V3[] = [],
                angular: V3[] = [];
            let minY = Infinity;
            for (const [i, body] of model.entries()) {
                const p = body.parent;
                const position =
                    p < 0
                        ? ([0, 0, 0] as V3)
                        : add(positions[p], rotate(rotations[p], body.offset));
                const rotation =
                    p < 0 ? rootRotation : qmul(rotations[p], axisAngle(body.axis!, angles[i - 1]));
                const velocity =
                    p < 0
                        ? ([0, 0, 0] as V3)
                        : add(jointVelocities[p], cross(angular[p], sub(position, positions[p])));
                const spin =
                    p < 0
                        ? ([0, 0, turns[i] ? 1.5 : 0] as V3)
                        : turns[i]
                          ? add(
                                angular[p],
                                rotate(
                                    rotations[p],
                                    body.axis!.map((x) => (x * 1.5) / Math.sqrt(scale)),
                                ),
                            )
                          : angular[p];
                positions.push(position);
                rotations.push(rotation);
                jointVelocities.push(velocity);
                angular.push(spin);
                for (const foot of body.feet)
                    for (let corner = 0; corner < 8; corner++) {
                        const local = foot.center.map(
                            (x, k) => x + (corner & (1 << k) ? 1 : -1) * foot.halfExtents[k],
                        );
                        minY = Math.min(minY, position[1] + rotate(rotation, local)[1]);
                    }
            }
            const height = floor ? -minY - 0.001 * scale : 1.25 * scale;
            const states = Float32Array.from(
                model.flatMap((body, i) => {
                    const p = positions[i],
                        w = angular[i];
                    const v = add(jointVelocities[i], cross(w, rotate(rotations[i], body.center)));
                    return [p[0], p[1] + height, p[2], 0, ...rotations[i], ...v, 0, ...w, 0];
                }),
            );
            const targets = angles.map((a, i) =>
                probe === -5 ? -4 : probe === -4 || probe === i ? 4 : a,
            );
            return { states, targets, probe };
        })
        .flatMap((sample) =>
            sample.probe === -3 || sample.probe === -2
                ? [sample, { ...sample, states: undefined }]
                : [sample],
        );
}

function anglesOf(
    state: ReturnType<typeof portState>["bodies"],
    joints: ReturnType<typeof op3Joints>,
) {
    return joints.map((j) =>
        twistAngle(
            qmul(conjugate(qmul(state[j.a].rotation, j.frame)), qmul(state[j.b].rotation, j.frame)),
        ),
    );
}

export function registerOp3Stages(count: number) {
    for (const scale of [1, 1.83]) {
        test.skipIf(!cudaAvailable())(
            `cuda: OP3 shared stages at ${scale}x, ${count} worlds`,
            async () => {
                const full = new CudaOp3Batch(count, scale);
                const fullRows = op3Rows(scale);
                const fullOracle = await openStepOracle(BOX3D_SHA, op3Scene(scale), undefined, {
                    lanes: 0,
                });
                // Self contact can physically stop a joint short of pi. Keep ground contact,
                // but omit self pairs on both sides so these probes isolate the angle wrap.
                const ground = new CudaOp3Batch(count, scale, undefined, false);
                const groundRows = op3Rows(scale, undefined, false);
                const groundOracle = await openStepOracle(
                    BOX3D_SHA,
                    op3Scene(scale, false),
                    undefined,
                    {
                        lanes: 0,
                    },
                );
                // Replay every substep in one world. At batch width, replay four
                // distributed substeps plus the full step at every schedule input.
                const batchStops =
                    count === 1 ? stops : stops.filter(({ substep }) => substep % 5 === 0);
                const joints = op3Joints(scale);
                const shapeIds = new Uint32Array(fullRows.shapes.buffer);
                const positiveCaps = new Set<number>(),
                    negativeCaps = new Set<number>(),
                    wraps = new Set<number>();
                const flat = new Set<number>(),
                    edgeFeet = new Set<number>(),
                    crossFeet = new Set<string>();
                let previous = fullOracle.initial,
                    lowestUp = 1,
                    pastInverted = false;
                const worst = {
                    velocity: 0,
                    delta: 0,
                    joint: 0,
                    passive: 0,
                    position: 0,
                    rotation: 0,
                };
                const mask = new Uint32Array(count).fill(1);
                try {
                    for (const [step, sample] of schedule(scale).entries()) {
                        const wrap = sample.probe >= 0;
                        const batch = wrap ? ground : full;
                        const rows = wrap ? groundRows : fullRows;
                        const oracle = wrap ? groundOracle : fullOracle;
                        if (sample.states) {
                            const states = new Float32Array(count * sample.states.length);
                            for (let world = 0; world < count; world++)
                                states.set(sample.states, world * sample.states.length);
                            batch.reset(mask, states);
                            previous = oracle.initial;
                        }
                        const targets = Float32Array.from(
                            { length: count * OP3_HOME.length },
                            (_, i) => sample.targets[i % OP3_HOME.length],
                        );
                        batch.setTargets(targets);
                        batch.applyTargets();
                        batch.capture();
                        const state = portState(rows, batch.shared(step, "input"), 0, 0, previous);
                        for (const _ of OP3_CONTACT_EXCLUDES) state.joints.push([]);
                        const dynamic = state.bodies.slice(1);
                        const torques = op3Torques(
                            dynamic.map((b) => b.rotation),
                            targets,
                            scale,
                        );
                        for (const [i, t] of torques.entries())
                            if (distance(dynamic[i].torque!, t) >= 1e-3)
                                throw new Error(
                                    `step ${step} body ${i} drive: ${distance(dynamic[i].torque!, t)}`,
                                );
                        const angles = anglesOf(state.bodies, joints);
                        for (const [i, j] of joints.entries()) {
                            const goal = Math.max(-OP3_CONTROL, Math.min(OP3_CONTROL, targets[i]));
                            const demand = j.kp * (goal - angles[i]);
                            if (demand > j.maxForce) positiveCaps.add(i);
                            if (demand < -j.maxForce) negativeCaps.add(i);
                        }
                        for (const stop of batchStops) {
                            const at = `${step}/${stop.substep}/${stop.stage}`;
                            batch.restore();
                            batch.step(stop);
                            const reference = (await oracle.step({ ...state, stop })).stage!;
                            const result = batch.shared(step, at);
                            const body = new Float32Array(result.bodies.buffer);
                            const joint = new Float32Array(result.joints.buffer);
                            for (const [i, b] of reference.bodies.entries())
                                if (b) {
                                    for (const [lane, want] of [
                                        [8, b.linearVelocity],
                                        [12, b.angularVelocity],
                                        [16, b.deltaPosition],
                                        [20, b.deltaRotation],
                                    ] as const) {
                                        const error = distance(
                                            body.subarray(i * BODY_FLOATS + lane),
                                            want,
                                        );
                                        const bound =
                                            lane < 16
                                                ? 1e-2 * Math.max(240, Math.hypot(...want))
                                                : lane === 20
                                                  ? 5e-4
                                                  : 1e-3;
                                        if (lane < 16)
                                            worst.velocity = Math.max(
                                                worst.velocity,
                                                error / Math.max(240, Math.hypot(...want)),
                                            );
                                        else
                                            worst.delta = Math.max(
                                                worst.delta,
                                                error * (lane === 20 ? 2 : 1),
                                            );
                                        if (!(error < bound))
                                            throw new Error(
                                                `${at} body ${i} lane ${lane}: ${error} >= ${bound}`,
                                            );
                                    }
                                }
                            for (const [i, want] of reference.joints
                                .slice(0, joints.length)
                                .entries()) {
                                const actual = impulses.map(
                                    (lane) => joint[i * JOINT_FLOATS + lane],
                                );
                                const error =
                                    distance(actual, want) / Math.max(1, Math.hypot(...want));
                                const passive = Math.hypot(
                                    actual[5] - want[5],
                                    actual[6] - want[6],
                                );
                                worst.joint = Math.max(worst.joint, error);
                                worst.passive = Math.max(worst.passive, passive);
                                if (!(error < 1e-2)) throw new Error(`${at} joint ${i}: ${error}`);
                                // Inspect the friction motor under saturated drives before float spread grows.
                                if (
                                    sample.probe <= -4 &&
                                    stop.substep === 0 &&
                                    stop.stage === "solve" &&
                                    Math.abs(actual[6] - want[6]) >=
                                        (0.5 * joints[i].frictionLoss) / substepRate
                                )
                                    throw new Error(
                                        `${at} joint ${i}: friction motor ${actual[6]} vs ${want[6]}`,
                                    );
                            }
                        }
                        batch.restore();
                        batch.stepPhysics();
                        previous = await oracle.step(state);
                        const { result } = portResult(rows, batch.shared(step, "final"), 0);
                        const endAngles = anglesOf(result.bodies, joints);
                        const refAngles = anglesOf(previous.bodies, joints);
                        if (sample.probe >= 0) {
                            const i = sample.probe;
                            if (
                                angles[i] < OP3_CONTROL &&
                                angles[i] - endAngles[i] > Math.PI &&
                                angles[i] - refAngles[i] > Math.PI
                            )
                                wraps.add(i);
                            else
                                console.log({
                                    i,
                                    start: angles[i],
                                    end: endAngles[i],
                                    ref: refAngles[i],
                                });
                        }
                        const contacts = (r: typeof result) =>
                            r.contacts.map((c) => [
                                c.id,
                                c.shapeA,
                                c.shapeB,
                                c.color,
                                c.touching,
                                c.manifold?.points.map((p) => p.featureId) ?? [],
                            ]);
                        expect(contacts(result), `step ${step} probe ${sample.probe}`).toEqual(
                            contacts(previous),
                        );
                        for (const [i, b] of result.bodies.entries()) {
                            const r = previous.bodies[i];
                            const sign =
                                b.rotation.reduce((sum, x, k) => sum + x * r.rotation[k], 0) < 0
                                    ? -1
                                    : 1;
                            const position = distance(b.center, r.center);
                            const rotation =
                                2 *
                                distance(
                                    b.rotation,
                                    r.rotation.map((x) => sign * x),
                                );
                            worst.position = Math.max(worst.position, position);
                            worst.rotation = Math.max(worst.rotation, rotation);
                            if (!(position < 1e-3 && rotation < 1e-3))
                                throw new Error(
                                    `step ${step} body ${i} final pose: ${position} m, ${rotation} rad`,
                                );
                        }
                        for (const c of previous.contacts) {
                            const a = shapeIds[c.shapeA * SHAPE_FLOATS];
                            const b = shapeIds[c.shapeB * SHAPE_FLOATS];
                            if (!c.touching || !c.manifold?.points.some((p) => p.separation < 0))
                                continue;
                            if (a !== 0) {
                                if ((a === 15 && b === 21) || (a === 21 && b === 15))
                                    crossFeet.add(
                                        [c.shapeA, c.shapeB].sort((x, y) => x - y).join(":"),
                                    );
                                continue;
                            }
                            if (b !== 15 && b !== 21) continue;
                            const foot = shapeIds[c.shapeB * SHAPE_FLOATS];
                            const up = Math.abs(
                                rotate(previous.bodies[foot].rotation, [0, 0, 1])[1],
                            );
                            if (up > 0.999) flat.add(c.shapeB);
                            if (up < 0.99) edgeFeet.add(foot);
                        }
                        if (sample.probe === -1) {
                            const forward = (b: { rotation: readonly number[] }) =>
                                rotate(b.rotation, [1, 0, 0])[1];
                            const up = (b: { rotation: readonly number[] }) =>
                                rotate(b.rotation, [0, 0, 1])[1];
                            pastInverted =
                                forward(state.bodies[1]) > 0 &&
                                forward(result.bodies[1]) < 0 &&
                                forward(previous.bodies[1]) < 0;
                            lowestUp = Math.max(up(result.bodies[1]), up(previous.bodies[1]));
                        }
                    }
                    console.log({
                        scale,
                        count,
                        positiveCaps: positiveCaps.size,
                        negativeCaps: negativeCaps.size,
                        wraps: [...wraps],
                        flat: [...flat],
                        edgeFeet: [...edgeFeet],
                        crossFeet: [...crossFeet].sort(),
                        lowestUp,
                        pastInverted,
                        worst,
                    });
                    expect(positiveCaps.size).toBe(20);
                    expect(negativeCaps.size).toBe(20);
                    expect(wraps.size).toBe(20);
                    expect(flat.size).toBe(4);
                    expect([...edgeFeet].sort((a, b) => a - b)).toEqual([15, 21]);
                    expect(lowestUp).toBeLessThan(-0.999);
                    expect(pastInverted).toBe(true);
                    expect([...crossFeet].sort()).toEqual(["21:28", "21:29", "22:28", "22:29"]);
                } finally {
                    fullOracle.close();
                    groundOracle.close();
                    full.dispose();
                    ground.dispose();
                }
            },
            180_000,
        );
    }
}
