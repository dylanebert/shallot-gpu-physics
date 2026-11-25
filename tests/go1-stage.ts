import { expect } from "bun:test";
import { SOLVER_STAGES, type SolverStage } from "box3d-oracle/bin/step.ts";
import { SHAPE_FLOATS, SHAPE_KIND } from "../src/contacts";
import { go1Joints, go1Model, go1Rows, go1Torques } from "../src/go1";
import { conjugate, qmul, rotate, twistAngle } from "../src/humanoid";
import { BODY_FLOATS, JOINT_FLOATS } from "../src/scene";
import { GO1_BACKENDS } from "./go1-backend";
import { GO1_STEPS, go1Target } from "./go1-schedule";
import { SwitchReport } from "./speculative-switches";
import { registerStageReplay } from "./stage-replay";
import { BOX3D_SHA, go1Scene, openStepOracle, portResult, portState } from "./step-oracle";
import { switchOperands } from "./switch-operands";

const model = go1Model();
const rows = go1Rows();
const scene = go1Scene();
// At the shorter collision interval, let each pattern drive slightly longer
// so the stress rollout still reaches all 24 limit sides.
const pace = 21 / 20;
const steps = Math.ceil(GO1_STEPS * pace);

const distance = (actual: ArrayLike<number>, expected: readonly number[]) =>
    Math.hypot(...expected.map((x, i) => x - actual[i]));
const joints = go1Joints(model);
const revoluteImpulses = [40, 41, 42, 44, 45, 64, 68, 72, 73];
const stops = Array.from({ length: 4 }, (_, substep) =>
    (Object.keys(SOLVER_STAGES) as SolverStage[]).map((stage) => ({ substep, stage })),
).flat();

// Report 1e-3 velocity and impulse crossings; 1e-2 guards against gross local
// errors, not legitimate spread. Deltas retain their hard 1e-3 bound. The Go1
// qualify-oracle hold judges whole steps, not snapshots. At the calf's ~430 rad/s
// long-axis spin, Box3D velocity integration amplified input spread ~29x.
export function registerGo1Stages(count: number) {
    for (const backend of GO1_BACKENDS) {
        async function* replay() {
            const batch = await backend.open(count);
            const oracle = await openStepOracle(BOX3D_SHA, scene, undefined, { lanes: 0 });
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
                const stageCrossings: {
                    step: number;
                    stage: string;
                    body?: number;
                    joint?: number;
                    lane?: number;
                    scaled: number;
                }[] = [];
                const shapeIds = new Uint32Array(rows.shapes.buffer);
                const switchReport = new SwitchReport();
                for (let step = 0; step < steps; step++) {
                    const targets = Float32Array.from({ length: count * 12 }, (_, i) =>
                        go1Target(Math.floor(step / pace), i % 12),
                    );
                    batch.setTargets(targets);
                    batch.applyTargets();
                    batch.capture();
                    const before = await batch.shared(step, "input");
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
                        targets,
                    );
                    for (const [i, t] of torques.entries())
                        expect(distance(dynamic[i].torque!, t)).toBeLessThan(1e-3);
                    const switches = switchReport.step(oracle, state);
                    for (const stop of stops) {
                        const stage = `${stop.substep}/${stop.stage}`;
                        batch.restore();
                        batch.step(stop);
                        const [reference, r] = await Promise.all([
                            oracle.step({ ...state, stop }),
                            batch.shared(step, stage),
                        ]);
                        const f = new Float32Array(r.bodies.buffer);
                        const jointFloats = new Float32Array(r.joints.buffer);
                        for (const { d, margin } of switchOperands(
                            rows,
                            r,
                            reference,
                            stop,
                            `${step}/${stage}`,
                        ))
                            await switches.check(reference, d, margin, `${step}/${stage}`, stop);
                        const result = (await switches.reference(reference, stop)).stage!;
                        for (const [i, expected] of result.joints.entries()) {
                            const actual = revoluteImpulses.map(
                                (lane) => jointFloats[i * JOINT_FLOATS + lane],
                            );
                            const error =
                                distance(actual, expected) / Math.max(1, Math.hypot(...expected));
                            if (!Number.isFinite(error) || error > 1e-2)
                                throw new Error(`step ${step} ${stage} joint ${i}: ${error}`);
                            if (error >= 1e-3)
                                stageCrossings.push({ step, stage, joint: i, scaled: error });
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
                                if (
                                    !Number.isFinite(scaled) ||
                                    (offset < 16 ? scaled > 1e-2 : scaled >= 1e-3)
                                )
                                    throw new Error(
                                        `step ${step} ${stage} body ${i} lane ${offset}: ${scaled}`,
                                    );
                                if (scaled >= 1e-3)
                                    stageCrossings.push({
                                        step,
                                        stage,
                                        body: i,
                                        lane: offset,
                                        scaled,
                                    });
                            }
                        }
                    }
                    batch.restore();
                    batch.stepPhysics();
                    const [final, endRows] = await Promise.all([
                        oracle.step(state),
                        batch.shared(step, "final"),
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
                    if (step === 189) {
                        // Box3D on the corrected trajectory has no overflow at this frame.
                        // The offset-target lifecycle test covers a nonempty overflow graph.
                        expect(previous.contacts.filter((c) => c.color === 23)).toEqual([]);
                    }
                    if (step === 0) {
                        // The 50 m hull's first shallow contact has a native float32
                        // witness normal measurably off the analytic top-face normal.
                        const isFloorSphere = (c: (typeof port.contacts)[number]) =>
                            c.shapeA === 0 &&
                            shapeIds[c.shapeB * SHAPE_FLOATS + 1] === SHAPE_KIND.sphere &&
                            c.touching;
                        const native = previous.contacts.find(isFloorSphere)!.manifold!.normal;
                        const actual = port.contacts.find(isFloorSphere)!.manifold!.normal;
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
                    const poseReference = await switches.reference(previous);
                    for (const [i, b] of port.bodies.entries()) {
                        const ref = poseReference.bodies[i];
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
                    for (const c of previous.contacts)
                        if (
                            c.touching &&
                            c.shapeA === 0 &&
                            shapeIds[c.shapeB * SHAPE_FLOATS + 1] === SHAPE_KIND.sphere
                        )
                            feet.add(c.shapeB);
                    lowestUp = Math.min(
                        lowestUp,
                        Math.max(
                            rotate(previous.bodies[1].rotation, [0, 0, 1])[1],
                            rotate(port.bodies[1].rotation, [0, 0, 1])[1],
                        ),
                    );
                    yield step;
                }
                const validation = await batch.validationError();
                if (validation) throw new Error(validation);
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
                        stageCrossingStops: new Set(
                            stageCrossings.map(({ step, stage }) => `${step}/${stage}`),
                        ).size,
                        stageCrossings,
                        ...switchReport,
                        maxPosition,
                        maxRotation,
                        lowestUp,
                        limits: [lows.size, highs.size, gpuLows.size, gpuHighs.size],
                        forceCaps: [negativeForce.size, positiveForce.size],
                        feet: feet.size,
                    }),
                );
            } finally {
                oracle.close();
                batch.dispose();
            }
        }
        registerStageReplay(
            `${backend.name}: ${count} Go1: Box3D stages from the same rows`,
            backend.skip ?? false,
            steps,
            replay,
            count === 1 ? steps : 55,
        );
    }
}
