import { expect } from "bun:test";
import {
    type Decision,
    SOLVER_STAGES,
    type SolverStage,
    type StepOracle,
    type StepScene,
    type StepState,
} from "box3d-oracle/bin/step.ts";
import {
    ANT_FRICTION,
    ANT_GROUND_HALF_EXTENT,
    ANT_JOINT_HERTZ,
    ANT_SUB_STEP_COUNT,
    antModel,
    antRows,
} from "../src/ant-rows";
import { CudaAntBatch, cudaAvailable } from "../src/cuda";
import { rotate } from "../src/humanoid-rows";
import { BODY_FLOATS, JOINT_FLOATS } from "../src/scene";
import { registerStageReplay } from "./stage-replay";
import { BOX3D_SHA, openStepOracle, portResult, portState } from "./step-oracle";

const distance = (actual: ArrayLike<number>, ref: readonly number[]) =>
    Math.hypot(...ref.map((x, i) => x - actual[i]));
const stopsAt = (substeps: number[]) =>
    substeps.flatMap((substep) =>
        (Object.keys(SOLVER_STAGES) as SolverStage[]).map((stage) => ({ substep, stage })),
    );

async function nudgedDecisions(oracle: StepOracle, state: StepState): Promise<Decision[][]> {
    const float = new Float32Array(1);
    const bits = new Uint32Array(float.buffer);
    let seed = 1;
    const nudge = (value: number) => {
        seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0;
        if (value === 0) return value;
        float[0] = value;
        bits[0] += (seed >>> 31 ? 1 : -1) * (value > 0 ? 1 : -1);
        return float[0];
    };
    const replays = [];
    for (let i = 0; i < 128; i++) {
        const input = structuredClone(state);
        for (const body of input.bodies.slice(1))
            for (const key of [
                "origin",
                "center",
                "rotation",
                "linearVelocity",
                "angularVelocity",
                "force",
                "torque",
            ] as const) {
                const vector = body[key];
                if (vector) for (let j = 0; j < vector.length; j++) vector[j] = nudge(vector[j]);
            }
        input.joints = input.joints.map((joint) => joint.map(nudge));
        replays.push((await oracle.step(input)).decisions);
    }
    return replays;
}

function sceneAt(scale: number): StepScene {
    const { bodies, joints, radius, units } = antModel(scale);
    const extent = ANT_GROUND_HALF_EXTENT * scale;
    return {
        world: {
            gravity: [0, -9.81, 0],
            timeStep: 1 / 60,
            subStepCount: ANT_SUB_STEP_COUNT,
            contactSpeed: units.contactSpeed,
        },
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
            constraintHertz: ANT_JOINT_HERTZ,
            enableSpring: true,
            hertz: j.hertz,
            dampingRatio: j.dampingRatio,
        })),
    };
}

export function registerAntStages(count: number, prefix?: number) {
    for (const scale of [1, 0.585]) {
        const steps = prefix ?? (scale === 1 ? 480 : 420);
        registerStageReplay(
            `CUDA Ant stages: ${count} worlds at ${scale}${prefix === undefined ? "" : ` (first ${prefix} steps)`}`,
            !cudaAvailable(),
            steps,
            async function* () {
                const stops = stopsAt(
                    count === 1
                        ? Array.from({ length: ANT_SUB_STEP_COUNT }, (_, i) => i)
                        : [0, 5, 10, 15],
                );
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
                    const impulseCrossings = new Set<string>();
                    let worstImpulseStop = "";
                    // Limit activation (impulse > 0) is a continuous clamp, not the c > 0
                    // solver branch. See the first sampled mismatches (CUDA vs oracle):
                    // 1x, both widths: 124/5/relax, joint 0 lower, 1.161e-3 vs 0 (26/128 flips).
                    // 0.585x, 1 world: 41/13/relax, joint 2 upper, 2.839e-6 vs 0 (29/128).
                    // 0.585x, 4096: 289/15/relax, joint 4 lower, 2.493e-5 vs 0 (53/128).
                    // Flip rates are from one-ULP oracle replays; the impulse guard still applies.
                    let activationMismatches = 0;
                    const branchMismatches = { illConditioned: 0, near: 0, nudged: 0 };
                    let firstBranchMismatch: string | undefined;
                    let largestBranchMismatch:
                        | { marginOverBound: number; detail: string }
                        | undefined;
                    type ActivationMismatch = {
                        stop: string;
                        joint: number;
                        side: "lower" | "upper";
                        cuda: number;
                        oracle: number;
                    };
                    let firstActivationMismatch: ActivationMismatch | undefined;
                    let largestActivationMismatch: ActivationMismatch | undefined;
                    let up = 1,
                        maxPos = 0,
                        maxRot = 0,
                        maxVelocity = 0,
                        maxImpulse = 0;
                    // Each held action mask selects the positive motors in actuator order.
                    // The two scales need different holds to hit both limits and invert.
                    const { amplitude, hold, masks } =
                        scale === 1
                            ? { amplitude: 0.25, hold: 90, masks: [144, 19, 43, 190, 200, 254] }
                            : { amplitude: 0.035, hold: 70, masks: [51, 220, 89, 24, 172, 116] };
                    for (let step = 0; step < steps; step++) {
                        const mask = masks[Math.floor(step / hold)];
                        const actions = Float32Array.from({ length: count * 8 }, (_, i) =>
                            mask & (1 << (i % 8)) ? amplitude : -amplitude,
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
                        let replays: Decision[][] | undefined;
                        for (const stop of stops) {
                            batch.restore();
                            batch.step(stop);
                            const r = batch.shared(step, `${stop.substep}/${stop.stage}`);
                            const result = await oracle.step({ ...state, stop });
                            const ref = result.stage!;
                            const f = new Float32Array(r.bodies.buffer);
                            const jf = new Float32Array(r.joints.buffer);
                            if (stop.stage === "solve") {
                                const seen = new Set<number>();
                                for (const d of result.decisions) {
                                    // Occurrences count the current velocity integration; stops are zero-based.
                                    if (d.stage !== 1 || d.substep !== stop.substep + 1) continue;
                                    if (d.kind !== "revolute-lower" && d.kind !== "revolute-upper")
                                        continue;
                                    const side = d.kind === "revolute-lower" ? 0 : 1;
                                    const key = 2 * d.id + side;
                                    if (d.id < 0 || d.id >= rows.jointCount || seen.has(key))
                                        throw new Error(
                                            `Unexpected limit decision: ${JSON.stringify(d)}`,
                                        );
                                    seen.add(key);
                                    // CUDA's solve-stop snapshot contains the actual branch operands.
                                    const cuda = jf[d.id * JOINT_FLOATS + 74 + side];
                                    const margin = d.quantity - d.threshold;
                                    if (!Number.isFinite(cuda))
                                        throw new Error("Nonfinite CUDA limit margin");
                                    if (cuda > 0 === margin > 0) continue;
                                    const mismatch = `${step}/${stop.substep}/solve: joint ${d.id} ${d.kind}, CUDA c ${cuda}, oracle margin ${margin}, bound ${d.bound}`;
                                    // The local bound does not include spread accumulated in
                                    // earlier substeps. Require evidence for this occurrence.
                                    const flagged = (flag: (typeof result.near)[number]) =>
                                        flag.kind === d.kind &&
                                        flag.id === d.id &&
                                        flag.quantity === d.quantity &&
                                        flag.bound === d.bound;
                                    let evidence: keyof typeof branchMismatches;
                                    if (result.illConditioned.some(flagged))
                                        evidence = "illConditioned";
                                    else if (result.near.some(flagged)) evidence = "near";
                                    else {
                                        replays ??= await nudgedDecisions(oracle, state);
                                        if (
                                            !replays.some((decisions) =>
                                                decisions.some(
                                                    (other) =>
                                                        other.kind === d.kind &&
                                                        other.id === d.id &&
                                                        other.substep === d.substep &&
                                                        other.stage === d.stage &&
                                                        other.point === d.point &&
                                                        other.quantity > other.threshold ===
                                                            cuda > 0,
                                                ),
                                            )
                                        )
                                            throw new Error(
                                                `${mismatch}; no one-ULP replay took CUDA's side`,
                                            );
                                        evidence = "nudged";
                                    }
                                    branchMismatches[evidence]++;
                                    const detail = `${mismatch} (${evidence})`;
                                    firstBranchMismatch ??= detail;
                                    const marginOverBound = Math.abs(margin) / d.bound;
                                    if (
                                        !largestBranchMismatch ||
                                        marginOverBound > largestBranchMismatch.marginOverBound
                                    )
                                        largestBranchMismatch = { marginOverBound, detail };
                                }
                                expect(seen.size).toBe(2 * rows.jointCount);
                            }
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
                                const label = `${step}/${stop.substep}/${stop.stage}`;
                                for (const [side, lane] of [
                                    ["lower", 7],
                                    ["upper", 8],
                                ] as const) {
                                    const cuda = actual[lane];
                                    const oracle = target[lane];
                                    if (cuda > 0 === oracle > 0) continue;
                                    activationMismatches++;
                                    const mismatch = { stop: label, joint: i, side, cuda, oracle };
                                    firstActivationMismatch ??= mismatch;
                                    if (
                                        !largestActivationMismatch ||
                                        Math.max(cuda, oracle) >
                                            Math.max(
                                                largestActivationMismatch.cuda,
                                                largestActivationMismatch.oracle,
                                            )
                                    )
                                        largestActivationMismatch = mismatch;
                                }
                                const error =
                                    distance(actual, target) / Math.max(1, Math.hypot(...target));
                                if (error >= 1e-3) impulseCrossings.add(label);
                                if (error > maxImpulse) {
                                    maxImpulse = error;
                                    worstImpulseStop = `${label}: joint ${i}`;
                                }
                                // Gross-error guard, not a spread claim. At 1x in one world,
                                // the oracle's one-ULP spread was 0.114 at 309/3/solve, joint 4,
                                // matching CUDA's 0.114 with discrete state agreeing.
                                if (!(error < 0.25))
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
                        yield step;
                    }
                    console.log({
                        scale,
                        count,
                        maxPos,
                        maxRot,
                        maxVelocity,
                        velocityCrossings: velocityCrossings.size,
                        maxImpulse,
                        impulseCrossings: impulseCrossings.size,
                        worstImpulseStop,
                        activationMismatches,
                        firstActivationMismatch,
                        largestActivationMismatch,
                        branchMismatches,
                        firstBranchMismatch,
                        largestBranchMismatch,
                        up,
                        feet: [...feet],
                        low: [...low],
                        high: [...high],
                    });
                    expect(feet.size).toBe(4);
                    // Only the full schedule is designed to reach both limits and invert.
                    if (prefix === undefined) {
                        expect([low.size, high.size, nativeLow.size, nativeHigh.size]).toEqual([
                            8, 8, 8, 8,
                        ]);
                        expect(up).toBeLessThan(-0.97);
                    }
                } finally {
                    oracle.close();
                    batch.dispose();
                }
            },
            120,
        );
    }
}
