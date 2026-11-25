import { expect, test } from "bun:test";
import { SOLVER_STAGES, type SolverStage } from "box3d-oracle/bin/step.ts";
import { SHAPE_FLOATS } from "../src/contacts";
import { CudaOp3Batch, cudaAvailable } from "../src/cuda";
import { qmul, rotate } from "../src/humanoid-rows";
import { OP3_CONTACT_EXCLUDES, OP3_SUB_STEP_COUNT, op3Model, op3Rows } from "../src/op3-rows";
import { BODY_FLOATS, JOINT_FLOATS } from "../src/scene";
import { op3Scene } from "./op3-stage";
import { BOX3D_SHA, openStepOracle, portResult, portState } from "./step-oracle";

function tippedState(scale: number) {
    const q = [0, 0, Math.SQRT1_2, Math.SQRT1_2] as const;
    return op3Model(scale).map((b) => {
        const [x, y, z] = rotate(q, b.position);
        return [x, y + 0.15 * scale, z, 0, ...qmul(q, b.rotation), 0, 0, 0, 0, 0, 0, 0, 0];
    });
}

const distance = (a: ArrayLike<number>, b: readonly number[]) =>
    Math.hypot(...b.map((v, i) => v - a[i]));
for (const scale of [1, 1.83])
    test.skipIf(!cudaAvailable())(
        `OP3 ${scale}x tipped: native stages through landing and recovery`,
        async () => {
            const batch = new CudaOp3Batch(1, scale);
            const oracle = await openStepOracle(BOX3D_SHA, op3Scene(scale), undefined, {
                lanes: 0,
            });
            const rows = op3Rows(scale);
            const shapes = new Uint32Array(rows.shapes.buffer);
            let previous = oracle.initial;
            let landed = 0;
            try {
                batch.reset(new Uint32Array([1]), Float32Array.from(tippedState(scale).flat()));
                for (let step = 1; !landed || step <= landed + 240; step++) {
                    if (!landed && step > 240)
                        throw new Error("trunk did not land within one second");
                    batch.applyTargets();
                    const state = portState(rows, batch.rows(), 0, 0, previous);
                    for (const _ of OP3_CONTACT_EXCLUDES) state.joints.push([]);
                    batch.capture();
                    for (const substep of [0, OP3_SUB_STEP_COUNT - 1])
                        for (const stage of Object.keys(SOLVER_STAGES) as SolverStage[]) {
                            batch.restore();
                            const stop = { substep, stage };
                            batch.step(stop);
                            const ref = (await oracle.step({ ...state, stop })).stage!;
                            const snapshots = batch.rows();
                            const body = new Float32Array(snapshots.bodies.buffer);
                            const joint = new Float32Array(snapshots.joints.buffer);
                            const at = `${step}/${substep}/${stage}`;
                            if (scale === 1 && step === 1 && substep === 0 && stage === "warm") {
                                // Native b3SolveRevoluteJoint entry, color 0, joint 11. Fusing
                                // products in frame preparation made exact zeros nonzero and
                                // moved the B anchor before either constraint was solved.
                                const o = 11 * JOINT_FLOATS;
                                expect(
                                    [22, 23, 26, 27, 33, 34].map((lane) => joint[o + lane]),
                                ).toEqual([0, 0, 0, 0, 0.02799753099679947, -0.02150999754667282]);
                            }
                            for (const [i, b] of ref.bodies.entries())
                                if (b)
                                    for (const [lane, want, bound] of [
                                        [
                                            8,
                                            b.linearVelocity,
                                            1e-2 * Math.max(240, Math.hypot(...b.linearVelocity)),
                                        ],
                                        [
                                            12,
                                            b.angularVelocity,
                                            1e-2 * Math.max(240, Math.hypot(...b.angularVelocity)),
                                        ],
                                        [16, b.deltaPosition, 1e-3],
                                        [20, b.deltaRotation, 5e-4],
                                    ] as const)
                                        expect(
                                            distance(body.subarray(i * BODY_FLOATS + lane), want),
                                            `${at} body ${i} lane ${lane}`,
                                        ).toBeLessThan(bound);
                            for (const [i, want] of ref.joints
                                .slice(0, rows.jointCount)
                                .entries()) {
                                const actual = [40, 41, 42, 44, 45, 64, 68, 72, 73].map(
                                    (lane) => joint[i * JOINT_FLOATS + lane],
                                );
                                if (
                                    scale === 1 &&
                                    step === 1 &&
                                    substep === 0 &&
                                    stage === "solve" &&
                                    snapshots.joints[i * JOINT_FLOATS + 3] === 0
                                ) {
                                    // Count ULPs away from cancellation; bound absolute error near zero.
                                    want.forEach((v, lane) => {
                                        const bound =
                                            Math.abs(v) < 1e-14
                                                ? 2e-18
                                                : 8 *
                                                  2 ** (Math.floor(Math.log2(Math.abs(v))) - 23);
                                        expect(
                                            Math.abs(actual[lane] - v),
                                            `${at} color 0 joint ${i} impulse ${lane}`,
                                        ).toBeLessThanOrEqual(bound);
                                    });
                                }
                                expect(
                                    distance(actual, want) / Math.max(1, Math.hypot(...want)),
                                    `${at} joint ${i}`,
                                ).toBeLessThan(1e-2);
                            }
                        }
                    batch.restore();
                    batch.stepPhysics();
                    previous = await oracle.step(state);
                    const result = portResult(rows, batch.rows(), 0).result;
                    const contacts = (r: typeof result) =>
                        r.contacts.map((c) => [
                            c.id,
                            c.shapeA,
                            c.shapeB,
                            c.color,
                            c.overflowIndex,
                            c.touching,
                            c.manifold?.points.map((p) => p.featureId) ?? [],
                        ]);
                    expect(contacts(result), `step ${step}`).toEqual(contacts(previous));
                    for (const [i, a] of result.bodies.entries()) {
                        const b = previous.bodies[i];
                        const sign =
                            a.rotation.reduce((sum, v, j) => sum + v * b.rotation[j], 0) < 0
                                ? -1
                                : 1;
                        expect(distance(a.center, b.center), `step ${step} body ${i}`).toBeLessThan(
                            1e-3,
                        );
                        expect(
                            2 *
                                distance(
                                    a.rotation,
                                    b.rotation.map((v) => v * sign),
                                ),
                            `step ${step} body ${i}`,
                        ).toBeLessThan(1e-3);
                    }
                    if (
                        !landed &&
                        previous.contacts.some(
                            (c) =>
                                c.shapeA === 0 &&
                                shapes[c.shapeB * SHAPE_FLOATS] === 1 &&
                                c.manifold?.points.some((p) => p.totalNormalImpulse > 0),
                        )
                    )
                        landed = step;
                }
                console.log(
                    JSON.stringify({
                        scene: `OP3 ${scale}x tipped`,
                        landed,
                        heldThrough: landed + 240,
                    }),
                );
            } finally {
                batch.dispose();
                await oracle.close();
            }
        },
        120_000,
    );
