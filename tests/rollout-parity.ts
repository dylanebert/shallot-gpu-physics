import { nextState, type StepOracle, type StepResult } from "box3d-oracle/bin/step.ts";
import { CONTACT_FLOATS } from "../src/contacts";
import type { CudaHumanoidBatch, CudaOp3Batch } from "../src/cuda";
import { JOINT_FLOATS, type SceneRows } from "../src/scene";
import { SwitchReport } from "./speculative-switches";
import { portFeatureId, portResult, portState } from "./step-oracle";

function structure(result: StepResult) {
    return result.contacts
        .map((c) => [
            c.shapeA,
            c.shapeB,
            c.touching,
            c.overflowIndex ?? -1,
            c.manifold?.points.map((p) => p.featureId).sort((a, b) => a - b) ?? [],
        ])
        .sort((a, b) => Number(a[0]) - Number(b[0]) || Number(a[1]) - Number(b[1]));
}

/** Call after applying the scheduled controls, before the completed CUDA step. */
export async function rolloutStep(
    batch: CudaHumanoidBatch | CudaOp3Batch,
    rows: SceneRows,
    oracle: StepOracle,
    previous: StepResult | undefined,
    world: number,
    step: number,
    substeps: number,
    filterJoints: number,
    rotationBound: number,
) {
    const state = portState(rows, batch.rows(1, world), 0, 0, oracle.initial);
    for (let i = 0; i < filterJoints; i++) state.joints.push([]);
    const input = previous
        ? nextState(
              previous,
              state.bodies.map(({ force, torque }) => ({ force, torque })),
          )
        : state;
    batch.capture();
    try {
        batch.step();
        const result = await oracle.step(input);
        const port = portResult(rows, batch.rows(1, world), 0).result;
        // Pair, touching, manifold feature and overflow decisions precede the solver.
        const actual = structure(port).map((row) => JSON.stringify(row));
        const expected = structure(result).map((row) => JSON.stringify(row));
        const only = (a: string[], b: string[]) => a.filter((row) => !b.includes(row));
        if (actual.join() !== expected.join())
            throw new Error(
                `world ${world}, step ${step}: first divergence is contact structure; CUDA ${only(actual, expected)}; native ${only(expected, actual)}`,
            );
        for (let substep = 0; substep < substeps; substep++) {
            for (const stage of ["solve", "relax"] as const) {
                const stop = { substep, stage };
                batch.restore();
                batch.step(stop);
                const snapshot = batch.rows(1, world);
                const native = await oracle.step({ ...input, stop });
                const words = snapshot.contacts;
                const floats = new Float32Array(words.buffer, words.byteOffset, words.length);
                const joints = new Float32Array(
                    snapshot.joints.buffer,
                    snapshot.joints.byteOffset,
                    snapshot.joints.length,
                );
                const margins = new Map<string, number>();
                for (let o = 0; o < words.length; o += CONTACT_FLOATS) {
                    if (!(words[o + 6] & 2) || words[o + 2] === 23) continue;
                    for (let p = o + 52; p < o + 52 + 16 * words[o + 3]; p += 16) {
                        const feature = portFeatureId(
                            rows,
                            words[o + 4],
                            words[o + 5],
                            floats[p + 13],
                        );
                        margins.set(`${words[o + 7]}:${feature}`, floats[p + 15]);
                    }
                }
                for (const d of native.decisions) {
                    if (d.substep !== substep + 1 || d.stage !== (stage === "solve" ? 1 : 2))
                        continue;
                    const margin =
                        d.kind === "separation"
                            ? margins.get(`${d.id}:${d.point}`)
                            : stage === "solve" && d.kind === "revolute-lower"
                              ? joints[d.id * JOINT_FLOATS + 74]
                              : stage === "solve" && d.kind === "revolute-upper"
                                ? joints[d.id * JOINT_FLOATS + 75]
                                : undefined;
                    if (margin === undefined || margin > 0 === d.quantity > d.threshold) continue;
                    const switches = new SwitchReport();
                    await switches
                        .step(oracle, { ...state, stop })
                        .check(native, d, margin, `${step}/${substep}/${stage}`);
                    return { divergence: switches.firstBranchMismatch, result: native };
                }
            }
        }
        for (let i = 1; i < result.bodies.length; i++) {
            const a = port.bodies[i],
                b = result.bodies[i];
            const position = Math.hypot(...a.center.map((v, j) => v - b.center[j]));
            const sign = a.rotation.reduce((sum, v, j) => sum + v * b.rotation[j], 0) < 0 ? -1 : 1;
            const rotation =
                4 *
                Math.atan2(
                    Math.hypot(...a.rotation.map((v, j) => v - sign * b.rotation[j])),
                    Math.hypot(...a.rotation.map((v, j) => v + sign * b.rotation[j])),
                );
            if (!(position <= 1e-3 && rotation <= rotationBound))
                throw new Error(
                    `world ${world}, step ${step}, body ${i}: first divergence is pose (${position} m, ${rotation} rad)`,
                );
        }
        return { result, divergence: undefined };
    } finally {
        batch.restore();
    }
}
