import { nextState, type StepOracle, type StepResult } from "box3d-oracle/bin/step.ts";
import type { CudaHumanoidBatch, CudaOp3Batch } from "../src/cuda";
import type { SceneRows } from "../src/scene";
import { nudgedSteps, occurrence, SwitchReport } from "./speculative-switches";
import { portResult, portState } from "./step-oracle";
import { switchOperands } from "./switch-operands";

function structure(result: StepResult) {
    return result.contacts
        .map((c) => [
            c.id,
            c.shapeA,
            c.shapeB,
            c.touching,
            c.overflowIndex ?? -1,
            c.manifold?.points.map((p) => p.featureId).sort((a, b) => a - b) ?? [],
        ])
        .sort((a, b) => Number(a[0]) - Number(b[0]));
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
        const judgePose = (reference: StepResult) => {
            for (let i = 1; i < reference.bodies.length; i++) {
                const a = port.bodies[i],
                    b = reference.bodies[i];
                const position = Math.hypot(...a.center.map((v, j) => v - b.center[j]));
                const sign =
                    a.rotation.reduce((sum, v, j) => sum + v * b.rotation[j], 0) < 0 ? -1 : 1;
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
        };
        for (let substep = 0; substep < substeps; substep++) {
            for (const stage of ["solve", "relax"] as const) {
                const stop = { substep, stage };
                batch.restore();
                batch.step(stop);
                const snapshot = batch.rows(1, world);
                const native = await oracle.step({ ...input, stop });
                for (const { d, margin } of switchOperands(
                    rows,
                    snapshot,
                    native,
                    stop,
                    `${step}/${substep}/${stage}`,
                )) {
                    if (margin > 0 === d.quantity > d.threshold) continue;
                    const switches = new SwitchReport();
                    await switches
                        .step(oracle, input)
                        .check(native, d, margin, `${step}/${substep}/${stage}`, stop);
                    const candidates = await nudgedSteps(oracle, input);
                    for (const replay of candidates) {
                        const candidateSide =
                            stage === "relax"
                                ? (await oracle.step({ ...replay.input, stop })).decisions.find(
                                      (candidate) => occurrence(candidate) === occurrence(d),
                                  )
                                : undefined;
                        const replaySide =
                            stage === "relax"
                                ? candidateSide && candidateSide.quantity > candidateSide.threshold
                                : replay.sides.get(occurrence(d));
                        if (replaySide !== margin > 0) continue;
                        if (
                            JSON.stringify(structure(replay.result)) !==
                            JSON.stringify(structure(result))
                        )
                            continue;
                        try {
                            judgePose(replay.result);
                        } catch {
                            continue;
                        }
                        return { divergence: switches.firstBranchMismatch, result: replay.result };
                    }
                    if (stage === "relax" && d.kind === "separation") {
                        const forced = await oracle.step({
                            ...input,
                            forceRelaxSeparation: {
                                id: d.id,
                                substep: d.substep,
                                point: d.point,
                                margin,
                            },
                        });
                        if (
                            forced.decisions.some(
                                (candidate) =>
                                    occurrence(candidate) === occurrence(d) &&
                                    candidate.quantity === margin,
                            ) &&
                            JSON.stringify(structure(forced)) === JSON.stringify(structure(result))
                        ) {
                            judgePose(forced);
                            return { divergence: switches.firstBranchMismatch, result: forced };
                        }
                    }
                    throw new Error(
                        `${switches.firstBranchMismatch}; no CUDA-side replay reproduced the frame`,
                    );
                }
            }
        }
        judgePose(result);
        return { result, divergence: undefined };
    } finally {
        batch.restore();
    }
}
