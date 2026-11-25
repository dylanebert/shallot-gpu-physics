import { nextState, type StepOracle, type StepResult } from "box3d-oracle/bin/step.ts";
import type { CudaHumanoidBatch, CudaOp3Batch } from "../src/cuda";
import type { SceneRows } from "../src/scene";
import { occurrence, SwitchReport } from "./speculative-switches";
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
    batch: Pick<CudaHumanoidBatch | CudaOp3Batch, "capture" | "restore" | "rows" | "step">,
    rows: SceneRows,
    oracle: StepOracle,
    previous: StepResult | undefined,
    world: number,
    step: number,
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
        // The adapter runs the entire step; a relax stop enables its relax decision inventory.
        const trace = { substep: 0, stage: "relax" as const };
        const result = await oracle.step({ ...input, stop: trace });
        const shared = previous ? await oracle.step({ ...state, stop: trace }) : result;
        const port = portResult(rows, batch.rows(1, world), 0).result;
        // Pair, touching, manifold feature and overflow decisions precede the solver.
        const actual = structure(port).map((row) => JSON.stringify(row));
        const only = (a: string[], b: string[]) => a.filter((row) => !b.includes(row));
        for (const [reference, label] of [
            [shared, "shared-input writeback"],
            [result, "contact structure"],
        ] as const) {
            const expected = structure(reference).map((row) => JSON.stringify(row));
            if (actual.join() !== expected.join())
                throw new Error(
                    `world ${world}, step ${step}: ${label}; CUDA ${only(actual, expected)}; native ${only(expected, actual)}`,
                );
        }
        const judgePose = (reference: StepResult, label: string) => {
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
                        `world ${world}, step ${step}, body ${i}: ${label} pose (${position} m, ${rotation} rad)`,
                    );
            }
        };
        judgePose(shared, "shared-input writeback");
        // The adapter's decision stream is not emitted in substep order.
        const ordered = (reference: StepResult) =>
            reference.decisions.toSorted((a, b) => a.substep - b.substep || a.stage - b.stage);
        const nominalDecisions = ordered(result),
            sharedDecisions = ordered(shared);
        for (let i = 0; i < Math.max(nominalDecisions.length, sharedDecisions.length); i++) {
            const d = nominalDecisions[i],
                other = sharedDecisions[i];
            const label = `world ${world}, step ${step}`;
            if (!d || !other || occurrence(d) !== occurrence(other))
                throw new Error(
                    `${label}: missing or reordered decision operand at ${i}: ${d && occurrence(d)} / ${other && occurrence(other)}`,
                );
            if (![d.quantity, d.threshold, other.quantity, other.threshold].every(Number.isFinite))
                throw new Error(`${label}: nonfinite decision operand ${occurrence(d)}`);
            if (d.quantity > d.threshold === other.quantity > other.threshold) continue;
            if (
                d.kind !== "separation" &&
                d.kind !== "revolute-lower" &&
                d.kind !== "revolute-upper"
            )
                throw new Error(
                    `${label}: first divergence is not a speculative switch: ${occurrence(d)}`,
                );
            if (d.stage !== 1 && d.stage !== 2)
                throw new Error(`${label}: no stage capture for ${occurrence(d)}`);
            const stop = {
                substep: d.substep - 1,
                stage: d.stage === 1 ? ("solve" as const) : ("relax" as const),
            };
            batch.restore();
            batch.step(stop);
            const snapshot = batch.rows(1, world);
            const operand = switchOperands(rows, snapshot, shared, stop, label).find(
                ({ d: candidate }) => occurrence(candidate) === occurrence(d),
            );
            if (!operand || operand.margin > 0 !== other.quantity > other.threshold)
                throw new Error(`${label}: missing or disagreeing CUDA operand ${occurrence(d)}`);
            const switches = new SwitchReport();
            await switches
                .step(oracle, input)
                .check(
                    result,
                    d,
                    other.quantity - other.threshold,
                    `${label}, ${stop.substep}/${stop.stage}`,
                    stop,
                );
            return { result, divergence: switches.firstBranchMismatch };
        }
        judgePose(result, "first divergence is");
        return { result, divergence: undefined };
    } finally {
        batch.restore();
    }
}
