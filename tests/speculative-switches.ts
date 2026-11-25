import type { Decision, StepOracle, StepResult, StepState } from "box3d-oracle/bin/step.ts";

const occurrence = (d: Decision) => `${d.kind}:${d.id}:${d.substep}:${d.stage}:${d.point}`;
const side = (d: Decision) => d.quantity > d.threshold;

function switchEvidence(result: StepResult, d: Decision) {
    const flagged = (flag: (typeof result.near)[number]) =>
        flag.kind === d.kind &&
        flag.id === d.id &&
        flag.quantity === d.quantity &&
        flag.bound === d.bound;
    if (result.illConditioned.some(flagged)) return "illConditioned" as const;
    if (result.near.some(flagged)) return "near" as const;
}

// Ant's one-ULP ensemble: perturb each nonzero body-state and joint warm-start float.
async function nudgedSteps(oracle: Pick<StepOracle, "step">, state: StepState) {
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
        const result = await oracle.step(input);
        replays.push({
            input,
            result,
            sides: new Map(result.decisions.map((d) => [occurrence(d), side(d)])),
        });
    }
    return replays;
}

function requireReplay(
    mismatch: string,
    sides: readonly ReadonlyMap<string, boolean>[],
    d: Decision,
    cuda: number,
) {
    if (!sides.some((replay) => replay.get(occurrence(d)) === cuda > 0))
        throw new Error(`${mismatch}; no one-ULP replay took CUDA's side`);
    return "nudged" as const;
}

export class SwitchReport {
    readonly branchMismatches = { illConditioned: 0, near: 0, nudged: 0 };
    firstBranchMismatch?: string;
    largestBranchMismatch?: { marginOverBound: number; detail: string };

    step(oracle: Pick<StepOracle, "step">, state: StepState) {
        let ensemble: ReturnType<typeof nudgedSteps> | undefined;
        const replays = () => (ensemble ??= nudgedSteps(oracle, state));
        const observed = new Map<string, boolean>();
        let mismatchCount = 0;
        return {
            check: async (result: StepResult, d: Decision, cuda: number, label: string) => {
                if (!Number.isFinite(cuda))
                    throw new Error(`${label}: nonfinite CUDA switch margin`);
                observed.set(occurrence(d), cuda > 0);
                if (side(d) === cuda > 0) return;
                mismatchCount++;
                const margin = d.quantity - d.threshold;
                const mismatch = `${label}: ${d.kind} ${d.id} point ${d.point}, CUDA ${cuda}, oracle margin ${margin}, bound ${d.bound}`;
                const evidence =
                    switchEvidence(result, d) ??
                    requireReplay(
                        mismatch,
                        (await replays()).map((r) => r.sides),
                        d,
                        cuda,
                    );
                this.branchMismatches[evidence]++;
                const detail = `${mismatch} (${evidence})`;
                this.firstBranchMismatch ??= detail;
                const marginOverBound = Math.abs(margin) / d.bound;
                if (
                    !this.largestBranchMismatch ||
                    marginOverBound > this.largestBranchMismatch.marginOverBound
                )
                    this.largestBranchMismatch = { marginOverBound, detail };
            },
            // Retain the existing continuous guards, using a replay that actually took CUDA's
            // branch at every observed occurrence rather than widening any bound.
            reference: async (nearest: StepResult, stop?: StepState["stop"]) => {
                if (!mismatchCount) return nearest;
                const replay = (await replays()).find(({ sides }) =>
                    [...observed].every(([key, expected]) => sides.get(key) === expected),
                );
                return replay
                    ? stop
                        ? oracle.step({ ...replay.input, stop })
                        : replay.result
                    : nearest;
            },
        };
    }
}
