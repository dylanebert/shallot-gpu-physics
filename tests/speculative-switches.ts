import type { Decision, StepOracle, StepResult, StepState } from "box3d-oracle/bin/step.ts";

export const occurrence = (d: Decision) => `${d.kind}:${d.id}:${d.substep}:${d.stage}:${d.point}`;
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
export async function nudgedSteps(oracle: Pick<StepOracle, "step">, state: StepState) {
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
    const inputs = Array.from({ length: 128 }, () => {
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
        return input;
    });
    return Promise.all(
        inputs.map(async (input) => {
            const result = await oracle.step(input);
            return {
                input,
                result,
                sides: new Map(result.decisions.map((d) => [occurrence(d), side(d)])),
            };
        }),
    );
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
        const snapshots = new Map<
            string,
            { stop: NonNullable<StepState["stop"]>; result: StepResult }
        >();
        const snapshot = (input: StepState, stop: NonNullable<StepState["stop"]>) =>
            oracle.step({ ...input, stop });
        return {
            check: async (
                result: StepResult,
                d: Decision,
                cuda: number,
                label: string,
                stop?: StepState["stop"],
            ) => {
                if (stop) snapshots.set(`${stop.substep}/${stop.stage}`, { stop, result });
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
                        stop?.stage === "relax"
                            ? await Promise.all(
                                  (await replays()).map(
                                      async (r) =>
                                          new Map(
                                              (await snapshot(r.input, stop)).decisions.map((d) => [
                                                  occurrence(d),
                                                  side(d),
                                              ]),
                                          ),
                                  ),
                              )
                            : (await replays()).map((r) => r.sides),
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
                const discrete = (result: StepResult) =>
                    JSON.stringify([
                        result.joints.map((j) => j.color),
                        result.contacts.map((c) => [
                            c.id,
                            c.shapeA,
                            c.shapeB,
                            c.touching,
                            c.color,
                            c.overflowIndex,
                            c.manifold?.points.map((p) => p.featureId),
                        ]),
                    ]);
                const nominal = stop ? await oracle.step(state) : nearest;
                const matches = (base: StepResult, candidate: StepResult) => {
                    const expected = new Map(
                        base.decisions.map((d) => [
                            occurrence(d),
                            observed.get(occurrence(d)) ?? side(d),
                        ]),
                    );
                    const actual = new Map(
                        candidate.decisions.map((d) => [occurrence(d), side(d)]),
                    );
                    return (
                        actual.size === expected.size &&
                        discrete(candidate) === discrete(base) &&
                        [...expected].every(([key, value]) => actual.get(key) === value)
                    );
                };
                candidate: for (const replay of await replays()) {
                    if (!matches(nominal, replay.result)) continue;
                    let current: StepResult | undefined;
                    for (const { stop: at, result } of snapshots.values()) {
                        if (
                            at.stage !== "relax" &&
                            (at.substep !== stop?.substep || at.stage !== stop.stage)
                        )
                            continue;
                        const actual = await snapshot(replay.input, at);
                        if (!matches(result, actual)) continue candidate;
                        if (at.substep === stop?.substep && at.stage === stop.stage)
                            current = actual;
                    }
                    return stop ? (current ?? snapshot(replay.input, stop)) : replay.result;
                }
                throw new Error(
                    "No CUDA-side replay preserved nominal contact structure and other decisions",
                );
            },
        };
    }
}
