import { expect, test } from "bun:test";
import type { Decision, StepResult, StepState } from "box3d-oracle/bin/step.ts";
import { SwitchReport } from "./speculative-switches";

const decision: Decision = {
    kind: "separation",
    id: 4,
    substep: 2,
    stage: 1,
    point: 7,
    quantity: 1,
    threshold: 0,
    bound: 1e-6,
};
const state: StepState = {
    bodies: [],
    joints: [[1]],
    fatAabbs: [],
    pool: { next: 0, free: [] },
    contacts: [],
};
const nearest: StepResult = {
    ...state,
    joints: [],
    illConditioned: [],
    near: [],
    decisions: [decision],
};

test("an unflagged switch is not exempt when 0/128 replays take CUDA's side", async () => {
    for (const matching of [0, 1]) {
        let runs = 0;
        const report = new SwitchReport();
        const switches = report.step(
            {
                step: async (input) => {
                    expect(Math.abs(input.joints[0][0] - 1)).toBeGreaterThan(0);
                    return {
                        ...nearest,
                        decisions: [
                            { ...decision, quantity: ++runs <= matching ? 0 : 1 },
                            { ...decision, substep: 1, quantity: 0 },
                        ],
                    };
                },
            },
            state,
        );
        const verdict = switches.check(nearest, decision, 0, "separation mismatch");
        if (matching) {
            await verdict;
            expect(report.branchMismatches.nudged).toBe(1);
        } else await expect(verdict).rejects.toThrow("no one-ULP replay took CUDA's side");
        expect(runs).toBe(128);
    }
});

test("a replay cannot justify a switch by changing another decision", async () => {
    const other = { ...decision, point: 8 };
    const nominal = { ...nearest, decisions: [decision, other] };
    const report = new SwitchReport();
    const switches = report.step(
        {
            step: async () => ({
                ...nominal,
                decisions: [
                    { ...decision, quantity: 0 },
                    { ...other, quantity: 0 },
                ],
            }),
        },
        state,
    );
    await switches.check(nominal, decision, 0, "target switch");
    await expect(switches.reference(nominal)).rejects.toThrow(
        "preserved nominal contact structure and other decisions",
    );
});
