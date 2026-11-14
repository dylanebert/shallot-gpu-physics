import { expect, test } from "bun:test";
import { entityOf, nextState, type Spread, type StepScene } from "box3d-oracle/bin/step.ts";
import { BOX3D_SHA, compareResults, openStepOracle } from "./step-oracle";
import { score } from "./step-oracle-world";

const scene: StepScene = {
    world: { gravity: [0, 0, 0], timeStep: 1 / 60, subStepCount: 4 },
    bodies: [{ type: "dynamic", position: [0, 0, 0], rotation: [0, 0, 0, 1] }],
    shapes: [{ body: 0, kind: "sphere", center: [0, 0, 0], radius: 0.1 }],
    joints: [],
};
const meta = { dynamic: [true], jointKinds: [], dynamicContacts: true };
const bounds = { values: new Map(), vectors: new Map() };
const spread = (result: Spread["result"], unstable: Spread["unstable"] = []): Spread => ({
    result,
    unstable,
    kept: bounds,
    all: () => bounds,
    runsKept: 299,
    discreteChanges: 0,
    unmatched: 0,
});

test("an ambiguous fat-AABB may take either side; a clearly decided escape still scores", async () => {
    const lane = await openStepOracle(BOX3D_SHA, scene);
    try {
        const state = nextState(lane.initial);
        const first = await lane.step(state);
        state.fatAabbs[0].upper[0] += first.decisions.find((d) => d.kind === "fat-aabb")!.quantity;
        const direct = await lane.step(state);
        const decision = direct.decisions.find((d) => d.kind === "fat-aabb")!;
        expect(decision.quantity).toBe(0);
        const unstable = {
            kind: decision.kind,
            id: 0,
            margin: 0,
            bound: 0,
            spread: 0,
            window: 0,
            otherSideRuns: 0,
        };
        const other = await lane.step({ ...state, flip: [entityOf(unstable)] });
        const judged = await score(
            (result, errors, tolerance, derived) =>
                compareResults(meta, other, result, errors, tolerance, derived),
            { first: spread(direct, [unstable]), flipped: async () => spread(other) },
            5,
        );
        expect(typeof judged).toBe("object");
        if (typeof judged === "string") throw Error(judged);
        expect(judged.exceed).toBe(0);
        expect(judged.flipped).toBe(true);

        // No blanket AABB exemption: retaining the old box for a clear escape is wrong.
        state.fatAabbs[0].upper[0] -= 0.01;
        const escaped = await lane.step(state);
        const wrong = { ...escaped, fatAabbs: structuredClone(state.fatAabbs) };
        const decided = await score(
            (result, errors, tolerance, derived) =>
                compareResults(meta, wrong, result, errors, tolerance, derived),
            {
                first: spread(escaped),
                flipped: async () => {
                    throw Error("decided escape must not flip");
                },
            },
            5,
        );
        expect(typeof decided).toBe("object");
        if (typeof decided === "string") throw Error(decided);
        expect(decided.exceed).toBeGreaterThan(0);
        expect(decided.errors["fat AABB"]).toBeGreaterThan(1);
    } finally {
        lane.close();
    }
}, 120_000);
