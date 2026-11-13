import { expect, test } from "bun:test";
import type { StepOracle, StepResult, StepScene, StepState } from "box3d-oracle/bin/step.ts";
import { NativeReuse, RunReuse } from "./step-oracle-runs";

const scene: StepScene = {
    world: { gravity: [0, -10, 0], timeStep: 1 / 60, subStepCount: 4 },
    bodies: [],
    shapes: [],
    joints: [],
};
const state: StepState = {
    bodies: [],
    joints: [],
    fatAabbs: [],
    contacts: [],
    pool: { next: 0, free: [] },
};

test("identical seeded inputs share a run promise, not different purposes, counts or states", async () => {
    let calls = 0;
    const oracle = {
        identity: "one implementation and scene",
        async independentRuns() {
            calls++;
            return [];
        },
    } satisfies Pick<StepOracle, "identity" | "independentRuns">;
    const cache = new RunReuse();
    const a = cache.wrap(oracle, scene);
    const b = cache.wrap(oracle, scene);
    expect(await Promise.all([a(state, 947), b(structuredClone(state), 947)])).toEqual([[], []]);
    expect(calls).toBe(1);
    await a(state, 947, "other-purpose");
    await a(state, 948);
    await a({ ...state, pool: { next: 1, free: [] } }, 947);
    expect(calls).toBe(4);
    await cache.wrap({ ...oracle, identity: "another implementation" }, scene)(state, 947);
    expect(calls).toBe(5);
});

test("run reuse is bounded per identity and checks identity even on a hit", async () => {
    let calls = 0;
    let changed = false;
    const oracle = {
        get identity() {
            if (changed) throw new Error("implementation changed");
            return "one implementation and scene";
        },
        async independentRuns() {
            calls++;
            return [];
        },
    } satisfies Pick<StepOracle, "identity" | "independentRuns">;
    const run = new RunReuse(2).wrap(oracle, scene);
    await run(state, 1);
    await run(state, 2);
    await run(state, 1);
    await run(state, 3);
    await run(state, 2);
    expect(calls).toBe(4);
    changed = true;
    expect(() => run(state, 2)).toThrow("implementation changed");
});

test("native steps reuse exact input across lane instances, not different states or identities", async () => {
    let calls = 0;
    const result = {} as StepResult;
    const oracle = {
        identity: "one implementation and scene",
        async step() {
            calls++;
            return result;
        },
    };
    const reuse = new NativeReuse();
    const a = reuse.wrap(oracle, scene);
    const b = reuse.wrap({ ...oracle }, scene);
    expect(await a(state)).toBe(result);
    expect(await b(structuredClone(state))).toBe(result);
    expect(calls).toBe(1);
    await b({ ...state, pool: { next: 1, free: [] } });
    await reuse.wrap({ ...oracle, identity: "other" }, scene)(state);
    expect(calls).toBe(3);
});

test("a rejected run is retried rather than retained", async () => {
    let calls = 0;
    const run = new RunReuse().wrap(
        {
            identity: "one implementation and scene",
            async independentRuns() {
                if (++calls === 1) throw new Error("failed run");
                return [];
            },
        },
        scene,
    );
    await expect(run(state, 1)).rejects.toThrow("failed run");
    expect(await run(state, 1)).toEqual([]);
    expect(calls).toBe(2);
});
