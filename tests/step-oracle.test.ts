import { expect, test } from "bun:test";
import { entityOf, nextState, type StepScene } from "box3d-oracle/bin/step.ts";
import {
    BOX3D_SHA,
    cartpoleScene,
    humanoidScene,
    openStepOracle,
    ragdollScene,
} from "./step-oracle";

// The oracle's load is complete for each scene the port is held on: chaining upstream steps from
// loaded states reproduces upstream's uninterrupted rollout bit for bit, contacts and caches included.
for (const [name, scene, steps] of [
    ["cartpole", cartpoleScene(), 600],
    ["ragdoll", ragdollScene(), 180],
    ["humanoid", humanoidScene(), 300],
] as [string, StepScene, number][]) {
    test(`${name}: ${steps} loaded steps equal an uninterrupted upstream rollout`, async () => {
        const oracle = await openStepOracle(BOX3D_SHA, scene);
        try {
            const native = await oracle.rollout(steps);
            let state = nextState(oracle.initial);
            for (let step = 0; step < steps; step++) {
                const result = await oracle.step(state);
                if (JSON.stringify(result) !== JSON.stringify(native[step]))
                    expect({ step, result }).toEqual({ step, result: native[step] });
                state = nextState(result);
            }
            if (name !== "cartpole")
                expect(native.at(-1)!.contacts.some((c) => c.touching && c.shapeA === 0)).toBe(
                    true,
                );
            // Sentinel: each joint limit reported ill-conditioned changes upstream's step when flipped.
            for (const kind of ["revolute-lower", "twist-lower"]) {
                const step = native.findIndex(
                    (r, k) => k > 0 && r.illConditioned.some((d) => d.kind === kind),
                );
                if (step < 0) continue;
                const decision = native[step].illConditioned.find((d) => d.kind === kind)!;
                const flipped = await oracle.step({
                    ...nextState(native[step - 1]),
                    flip: [entityOf(decision)],
                });
                const changed =
                    JSON.stringify(flipped.bodies) !== JSON.stringify(native[step].bodies);
                expect({ kind, changed }).toEqual({ kind, changed: true });
            }
        } finally {
            oracle.close();
        }
    }, 600_000);
}
