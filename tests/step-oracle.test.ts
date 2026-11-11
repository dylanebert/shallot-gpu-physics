import { expect, test } from "bun:test";
import { nextState, type StepScene } from "box3d-oracle/bin/step.ts";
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
        } finally {
            oracle.close();
        }
    }, 600_000);
}
