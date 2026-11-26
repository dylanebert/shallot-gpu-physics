import { expect, test } from "bun:test";
import { nextState, OVERFLOW_COLOR, type StepResult } from "box3d-oracle/bin/step.ts";
import { CudaPositionBatch, cudaAvailable } from "../src/cuda";
import { GO1_HOME, GO1_KP, go1Joints, go1Model, go1Rows } from "../src/go1-rows";
import { go1Target } from "./go1-schedule";
import { BOX3D_SHA, go1Scene, openStepOracle, portResult, portState } from "./step-oracle";

const order = (r: StepResult) =>
    r.contacts
        .filter((c) => c.color === OVERFLOW_COLOR)
        .sort((a, b) => a.overflowIndex! - b.overflowIndex!)
        .map((c) => c.id);

test.skipIf(!cudaAvailable())(
    "Go1 overflow replays in swap-remove order",
    async () => {
        // Keep the pinned contact lifecycle at the collision rate that produces it.
        const rows = { ...go1Rows(), stepsPerFrame: 1 };
        const model = go1Model();
        const batch = new CudaPositionBatch(1, rows, go1Joints(model), GO1_HOME, (i) => ({
            ...model[i].hinge!,
            midpoint: model[i].midpoint,
            kp: GO1_KP,
        }));
        const scene = go1Scene();
        scene.world.timeStep = 1 / 60;
        const oracle = await openStepOracle(BOX3D_SHA, scene, undefined, { lanes: 0 });
        try {
            let previous = oracle.initial;
            // Native Box3D on the offset trajectory. At 148, swap-removal moves
            // 27 and 126 ahead of surviving contact 159.
            const first = 143;
            const expected = [
                [],
                [60, 94],
                [60, 94, 166, 176, 179],
                [60, 94, 166, 176, 179, 24, 27, 33, 183],
                [60, 94, 166, 176, 159, 24, 27, 126],
                [60, 94, 27, 126, 159],
            ];
            for (let step = 0; step < first + expected.length; step++) {
                // Keep two entries alive across the swap-removal.
                batch.setTargets(
                    Float32Array.from(
                        { length: 12 },
                        (_, i) =>
                            go1Target(step, i) +
                            0.001 * Math.sin(i * 12.9898 + Math.floor(step / 40) * 0.713 + 1),
                    ),
                );
                batch.applyTargets();
                const input =
                    step >= first ? portState(rows, batch.rows(), 0, 0, previous) : undefined;
                batch.step();
                if (!input) continue;
                previous = await oracle.step(input);
                const port = portResult(rows, batch.rows(), 0).result;
                expect(order(previous), `Box3D frame ${step}`).toEqual(expected[step - first]);
                expect(order(port), `CUDA frame ${step}`).toEqual(order(previous));
                // Replay the output-to-input path, too: it must retain the oracle's local indices.
                expect(
                    nextState(previous)
                        .contacts.filter((c) => c.color === OVERFLOW_COLOR)
                        .map((c) => c.overflowIndex),
                ).toEqual(
                    previous.contacts
                        .filter((c) => c.color === OVERFLOW_COLOR)
                        .map((c) => c.overflowIndex),
                );
                for (const [i, b] of port.bodies.entries()) {
                    const ref = previous.bodies[i];
                    expect(Math.hypot(...b.center.map((x, k) => x - ref.center[k]))).toBeLessThan(
                        1e-3,
                    );
                    const sign =
                        b.rotation.reduce((sum, x, k) => sum + x * ref.rotation[k], 0) < 0 ? -1 : 1;
                    expect(
                        2 * Math.hypot(...b.rotation.map((x, k) => x - sign * ref.rotation[k])),
                    ).toBeLessThan(1e-3);
                }
            }
        } finally {
            oracle.close();
            batch.dispose();
        }
    },
    30_000,
);
