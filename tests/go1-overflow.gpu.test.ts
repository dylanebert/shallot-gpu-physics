import { expect, test } from "bun:test";
import { nextState, OVERFLOW_COLOR, type StepResult } from "box3d-oracle/bin/step.ts";
import { CudaGo1Batch, cudaAvailable } from "../src/cuda";
import { go1Rows } from "../src/go1-rows";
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
        const batch = new CudaGo1Batch(1);
        const rows = go1Rows();
        const oracle = await openStepOracle(BOX3D_SHA, go1Scene(), undefined, { lanes: 0 });
        try {
            let previous = oracle.initial;
            // Box3D on the corrected, offset-target trajectory (shared step inputs):
            // removing 172 moves 176 ahead of 173, so stable removal would fail.
            const expected = new Map([
                [126, []],
                [127, [172, 173, 176]],
                [128, [176, 173]],
                [129, []],
            ]);
            for (let step = 0; step <= 129; step++) {
                // Keep two entries alive across the swap-removal.
                batch.setTargets(
                    Float32Array.from(
                        { length: 12 },
                        (_, i) =>
                            go1Target(step, i) +
                            0.002 * Math.sin(i * 12.9898 + Math.floor(step / 40) * 0.713),
                    ),
                );
                batch.applyTargets();
                const input =
                    step >= 126 ? portState(rows, batch.rows(), 0, 0, previous) : undefined;
                batch.step();
                if (!input) continue;
                previous = await oracle.step(input);
                const port = portResult(rows, batch.rows(), 0).result;
                expect(order(previous), `Box3D frame ${step}`).toEqual(expected.get(step)!);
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
