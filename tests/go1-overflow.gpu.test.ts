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
            // Native Box3D on the offset trajectory after the speculative-bias fix.
            // At 128, swap-removal moves 194 ahead of 113/146/175.
            const first = 125;
            const expected = [
                [],
                [],
                [107, 113, 146, 175, 194],
                [194, 113, 146, 175, 170, 180],
                [194, 113, 146, 175],
                [194, 113, 146, 107],
                [194, 107, 146],
                [194, 107, 146],
                [146],
                [146],
                [146],
                [146],
                [146],
                [146, 167, 184, 194, 200],
                [146, 167, 184, 194, 200],
                [146, 167, 184, 194, 200],
                [146, 167, 184, 194, 200],
                [200, 167, 184, 194],
                [200, 167, 184],
                [200, 167, 184],
                [200, 167, 184],
                [200, 184],
                [200, 184],
                [200, 184],
                [200],
                [200],
                [200],
                [200],
                [],
            ];
            for (let step = 0; step < first + expected.length; step++) {
                // Keep two entries alive across the swap-removal.
                batch.setTargets(
                    Float32Array.from(
                        { length: 12 },
                        (_, i) =>
                            go1Target(step, i) +
                            0.0022 * Math.sin(i * 12.9898 + Math.floor(step / 40) * 0.713),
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
