import { expect, test } from "bun:test";
import { TIMEOUT } from "@dylanebert/shallot/testing";
import { openGpuApp } from "@dylanebert/shallot/testing/gpu";
import { ACTION_COUNT, HumanoidBatch } from "../src";
import {
    HUMANOID_REACHED,
    HUMANOID_STEPS,
    HUMANOID_WORLDS,
    HumanoidCoverage,
    humanoidActions,
} from "./humanoid-schedule";

// The step oracle holds the humanoid over this schedule in qualify-oracle; here, on the port alone,
// the schedule reaches what that hold must cover.
test(
    `the humanoid's ${HUMANOID_STEPS}-step oracle schedule drives every joint past its limits, every pair kind into contact and the body onto the ground`,
    async () => {
        const app = await openGpuApp({ defaults: false, plugins: [{ name: "schedule", gpu: {} }] });
        const gpu = app.world.gpu.device;
        const batch = new HumanoidBatch(gpu, HUMANOID_WORLDS);
        const coverage = new HumanoidCoverage(HUMANOID_WORLDS);
        try {
            for (let step = 1; step <= HUMANOID_STEPS; step++) {
                gpu.queue.writeBuffer(
                    batch.actions,
                    0,
                    Float32Array.from(
                        { length: HUMANOID_WORLDS * ACTION_COUNT },
                        (_, i) =>
                            humanoidActions(step, Math.floor(i / ACTION_COUNT))[i % ACTION_COUNT],
                    ),
                );
                batch.step();
                coverage.observe(await batch.rows());
            }
            console.log(JSON.stringify({ steps: HUMANOID_STEPS, ...coverage.summary() }));
            expect(coverage.verdict()).toEqual(HUMANOID_REACHED);
        } finally {
            batch.dispose();
            app.dispose();
        }
    },
    Math.max(TIMEOUT.gpu, 120_000),
);
