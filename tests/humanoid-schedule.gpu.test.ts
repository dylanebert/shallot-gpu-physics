import { expect, test } from "bun:test";
import { TIMEOUT } from "@dylanebert/shallot/testing";
import { ACTION_COUNT } from "../src";
import { HUMANOID_BACKENDS } from "./humanoid-backend";
import {
    HUMANOID_REACHED,
    HUMANOID_STEPS,
    HUMANOID_WORLDS,
    HumanoidCoverage,
    humanoidActions,
} from "./humanoid-schedule";

// The step oracle holds the humanoid over this schedule in qualify-oracle; here, on the port alone,
// the schedule reaches what that hold must cover.
for (const backend of HUMANOID_BACKENDS) {
    const run = backend.skip ? test.skip : test;
    run(
        `${backend.name}: the humanoid's ${HUMANOID_STEPS}-step oracle schedule drives every joint past its limits, every pair kind into contact and the body onto the ground`,
        async () => {
            const batch = await backend.open(HUMANOID_WORLDS);
            const coverage = new HumanoidCoverage(HUMANOID_WORLDS);
            try {
                for (let step = 1; step <= HUMANOID_STEPS; step++) {
                    batch.setActions(
                        Float32Array.from(
                            { length: HUMANOID_WORLDS * ACTION_COUNT },
                            (_, i) =>
                                humanoidActions(step, Math.floor(i / ACTION_COUNT))[
                                    i % ACTION_COUNT
                                ],
                        ),
                    );
                    batch.step();
                    coverage.observe(await batch.rows());
                }
                console.log(
                    JSON.stringify({
                        adapter: batch.adapter,
                        steps: HUMANOID_STEPS,
                        ...coverage.summary(),
                    }),
                );
                expect(coverage.verdict()).toEqual(HUMANOID_REACHED);
            } finally {
                batch.dispose();
            }
        },
        Math.max(TIMEOUT.gpu, 120_000),
    );
}
