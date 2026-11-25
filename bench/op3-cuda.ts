import { CudaOp3Batch } from "../src/cuda";
import { OP3_SUB_STEP_COUNT } from "../src/op3-rows";

// bun bench/op3-cuda.ts [worlds] [steps] [windowSteps]
// OP3 home targets on device at 60 Hz, physics only.
// Qualification on a shared host requires the external GPU lock and load gates.
const worlds = Number(process.argv[2] ?? 8192);
const steps = Number(process.argv[3] ?? 1000);
const windowSteps = Number(process.argv[4] ?? steps);
if (!Number.isSafeInteger(steps) || steps < 1) throw new Error("Invalid step count");
if (!Number.isSafeInteger(windowSteps) || windowSteps < 1 || windowSteps > steps)
    throw new Error("Invalid rollout window");

// Short windows are a separate contact-load diagnostic. Restore outside all timers.
function forEachRollout(batch: CudaOp3Batch, run: (length: number) => void) {
    for (let start = 0; start < steps; start += windowSteps) {
        batch.restore();
        batch.synchronize();
        run(Math.min(windowSteps, steps - start));
    }
}
const batch = new CudaOp3Batch(worlds);
try {
    batch.capture();
    for (let i = 0; i < 32; i++) {
        batch.step();
        batch.synchronize();
    }
    for (const depth of [1, windowSteps]) {
        let elapsed = 0;
        forEachRollout(batch, (length) => {
            for (let start = 0; start < length; start += depth) {
                const count = Math.min(depth, length - start);
                const before = performance.now();
                for (let i = 0; i < count; i++) batch.step();
                batch.synchronize();
                elapsed += performance.now() - before;
            }
        });
        const seconds = elapsed / 1000;
        console.log(
            JSON.stringify({
                worlds,
                steps,
                windowSteps,
                depth,
                seconds,
                msPerBatchedStep: elapsed / steps,
                simSecondsPerSecond: (worlds * steps) / 60 / seconds,
            }),
        );
    }

    // Launch order in native/step.cu. Sum each substep's contribution to its pass.
    const labels = [
        "applyTargets",
        "prepareBodies",
        "prepareJoints",
        "updatePairs",
        "prepareContacts",
        "updateGraph",
        ...Array.from({ length: OP3_SUB_STEP_COUNT }, () => [
            "velocities",
            "warmOverflow",
            "warmColored",
            "solveOverflow",
            "solveColored",
            "positions",
            "relaxOverflow",
            "relaxColored",
        ]).flat(),
        "restitutionOverflow",
        "restitutionColored",
        "storeOverflowContacts",
        "storeContacts",
        "finalize",
        "finalizeShapes",
    ];
    const times = new Float32Array(labels.length);
    const stages: Record<string, number> = {};
    forEachRollout(batch, (length) => {
        for (let i = 0; i < length; i++) {
            batch.profileStep(times);
            labels.forEach((stage, j) => {
                stages[stage] = (stages[stage] ?? 0) + times[j]! / steps;
            });
        }
    });
    console.log(
        JSON.stringify({ worlds, steps, windowSteps, stageMicrosecondsPerBatchedStep: stages }),
    );
} finally {
    batch.dispose();
}
