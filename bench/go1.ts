import { setupGlobals } from "@dylanebert/shallot/webgpu";
import { Go1Batch } from "../src";

// Physics only: home targets on device, four substeps at 60 Hz, no rollout readback.
// Qualification on a shared host requires the external GPU lock and load gates.
await setupGlobals();
const adapter = await navigator.gpu.requestAdapter();
if (!adapter || adapter.info.device === "null-backend") throw new Error("Real adapter required");
const device = await adapter.requestDevice({ requiredFeatures: ["timestamp-query"] });
device.addEventListener("uncapturederror", ({ error }) => {
    throw new Error(error.message);
});
const worlds = Number(process.argv[2] ?? 8192);
console.log(JSON.stringify({ worlds, adapter: adapter.info.description }));
const batch = new Go1Batch(device, worlds);
const steps = 1000;
const queue = device.queue;
const drain = () => queue.onSubmittedWorkDone();
// Warm pipeline execution, then restore the original state for each rollout.
for (let i = 0; i < 32; i++) {
    batch.step();
    await drain();
}
// Depth 1 starts after encoding, like testspeed's graph launch timer, but submits
// fresh commands. Depth 32 includes encoding after the first submit of each burst.
for (const depth of [1, 32]) {
    batch.reset();
    await drain();
    let start = 0;
    let elapsed = 0;
    for (let i = 0; i < steps; i++) {
        const encoder = device.createCommandEncoder();
        batch.encode(encoder);
        const commands = encoder.finish();
        if (i % depth === 0) start = performance.now();
        queue.submit([commands]);
        if ((i + 1) % depth === 0 || i + 1 === steps) {
            await drain();
            elapsed += performance.now() - start;
        }
    }
    const seconds = elapsed / 1000;
    console.log(
        JSON.stringify({
            worlds,
            steps,
            depth,
            seconds,
            simSecondsPerSecond: (worlds * steps) / 60 / seconds,
        }),
    );
}
// Timestamp a separate rollout; resolve and map outside the pass intervals.
const stride = 64;
const block = 32;
const capacity = stride * block;
const querySet = device.createQuerySet({ type: "timestamp", count: capacity });
const resolve = device.createBuffer({
    size: capacity * 8,
    usage: GPUBufferUsage.QUERY_RESOLVE | GPUBufferUsage.COPY_SRC,
});
const read = device.createBuffer({
    size: capacity * 8,
    usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
});
const stages: Record<string, number> = {};
batch.reset();
for (let start = 0; start < steps; start += block) {
    const names: string[][] = [];
    for (let i = 0; i < Math.min(block, steps - start); i++) {
        const labels: string[] = [];
        names.push(labels);
        const encoder = device.createCommandEncoder();
        batch.encode(encoder, (stage) => {
            const index = i * stride + labels.length * 2;
            labels.push(stage);
            if (labels.length * 2 > stride) throw new Error("Timestamp stride exceeded");
            return { querySet, beginningOfPassWriteIndex: index, endOfPassWriteIndex: index + 1 };
        });
        queue.submit([encoder.finish()]);
    }
    const copy = device.createCommandEncoder();
    copy.resolveQuerySet(querySet, 0, capacity, resolve, 0);
    copy.copyBufferToBuffer(resolve, 0, read, 0, capacity * 8);
    queue.submit([copy.finish()]);
    await read.mapAsync(GPUMapMode.READ);
    const times = new BigUint64Array(read.getMappedRange());
    names.forEach((labels, i) => {
        labels.forEach((label, j) => {
            const index = i * stride + j * 2;
            stages[label] =
                (stages[label] ?? 0) + Number(times[index + 1]! - times[index]!) / 1000 / steps;
        });
    });
    read.unmap();
}
console.log(JSON.stringify({ worlds, steps, stageMicrosecondsPerBatchedStep: stages }));
batch.dispose();
read.destroy();
resolve.destroy();
querySet.destroy();
device.destroy();
