import { create, globals } from "webgpu";
import { HumanoidBatch } from "../src";

// One short diagnostic, not throughput qualification. Shader dumps expose Dawn's
// indirect validation shader; compilation and profile readbacks are outside intervals.
Object.assign(globalThis, globals);
const gpu = create(
    process.argv.includes("--dump-shaders") ? ["enable-dawn-features=dump_shaders"] : [],
);
Object.defineProperty(navigator, "gpu", { configurable: true, value: gpu });
const adapter = await gpu.requestAdapter();
if (!adapter || adapter.info.device === "null-backend") throw new Error("Real adapter required");
const device = await adapter.requestDevice({ requiredFeatures: ["timestamp-query"] });
const batch = new HumanoidBatch(device, 2048);
device.queue.writeBuffer(batch.actions, 0, new Float32Array(2048 * 21).fill(0.25));
const query = device.createQuerySet({ type: "timestamp", count: 4096 });
const resolve = device.createBuffer({
    size: 4096 * 8,
    usage: GPUBufferUsage.QUERY_RESOLVE | GPUBufferUsage.COPY_SRC,
});
const read = device.createBuffer({
    size: 4096 * 8,
    usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
});
for (let i = 0; i < 16; i++) {
    const encoder = device.createCommandEncoder();
    batch.encode(encoder);
    device.queue.submit([encoder.finish()]);
    await device.queue.onSubmittedWorkDone();
}
batch.reset();
await device.queue.onSubmittedWorkDone();
const rows = [];
const stages: Record<string, number> = {};
for (let step = 0; step < 32; step++) {
    const names: string[] = [];
    const start = performance.now();
    const encoder = device.createCommandEncoder();
    batch.encode(encoder, (stage) => {
        const index = names.length * 2;
        names.push(stage);
        return {
            querySet: query,
            beginningOfPassWriteIndex: index,
            endOfPassWriteIndex: index + 1,
        };
    });
    const encoded = performance.now();
    const commands = encoder.finish();
    const finished = performance.now();
    device.queue.submit([commands]);
    const submitted = performance.now();
    await device.queue.onSubmittedWorkDone();
    const done = performance.now();
    rows.push({
        step,
        encodeMs: encoded - start,
        finishMs: finished - encoded,
        submitMs: submitted - finished,
        completionMs: done - submitted,
    });
    // Resolve/copy/map is diagnostic-only, after the measured step completes.
    const copy = device.createCommandEncoder();
    copy.resolveQuerySet(query, 0, names.length * 2, resolve, 0);
    copy.copyBufferToBuffer(resolve, 0, read, 0, names.length * 16);
    device.queue.submit([copy.finish()]);
    await read.mapAsync(GPUMapMode.READ);
    const times = new BigUint64Array(read.getMappedRange());
    names.forEach((name, j) => {
        stages[name] = (stages[name] ?? 0) + Number(times[j * 2 + 1]! - times[j * 2]!) / 1000 / 32;
    });
    read.unmap();
}
console.log(
    JSON.stringify({
        diagnostic: "32 steps after 16 warm steps; not throughput",
        worlds: 2048,
        substeps: 4,
        rows,
        stageMicrosecondsPerBatchedStep: stages,
        portReadbacksOrMapsWithinTimedStep: 0,
    }),
);
batch.dispose();
read.destroy();
resolve.destroy();
query.destroy();
device.destroy();
