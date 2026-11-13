import { setupGlobals } from "@dylanebert/shallot/webgpu";
import { HumanoidBatch } from "../src";
import { CONTACT_FLOATS } from "../src/contacts";

// Separate readback diagnostic, never a throughput measurement.
await setupGlobals();
const adapter = await navigator.gpu.requestAdapter();
if (!adapter || adapter.info.device === "null-backend") throw new Error("Real adapter required");
const device = await adapter.requestDevice();
const worlds = 2048;
const batch = new HumanoidBatch(device, worlds);
const slots = batch.contacts.size / 4 / CONTACT_FLOATS / worlds;
const output = device.createBuffer({
    size: worlds * 24 * 4,
    usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC,
});
const read = device.createBuffer({
    size: output.size,
    usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
});
const pipeline = device.createComputePipeline({
    layout: "auto",
    compute: {
        entryPoint: "main",
        module: device.createShaderModule({
            code: `
@group(0) @binding(0) var<storage,read> contacts: array<u32>;
@group(0) @binding(1) var<storage,read_write> counts: array<u32>;
@compute @workgroup_size(64) fn main(@builtin(global_invocation_id) id: vec3u) {
 let w=id.x; if w>=${worlds}u { return; }
 for(var c=0u;c<24u;c++) { counts[w*24u+c]=0u; }
 for(var r=0u;r<${slots}u;r++) {
  let i=(w*${slots}u+r)*${CONTACT_FLOATS}u;
  if contacts[i+3u]>0u && contacts[i+2u]<24u { counts[w*24u+contacts[i+2u]]+=1u; }
 }
}`,
        }),
    },
});
const group = device.createBindGroup({
    layout: pipeline.getBindGroupLayout(0),
    entries: [batch.contacts, output].map((buffer, binding) => ({ binding, resource: { buffer } })),
});
device.queue.writeBuffer(batch.actions, 0, new Float32Array(worlds * 21).fill(0.25));
console.log(
    JSON.stringify({
        diagnostic: "contact occupancy, post-step, not throughput",
        worlds,
        slots,
        colors: 23,
        steps: 1000,
        adapter: adapter.info,
    }),
);
const totals = Array(24).fill(0) as number[];
const minima = Array(24).fill(Infinity) as number[];
const maxima = Array(24).fill(0) as number[];
for (let step = 0; step < 1000; step++) {
    const encoder = device.createCommandEncoder();
    batch.encode(encoder);
    const pass = encoder.beginComputePass();
    pass.setPipeline(pipeline);
    pass.setBindGroup(0, group);
    pass.dispatchWorkgroups(worlds / 64);
    pass.end();
    encoder.copyBufferToBuffer(output, 0, read, 0, output.size);
    device.queue.submit([encoder.finish()]);
    await read.mapAsync(GPUMapMode.READ);
    const data = new Uint32Array(read.getMappedRange());
    const low = Array(24).fill(Infinity) as number[];
    const high = Array(24).fill(0) as number[];
    for (let w = 0; w < worlds; w++)
        for (let c = 0; c < 24; c++) {
            const n = data[w * 24 + c]!;
            totals[c]! += n;
            minima[c] = Math.min(minima[c]!, n);
            maxima[c] = Math.max(maxima[c]!, n);
            low[c] = Math.min(low[c]!, n);
            high[c] = Math.max(high[c]!, n);
        }
    console.log(JSON.stringify({ step, minPerWorld: low, maxPerWorld: high }));
    read.unmap();
}
console.log(
    JSON.stringify({
        meanTouchingPerWorldStep: totals.map((n) => n / worlds / 1000),
        minima,
        maxima,
    }),
);
batch.dispose();
output.destroy();
read.destroy();
device.destroy();
