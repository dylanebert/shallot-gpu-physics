import { type BatchRows, Go1Batch } from "../src";
import { CONTACT_FLOATS } from "../src/contacts";
import { BODY_FLOATS, JOINT_FLOATS } from "../src/scene";

export class StageGo1Batch extends Go1Batch {
    get stateBuffers() {
        return [this.bodies, this.joints, this.contacts, this.broad];
    }
}

/** Snapshot on device and check every word against world zero, normalizing global
 * body IDs. Only the first world and the mismatch mask need readback. */
export function sharedRows(device: GPUDevice, batch: StageGo1Batch) {
    const rows = batch.stateBuffers;
    const snapshots = rows.map(({ size }) =>
        device.createBuffer({ size, usage: GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST }),
    );
    const strides = [BODY_FLOATS, JOINT_FLOATS, CONTACT_FLOATS, 1];
    const words = rows.map(({ size }) => size / (4 * batch.worldCount));
    const offsets = words.map((_, i) => 1 + words.slice(0, i).reduce((n, k) => n + k, 0));
    const readback = device.createBuffer({
        size: 4 * (1 + words.reduce((n, k) => n + k, 0)),
        usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
    });
    const compare =
        batch.worldCount === 1
            ? undefined
            : (() => {
                  const flag = device.createBuffer({
                      size: 4,
                      usage:
                          GPUBufferUsage.STORAGE |
                          GPUBufferUsage.COPY_DST |
                          GPUBufferUsage.COPY_SRC,
                  });
                  const module = device.createShaderModule({
                      code: `
${rows.map((_, i) => `@group(0) @binding(${i}) var<storage, read> rows${i}: array<u32>;`).join("\n")}
@group(0) @binding(4) var<storage, read_write> result: atomic<u32>;
@compute @workgroup_size(64) fn compare(@builtin(workgroup_id) id: vec3u, @builtin(local_invocation_index) lane: u32) {
    let w=id.x+1u;
${rows
    .map(
        (_, i) => `    for (var k=lane;k<${words[i]}u;k+=64u) {
        let actual=rows${i}[w*${words[i]}u+k];
        let expected=rows${i}[k]${i === 1 || i === 2 ? `+select(0u,w*${words[0] / BODY_FLOATS}u,k%${strides[i]}u<2u)` : ""};
        if actual!=expected { atomicOr(&result,${1 << i}u); break; }
    }`,
    )
    .join("\n")}
}`,
                  });
                  const pipeline = device.createComputePipeline({
                      layout: "auto",
                      compute: { module, entryPoint: "compare" },
                  });
                  const group = device.createBindGroup({
                      layout: pipeline.getBindGroupLayout(0),
                      entries: [...rows, flag].map((buffer, binding) => ({
                          binding,
                          resource: { buffer },
                      })),
                  });
                  return { flag, pipeline, group };
              })();
    return {
        capture(encoder: GPUCommandEncoder) {
            for (const [i, row] of rows.entries())
                encoder.copyBufferToBuffer(row, 0, snapshots[i], 0, row.size);
        },
        restore(encoder: GPUCommandEncoder) {
            for (const [i, row] of rows.entries())
                encoder.copyBufferToBuffer(snapshots[i], 0, row, 0, row.size);
        },
        async read(encoder: GPUCommandEncoder, step: number, stage: string): Promise<BatchRows> {
            if (compare) {
                encoder.clearBuffer(compare.flag);
                const pass = encoder.beginComputePass();
                pass.setPipeline(compare.pipeline);
                pass.setBindGroup(0, compare.group);
                pass.dispatchWorkgroups(batch.worldCount - 1);
                pass.end();
                encoder.copyBufferToBuffer(compare.flag, 0, readback, 0, 4);
            }
            for (const [i, row] of rows.entries())
                encoder.copyBufferToBuffer(row, 0, readback, offsets[i] * 4, words[i] * 4);
            device.queue.submit([encoder.finish()]);
            await readback.mapAsync(GPUMapMode.READ);
            try {
                const r = new Uint32Array(readback.getMappedRange());
                if (r[0])
                    throw new Error(
                        `step ${step} ${stage}: worlds differ in row mask 0x${r[0].toString(16)}`,
                    );
                const [bodies, joints, contacts, broad] = words.map((n, i) =>
                    r.slice(offsets[i], offsets[i] + n),
                );
                return { bodies, joints, contacts, broad };
            } finally {
                readback.unmap();
            }
        },
        dispose() {
            for (const buffer of [...snapshots, readback]) buffer.destroy();
            compare?.flag.destroy();
        },
    };
}
