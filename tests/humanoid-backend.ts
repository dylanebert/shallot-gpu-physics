import { openGpuApp } from "@dylanebert/shallot/testing/gpu";
import { type BatchRows, HumanoidBatch, type Pose } from "../src";
import { CudaHumanoidBatch, cudaAvailable } from "../src/cuda";
import { BODY_FLOATS, readPose, type SceneRows } from "../src/scene";

export interface HumanoidBackend {
    readonly adapter: unknown;
    setActions(actions: Float32Array): void;
    applyActions(): void;
    writeBodies(rows: Float32Array): void;
    step(): void;
    rows(): Promise<BatchRows>;
    values(): Promise<Float32Array>;
    poses(): Promise<Pose[]>;
    firstWorldContacts(): Promise<Uint32Array>;
    lifecycle(): Promise<Uint32Array>;
    reset(): void;
    resetSubset(mask: Uint32Array): void;
    validationError(): Promise<string | undefined>;
    dispose(): void;
}

type Gpu = { device: GPUDevice; adapter: unknown };
const openGpu = () =>
    openGpuApp({ defaults: false, plugins: [{ name: "Humanoid backend", gpu: {} }] });
export const HUMANOID_BACKENDS: {
    name: string;
    skip?: boolean;
    open(worlds: number, gpu?: Gpu, scene?: SceneRows): Promise<HumanoidBackend>;
    openGpu?: typeof openGpu;
}[] = [
    { name: "webgpu", open: openWebGpu, openGpu },
    { name: "cuda", skip: !cudaAvailable(), open: openCuda },
];

async function openCuda(worlds: number, _gpu?: Gpu, scene?: SceneRows): Promise<HumanoidBackend> {
    const batch = new CudaHumanoidBatch(worlds, scene);
    return {
        adapter: { backend: "cuda", fmad: process.env.SHALLOT_CUDA_NOFMAD !== "1" },
        setActions: (a) => batch.setActions(a),
        applyActions: () => batch.applyActions(),
        writeBodies: (rows) => batch.writeBodies(0, rows),
        step: () => batch.step(),
        rows: async () => batch.rows(),
        values: async () => batch.values(),
        async poses() {
            const rows = batch.values();
            return Array.from({ length: rows.length / BODY_FLOATS }, (_, i) =>
                readPose(rows, i * BODY_FLOATS),
            );
        },
        firstWorldContacts: async () => batch.firstWorldContacts(),
        lifecycle: async () => batch.lifecycle(),
        reset() {
            batch.reset(new Uint32Array(worlds).fill(1));
        },
        resetSubset: (mask) => batch.reset(mask),
        validationError: async () => batch.validationError(),
        dispose: () => batch.dispose(),
    };
}

async function openWebGpu(worlds: number, gpu?: Gpu, scene?: SceneRows): Promise<HumanoidBackend> {
    const app = gpu ? undefined : await openGpu();
    const { device, adapter } = gpu ?? app!.world.gpu;
    try {
        const batch = new HumanoidBatch(device, worlds, scene);
        const encode = (fn: (encoder: GPUCommandEncoder) => void) => {
            const encoder = device.createCommandEncoder();
            fn(encoder);
            device.queue.submit([encoder.finish()]);
        };
        return {
            adapter,
            setActions: (a) => device.queue.writeBuffer(batch.actions, 0, a),
            applyActions: () => encode((encoder) => batch.encodeActions(encoder)),
            writeBodies: (rows) => device.queue.writeBuffer(batch.bodies, 0, rows),
            step: () => batch.step(),
            rows: () => batch.rows(),
            values: () => batch.values(),
            poses: () => batch.poses(),
            async firstWorldContacts() {
                const size = batch.contacts.size / worlds;
                const out = device.createBuffer({
                    size,
                    usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
                });
                try {
                    encode((encoder) =>
                        encoder.copyBufferToBuffer(batch.contacts, 0, out, 0, size),
                    );
                    await out.mapAsync(GPUMapMode.READ);
                    return new Uint32Array(out.getMappedRange()).slice();
                } finally {
                    out.destroy();
                }
            },
            lifecycle: () => batch.lifecycle(),
            reset: () => batch.reset(),
            resetSubset(mask) {
                device.queue.writeBuffer(batch.resetMask, 0, mask);
                encode((encoder) => batch.encodeReset(encoder));
            },
            validationError: async () => undefined,
            dispose() {
                batch.dispose();
                app?.dispose();
            },
        };
    } catch (error) {
        app?.dispose();
        throw error;
    }
}
