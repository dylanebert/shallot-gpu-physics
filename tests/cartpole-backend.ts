import { openGpuApp } from "@dylanebert/shallot/testing/gpu";
import { type BatchRows, CartpoleBatch, type Pose } from "../src";
import { CudaCartpoleBatch, cudaAvailable } from "../src/cuda";
import { BODY_FLOATS, readPose } from "../src/scene";

interface CartpoleBackend {
    readonly adapter: unknown;
    setForces(forces: Float32Array): void;
    step(): void;
    rows(): Promise<BatchRows>;
    values(): Promise<Float32Array>;
    poses(): Promise<Pose[]>;
    reset(): void;
    resetSubset(mask: Uint32Array, states: Float32Array): void;
    validationError(): Promise<string | undefined>;
    dispose(): void;
}

export const CARTPOLE_BACKENDS: {
    name: string;
    skip?: boolean;
    open(worlds: number, gpu?: { device: GPUDevice; adapter: unknown }): Promise<CartpoleBackend>;
}[] = [
    { name: "webgpu", open: openWebGpu },
    { name: "cuda", skip: !cudaAvailable(), open: openCuda },
];

async function openCuda(worlds: number): Promise<CartpoleBackend> {
    const batch = new CudaCartpoleBatch(worlds);
    batch.capture();
    const values = async () => new Float32Array(batch.rows().bodies.buffer);
    return {
        adapter: { backend: "cuda", fmad: process.env.SHALLOT_CUDA_NOFMAD !== "1" },
        setForces: batch.setForces.bind(batch),
        step: () => batch.step(),
        rows: async () => batch.rows(),
        values,
        async poses() {
            const rows = await values();
            return Array.from({ length: rows.length / BODY_FLOATS }, (_, i) =>
                readPose(rows, i * BODY_FLOATS),
            );
        },
        reset() {
            batch.restore();
            batch.setForces(new Float32Array(worlds));
        },
        resetSubset: batch.reset.bind(batch),
        validationError: async () => batch.validationError(),
        dispose: batch.dispose.bind(batch),
    };
}

async function openWebGpu(
    worlds: number,
    gpu?: { device: GPUDevice; adapter: unknown },
): Promise<CartpoleBackend> {
    const app = gpu
        ? undefined
        : await openGpuApp({ defaults: false, plugins: [{ name: "Cartpole backend", gpu: {} }] });
    const { device, adapter } = gpu ?? app!.world.gpu;
    try {
        const batch = new CartpoleBatch(device, worlds);
        return {
            adapter,
            setForces: (forces) => device.queue.writeBuffer(batch.forces, 0, forces),
            step: () => batch.step(),
            rows: () => batch.rows(),
            values: () => batch.values(),
            poses: () => batch.poses(),
            reset: () => batch.reset(),
            resetSubset(mask, states) {
                device.queue.writeBuffer(batch.resetStates, 0, states);
                device.queue.writeBuffer(batch.resetMask, 0, mask);
                const encoder = device.createCommandEncoder();
                batch.encodeReset(encoder);
                device.queue.submit([encoder.finish()]);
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
