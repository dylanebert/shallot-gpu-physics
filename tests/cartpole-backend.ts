import type { BatchRows, Pose } from "../src";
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
    open(worlds: number): Promise<CartpoleBackend>;
}[] = [{ name: "cuda", skip: !cudaAvailable(), open: openCuda }];

async function openCuda(worlds: number): Promise<CartpoleBackend> {
    const batch = new CudaCartpoleBatch(worlds);
    batch.capture();
    const values = async () => new Float32Array(batch.rows().bodies.buffer);
    return {
        adapter: { backend: "cuda" },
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
