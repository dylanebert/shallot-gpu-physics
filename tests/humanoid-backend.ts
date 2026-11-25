import type { BatchRows, Pose } from "../src";
import { CudaHumanoidBatch, cudaAvailable } from "../src/cuda";
import { BODY_FLOATS, readPose, type SceneRows } from "../src/scene";

export interface HumanoidBackend {
    readonly adapter: unknown;
    readonly cuda: CudaHumanoidBatch;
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

export const HUMANOID_BACKENDS: {
    name: string;
    skip?: boolean;
    open(worlds: number, scene?: SceneRows): Promise<HumanoidBackend>;
}[] = [{ name: "cuda", skip: !cudaAvailable(), open: openCuda }];

async function openCuda(worlds: number, scene?: SceneRows): Promise<HumanoidBackend> {
    const batch = new CudaHumanoidBatch(worlds, scene);
    return {
        adapter: { backend: "cuda" },
        cuda: batch,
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
