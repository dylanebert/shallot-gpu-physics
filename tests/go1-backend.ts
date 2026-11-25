import type { BatchRows, StageStop } from "../src";
import { CudaGo1Batch, cudaAvailable } from "../src/cuda";

export interface Go1Backend {
    readonly name: string;
    readonly worldCount: number;
    /** Adapter metadata for the oracle log. */
    readonly adapter: unknown;
    /** Twelve target angles in radians per world, in world order. */
    setTargets(targets: Float32Array): void;
    applyTargets(): void;
    /** Apply targets, then advance the solver. */
    step(stop?: StageStop): void;
    stepPhysics(stop?: StageStop): void;
    rows(worlds?: number, firstWorld?: number): Promise<BatchRows>;
    bodyRows(): Promise<Uint32Array>;
    writeBodies(wordOffset: number, data: Float32Array): void;
    writeJoints(wordOffset: number, data: Float32Array): void;
    /** Snapshot bodies, joints, contacts and broad-phase rows on device. */
    capture(): void;
    restore(): void;
    /** Return world zero's rows after checking all worlds match with normalized body IDs. */
    shared(step: number, stage: string): Promise<BatchRows>;
    reset(mask: Uint32Array, states: Float32Array): void;
    validationError(): Promise<string | undefined>;
    dispose(): void;
}

export const GO1_BACKENDS: {
    name: string;
    skip?: boolean;
    open(worlds: number): Promise<Go1Backend>;
}[] = [
    // Skip CUDA by name only outside Linux x64 or without NVIDIA device nodes.
    // A missing addon on a supported host is a test failure, not a skip.
    { name: "cuda", skip: !cudaAvailable(), open: openCuda },
];

async function openCuda(worldCount: number): Promise<Go1Backend> {
    const batch = new CudaGo1Batch(worldCount);
    return {
        name: "cuda",
        worldCount,
        adapter: { backend: "cuda" },
        setTargets: batch.setTargets.bind(batch),
        applyTargets: batch.applyTargets.bind(batch),
        step: batch.step.bind(batch),
        stepPhysics: batch.stepPhysics.bind(batch),
        rows: async (worlds, firstWorld) => batch.rows(worlds, firstWorld),
        bodyRows: async () => batch.bodyRows(),
        writeBodies: batch.writeBodies.bind(batch),
        writeJoints: batch.writeJoints.bind(batch),
        capture: batch.capture.bind(batch),
        restore: batch.restore.bind(batch),
        shared: async (step, stage) => batch.shared(step, stage),
        reset: batch.reset.bind(batch),
        validationError: async () => batch.validationError(),
        dispose: batch.dispose.bind(batch),
    };
}
