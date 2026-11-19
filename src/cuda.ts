import { existsSync } from "node:fs";
import { createRequire } from "node:module";
import { type BatchRows, initialBroad, type StageStop } from "./batch";
import { broadStride } from "./broadphase";
import { CONTACT_FLOATS, SHAPE_FLOATS, SHAPE_KIND } from "./contacts";
import { GO1_HOME, GO1_KP, go1Joints, go1Model, go1Rows } from "./go1";
import { BODY_FLOATS, JOINT_FLOATS } from "./scene";

interface Addon {
    create(
        worlds: number,
        bodies: number,
        joints: number,
        gravity: Float32Array,
        bodyRows: Uint32Array,
        jointRows: Uint32Array,
        contactRows: Uint32Array,
        broadRows: Uint32Array,
        drive: Float32Array,
    ): object;
    command(handle: object, op: number, data?: number | Float32Array, out?: Uint32Array): void;
}

/** CUDA Go1 is supported on Linux x64 hosts with an NVIDIA device. */
export function cudaAvailable(): boolean {
    return process.platform === "linux" && process.arch === "x64" && existsSync("/dev/nvidia0");
}

function loadCudaStep(): Addon {
    if (!cudaAvailable()) throw new Error("CUDA Go1 requires Linux x64 and /dev/nvidia0");
    const filename = process.env.SHALLOT_CUDA_NOFMAD === "1" ? "step-nofmad.node" : "step.node";
    const path = new URL(`../build/${filename}`, import.meta.url);
    if (!existsSync(path)) throw new Error(`Missing build/${filename}; run bun run build`);
    return createRequire(import.meta.url)(path.pathname);
}

function words(floats: Float32Array): Uint32Array {
    return new Uint32Array(floats.buffer, floats.byteOffset, floats.length);
}

function replicate(row: Uint32Array, count: number, stride = 0, bodyCount = 0): Uint32Array {
    const out = new Uint32Array(row.length * count);
    for (let world = 0; world < count; world++) {
        const offset = row.length * world;
        out.set(row, offset);
        if (stride)
            for (let i = offset; i < offset + row.length; i += stride) {
                out[i] += world * bodyCount;
                out[i + 1] += world * bodyCount;
            }
    }
    return out;
}

export class CudaGo1Batch {
    readonly #addon: Addon;
    readonly #handle: object;
    readonly #sizes: number[];

    constructor(readonly worldCount: number) {
        const scene = go1Rows();
        const model = go1Model();
        const joints = go1Joints(model);
        const drive = Float32Array.from(
            joints.flatMap((j) => {
                const body = model[j.b - 1];
                const hinge = body.hinge!;
                return [
                    ...j.frameA,
                    ...j.frameB,
                    body.midpoint,
                    ...hinge.range,
                    hinge.maxForce,
                    GO1_KP,
                ];
            }),
        );
        const jointRows = words(scene.joints);
        for (let i = 0; i < jointRows.length; i += JOINT_FLOATS)
            if (jointRows[i + 2] !== 1) throw new Error("CUDA Go1 only supports revolute joints");
        const shapes = words(scene.shapes);
        for (let i = 0; i < shapes.length; i += SHAPE_FLOATS)
            if (shapes[i + 1] !== SHAPE_KIND.box && shapes[i + 1] !== SHAPE_KIND.sphere)
                throw new Error("CUDA Go1 only supports box and sphere shapes");
        const broad = initialBroad(
            scene,
            broadStride(shapes.length / SHAPE_FLOATS, scene.contacts.length / CONTACT_FLOATS),
        );
        this.#sizes = [
            scene.bodyCount * BODY_FLOATS,
            jointRows.length,
            scene.contacts.length,
            broad.length,
        ];
        this.#addon = loadCudaStep();
        this.#handle = this.#addon.create(
            worldCount,
            scene.bodyCount,
            scene.jointCount,
            new Float32Array(scene.gravity),
            replicate(words(scene.bodies), worldCount),
            replicate(jointRows, worldCount, JOINT_FLOATS, scene.bodyCount),
            replicate(scene.contacts, worldCount, CONTACT_FLOATS, scene.bodyCount),
            replicate(broad, worldCount),
            drive,
        );
        this.setTargets(
            Float32Array.from(
                { length: worldCount * scene.jointCount },
                (_, i) => GO1_HOME[i % scene.jointCount],
            ),
        );
    }
    setTargets(targets: Float32Array) {
        this.#addon.command(this.#handle, 0, targets);
    }
    applyTargets() {
        this.#addon.command(this.#handle, 1);
    }
    step(stop: StageStop) {
        if (stop.substep !== 0 || stop.stage !== "velocities" || stop.color !== undefined)
            throw new Error("Only the 0/velocities stop is implemented");
        this.#addon.command(this.#handle, 2);
    }
    capture() {
        this.#addon.command(this.#handle, 3);
    }
    restore() {
        this.#addon.command(this.#handle, 4);
    }
    rows(worlds = this.worldCount): BatchRows {
        const [bodies, joints, contacts, broad] = this.#sizes.map((words, i) => {
            const out = new Uint32Array(words * worlds);
            this.#addon.command(this.#handle, 5, i, out);
            return out;
        });
        return { bodies, joints, contacts, broad };
    }
}
