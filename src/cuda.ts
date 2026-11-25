import { existsSync, readdirSync } from "node:fs";
import { createRequire } from "node:module";
import { antModel, antRows } from "./ant-rows";
import { type BatchRows, initialBroad, type StageStop } from "./batch";
import { BERKELEY_HOME, berkeleyJoints, berkeleyModel, berkeleyRows } from "./berkeley-rows";
import { broadStride } from "./broadphase";
import { cartpoleRows } from "./cartpole-rows";
import { CONTACT_FLOATS, SHAPE_FLOATS } from "./contacts";
import { GO1_HOME, GO1_KP, go1Joints, go1Model, go1Rows } from "./go1-rows";
import { humanoidModel, humanoidRows, motorGroups } from "./humanoid-rows";
import { OP3_CONTROL, OP3_HOME, op3Joints, op3Rows } from "./op3-rows";
import { ragdollRows } from "./ragdoll-rows";
import { BODY_FLOATS, JOINT_FLOATS, type SceneRows } from "./scene";

interface ResetDevicePointers {
    bodies: bigint;
    joints: bigint;
    resetMask: bigint;
    resetStates: bigint;
}

export interface Go1DevicePointers extends ResetDevicePointers {
    targets: bigint;
}

export interface Op3DevicePointers extends ResetDevicePointers {
    /** 20 float32 target angles per world in MJCF actuator order. */
    targets: bigint;
}

export interface CartpoleDevicePointers extends ResetDevicePointers {
    forces: bigint;
}

export interface HumanoidDevicePointers extends Omit<ResetDevicePointers, "resetStates"> {
    actions: bigint;
}

interface Addon {
    availableMemory(): number;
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
        shapes: Float32Array,
        colors: Uint32Array,
        order: Uint32Array,
        offsets: Uint32Array,
        forceBody: number,
        planarReset: Float32Array,
        motors: Uint32Array,
        groups: Uint32Array,
        templateReset: number,
        hulls: Uint32Array,
        subStepCount: number,
        jointHertz: number,
        contactSpeed: number,
        stepsPerFrame: number,
    ): object;
    command(
        handle: object,
        op: 13,
    ): Go1DevicePointers & CartpoleDevicePointers & HumanoidDevicePointers;
    command(
        handle: object,
        op: number,
        ...args: (number | Float32Array | Uint32Array)[]
    ): number | undefined;
}

/** CUDA is supported on Linux x64 hosts with an NVIDIA device. */
export function cudaAvailable(): boolean {
    return (
        process.platform === "linux" &&
        process.arch === "x64" &&
        readdirSync("/dev").some((name) => /^nvidia(?:ctl|[0-9]+)$/.test(name))
    );
}

function loadCudaStep(): Addon {
    if (!cudaAvailable()) throw new Error("CUDA requires Linux x64 and an NVIDIA device node");
    const filename = "step.node";
    const path = new URL(`../build/${filename}`, import.meta.url);
    if (!existsSync(path)) throw new Error(`Missing build/${filename}; run bun run build`);
    return createRequire(import.meta.url)(path.pathname);
}

function words<T extends ArrayBufferLike>(floats: Float32Array<T>): Uint32Array<T> {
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

class CudaStep {
    protected readonly addon: Addon;
    protected readonly handle: object;
    readonly #sizes: number[];
    readonly #subStepCount: number;
    readonly #stepsPerFrame: number;

    constructor(
        readonly worldCount: number,
        scene: SceneRows,
        {
            drive = new Float32Array(),
            forceBody = 0xffffffff,
            planarReset = new Float32Array(),
            motors = new Uint32Array(),
            groups = new Uint32Array(),
            templateReset = false,
        } = {},
    ) {
        if (!Number.isSafeInteger(worldCount) || worldCount < 1)
            throw new Error("World count must be a positive safe integer");
        if (worldCount > 0xffff) throw new Error("World count exceeds CUDA device limits");
        const { subStepCount = 4, jointHertz = 60, contactSpeed = 3, stepsPerFrame = 1 } = scene;
        if (
            !Number.isInteger(subStepCount) ||
            !Number.isInteger(stepsPerFrame) ||
            subStepCount < 1 ||
            stepsPerFrame < 1 ||
            subStepCount * stepsPerFrame >= 0xffffffff
        )
            throw new Error("Invalid CUDA scene step counts");
        this.#subStepCount = subStepCount;
        this.#stepsPerFrame = stepsPerFrame;
        const jointRows = words(scene.joints);
        const broad = scene.dynamicContacts
            ? initialBroad(
                  scene,
                  broadStride(
                      scene.shapes.length / SHAPE_FLOATS,
                      scene.contacts.length / CONTACT_FLOATS,
                  ),
              )
            : new Uint32Array();
        this.#sizes = [
            scene.bodyCount * BODY_FLOATS,
            jointRows.length,
            scene.contacts.length,
            broad.length,
        ];
        const order = new Uint32Array(scene.jointCount);
        const offsets = new Uint32Array(24);
        let count = 0;
        for (let color = 0; color < 23; color++) {
            offsets[color] = count;
            for (let j = 0; j < scene.jointCount; j++)
                if (jointRows[j * JOINT_FLOATS + 3] === color) order[count++] = j;
        }
        offsets[23] = count;
        this.addon = loadCudaStep();
        // Native create keeps live and backup rows. Reject an impossible batch
        // before constructing and touching its replicated host buffers.
        const rowBytes = 8 * worldCount * this.#sizes.reduce((a, b) => a + b, 0);
        const available = this.addon.availableMemory();
        if (rowBytes > available)
            throw new Error(
                `CUDA batch of ${worldCount} worlds needs at least ${rowBytes} row bytes; ${available} device bytes free`,
            );
        this.handle = this.addon.create(
            worldCount,
            scene.bodyCount,
            scene.jointCount,
            new Float32Array(scene.gravity),
            replicate(words(scene.bodies), worldCount),
            replicate(jointRows, worldCount, JOINT_FLOATS, scene.bodyCount),
            replicate(scene.contacts, worldCount, CONTACT_FLOATS, scene.bodyCount),
            replicate(broad, worldCount),
            drive,
            scene.shapes,
            Uint32Array.from(scene.colors),
            order,
            offsets,
            forceBody,
            planarReset,
            motors,
            groups,
            Number(templateReset),
            scene.hulls ?? new Uint32Array(),
            subStepCount,
            jointHertz,
            contactSpeed,
            stepsPerFrame,
        );
    }
    /** Advance a full frame; a stage stop indexes substeps across the frame. */
    step(stop?: StageStop) {
        if (!stop) this.addon.command(this.handle, 2);
        else {
            if (stop.color !== undefined)
                throw new Error("CUDA stage stops do not support a color");
            const stage = ["velocities", "warm", "solve", "positions", "relax"].indexOf(stop.stage);
            if (
                !Number.isInteger(stop.substep) ||
                stop.substep < 0 ||
                stop.substep >= this.#subStepCount * this.#stepsPerFrame ||
                stage < 0
            )
                throw new Error("Invalid CUDA stage stop");
            this.addon.command(this.handle, 2, stop.substep, stage);
        }
    }
    /** Advance a single collision/solve, rather than a full frame. */
    stepPhysics(stop?: StageStop) {
        if (!stop) this.addon.command(this.handle, 2, 1);
        else {
            if (stop.substep >= this.#subStepCount) throw new Error("Invalid CUDA stage stop");
            this.step(stop);
        }
    }
    capture() {
        this.addon.command(this.handle, 3);
    }
    restore() {
        this.addon.command(this.handle, 4);
    }
    rows(worlds = this.worldCount, firstWorld = 0): BatchRows {
        const [bodies, joints, contacts, broad] = this.#sizes.map((_, i) =>
            this.readRows(i, worlds, firstWorld),
        );
        return { bodies, joints, contacts, broad };
    }
    bodyRows(worlds = this.worldCount): Uint32Array {
        return this.readRows(0, worlds);
    }
    protected readRows(i: number, worlds = this.worldCount, firstWorld = 0) {
        const out = new Uint32Array(this.#sizes[i] * worlds);
        this.addon.command(this.handle, 5, i, out, firstWorld);
        return out;
    }
    shared(step: number, stage: string): BatchRows {
        const mask = this.addon.command(this.handle, 8);
        if (mask)
            throw new Error(
                `step ${step} ${stage}: worlds differ in row mask 0x${mask.toString(16)}`,
            );
        return this.rows(1);
    }
    reset(mask: Uint32Array, states: Float32Array) {
        this.addon.command(this.handle, 7, mask, states);
    }
    resetFromDevice() {
        this.addon.command(this.handle, 14);
    }
    writeBodies(wordOffset: number, data: Float32Array) {
        this.addon.command(this.handle, 12, wordOffset, data);
    }
    writeJoints(offset: number, data: Float32Array) {
        this.addon.command(this.handle, 10, offset, data);
    }
    synchronize() {
        this.addon.command(this.handle, 6);
    }
    validationError(): string | undefined {
        try {
            this.synchronize();
        } catch (error) {
            return error instanceof Error ? error.message : String(error);
        }
    }
    stepTiming() {
        const values = new Float32Array(3);
        this.addon.command(this.handle, 18, values);
        const [h, jointHertz, contactHertz] = values;
        return { h, jointHertz, contactHertz };
    }
    dispose() {
        this.addon.command(this.handle, 9);
    }
}

export class CudaRagdollBatch extends CudaStep {
    constructor(worldCount: number, scene = ragdollRows()) {
        super(worldCount, scene);
    }
}

/** Low-level position-drive batch for scenes with revolute actuator rows. */
export class CudaPositionBatch extends CudaStep {
    constructor(
        worldCount: number,
        scene: SceneRows,
        joints: readonly Pick<ReturnType<typeof go1Joints>[number], "b" | "frameA" | "frameB">[],
        home: readonly number[],
        parameters: (body: number) => {
            midpoint: number;
            range: readonly number[];
            maxForce: number;
            kp: number;
        },
    ) {
        const drive = Float32Array.from(
            joints.flatMap((j) => {
                const d = parameters(j.b - 1);
                return [...j.frameA, ...j.frameB, d.midpoint, ...d.range, d.maxForce, d.kp];
            }),
        );
        super(worldCount, scene, { drive });
        this.setTargets(
            Float32Array.from(
                { length: worldCount * scene.jointCount },
                (_, i) => home[i % scene.jointCount],
            ),
        );
    }
    setTargets(targets: Float32Array) {
        this.addon.command(this.handle, 0, targets);
    }
    applyTargets() {
        this.addon.command(this.handle, 1);
    }
    profileStep(microseconds: Float32Array) {
        this.addon.command(this.handle, 11, microseconds);
    }
    /** Borrowed addresses in the current CUDA context, valid until dispose(). */
    devicePointers(): Go1DevicePointers {
        return this.addon.command(this.handle, 13);
    }
}

export class CudaOp3Batch extends CudaStep {
    constructor(worldCount: number, scale = 1, groundHalfExtent?: number, selfContacts = true) {
        const scene = op3Rows(scale, groundHalfExtent, selfContacts);
        const drive = Float32Array.from(
            op3Joints(scale).flatMap((j) => [
                ...j.frame,
                ...j.frame,
                0,
                -OP3_CONTROL,
                OP3_CONTROL,
                j.maxForce,
                j.kp,
            ]),
        );
        super(worldCount, scene, { drive });
        this.setTargets(
            Float32Array.from(
                { length: worldCount * OP3_HOME.length },
                (_, i) => OP3_HOME[i % OP3_HOME.length],
            ),
        );
    }
    setTargets(targets: Float32Array) {
        this.addon.command(this.handle, 0, targets);
    }
    applyTargets() {
        this.addon.command(this.handle, 1);
    }
    profileStep(microseconds: Float32Array) {
        this.addon.command(this.handle, 11, microseconds);
    }
    /** Borrowed addresses in the current CUDA context, valid until dispose(). */
    devicePointers(): Op3DevicePointers {
        return this.addon.command(this.handle, 13);
    }
}

export class CudaGo1Batch extends CudaPositionBatch {
    constructor(worldCount: number) {
        const model = go1Model();
        super(worldCount, go1Rows(), go1Joints(model), GO1_HOME, (i) => ({
            ...model[i].hinge!,
            midpoint: model[i].midpoint,
            kp: GO1_KP,
        }));
    }
}

export class CudaBerkeleyHumanoidBatch extends CudaPositionBatch {
    constructor(worldCount: number, groundHalfExtent?: number) {
        const model = berkeleyModel();
        super(
            worldCount,
            berkeleyRows(groundHalfExtent),
            berkeleyJoints(model),
            BERKELEY_HOME,
            (i) => ({ ...model[i].hinge!, midpoint: model[i].midpoint }),
        );
    }
}

export class CudaCartpoleBatch extends CudaStep {
    constructor(worldCount: number) {
        const scene = cartpoleRows();
        const ids = words(scene.joints);
        const cart = ids[1],
            pole = ids[JOINT_FLOATS + 1];
        // Prismatic anchor A.y and revolute anchor B.y give the reset geometry.
        const pivotHeight = scene.joints[5],
            halfLength = -scene.joints[JOINT_FLOATS + 9];
        super(worldCount, scene, {
            forceBody: cart,
            planarReset: Float32Array.of(cart, pole, pivotHeight, halfLength),
        });
    }
    setForces(forces: Float32Array) {
        this.addon.command(this.handle, 15, forces);
    }
    /** Borrowed addresses in the current CUDA context, valid until dispose(). */
    devicePointers(): CartpoleDevicePointers {
        return this.addon.command(this.handle, 13);
    }
}

export interface AntDevicePointers extends ResetDevicePointers {
    actions: bigint;
}

/** Actions are world-major in MJCF actuator order. Reset poses and velocities are in scene units. */
export class CudaAntBatch extends CudaStep {
    constructor(worldCount: number, scale = 1, groundHalfExtent?: number) {
        const model = antModel(scale);
        const rows = new Float32Array(model.motors.length * 8);
        const motors = words(rows);
        model.motors.forEach(({ a, axis }, i) => {
            rows.set([...axis, model.units.gear], i * 8);
            motors[i * 8 + 4] = a;
        });
        const groups = Uint32Array.from(model.motors.flatMap(({ a, b }, i) => [a, b, 1, i, 0, 0]));
        super(worldCount, antRows(scale, groundHalfExtent), { motors, groups });
    }
    setActions(actions: Float32Array) {
        this.addon.command(this.handle, 16, actions);
    }
    applyActions() {
        this.addon.command(this.handle, 17);
    }
    profileStep(microseconds: Float32Array) {
        this.addon.command(this.handle, 11, microseconds);
    }
    /** Borrowed addresses in the current CUDA context, valid until dispose(). */
    devicePointers(): AntDevicePointers {
        return this.addon.command(this.handle, 13) as AntDevicePointers;
    }
}

export class CudaHumanoidBatch extends CudaStep {
    constructor(worldCount: number, scene = humanoidRows()) {
        const model = humanoidModel();
        const rows = new Float32Array(8 * model.motors.length);
        const motors = words(rows);
        model.motors.forEach((m, i) => {
            const o = 8 * i;
            rows[o + 3] = m.gear;
            if (m.frame === "between") {
                motors.set([0xffffffff, m.first, m.last], o + 4);
                rows[o + 7] = m.sign;
            } else {
                rows.set(m.axis, o);
                motors[o + 4] = m.frame === "a" ? m.a : m.b;
            }
        });
        const groups = Uint32Array.from(
            motorGroups().flatMap((group) => {
                const { a, b } = model.motors[group[0]];
                return [a, b, group.length, group[0], group[1] ?? 0, group[2] ?? 0];
            }),
        );
        super(worldCount, scene, { motors, groups, templateReset: true });
    }
    values() {
        return new Float32Array(this.readRows(0).buffer);
    }
    firstWorldContacts() {
        return this.readRows(2, 1);
    }
    lifecycle() {
        return this.readRows(3);
    }
    override reset(mask: Uint32Array) {
        super.reset(mask, new Float32Array());
    }
    setActions(actions: Float32Array) {
        this.addon.command(this.handle, 16, actions);
    }
    applyActions() {
        this.addon.command(this.handle, 17);
    }
    /** Borrowed addresses in the current CUDA context, valid until dispose(). */
    devicePointers(): HumanoidDevicePointers {
        return this.addon.command(this.handle, 13);
    }
}
