import { BROAD_HEADER, broadphase, broadStride, NO_ID } from "./broadphase";
import { cartpoleRows } from "./cartpole";
import { CONTACT_FLOATS, contacts, SHAPE_FLOATS, SHAPE_KIND } from "./contacts";
import { ACTION_COUNT, humanoidActionShader, humanoidRows } from "./humanoid";
import { ragdollRows } from "./ragdoll";
import { BODY_FLOATS, JOINT_FLOATS, readPose, rotate, type SceneRows } from "./scene";
import { solver } from "./solver";

export { cartpole, spawnCartpole } from "./cartpole";
export {
    ACTION_COUNT,
    applyHumanoidActions,
    humanoidModel,
    spawnHumanoid,
} from "./humanoid";
export { spawnRagdoll } from "./ragdoll";
export { BODY_LAYOUT, colorJoints } from "./scene";

/** World-major rows as `PhysicsBatch.rows` reads them, as raw 32-bit words. */
export interface BatchRows {
    bodies: Uint32Array;
    joints: Uint32Array;
    contacts: Uint32Array;
    broad: Uint32Array;
}

/** Where `encode` may stop within a step, for tests localizing a difference: after this stage of this
 * substep (0-based), and of this graph color for the colored stages if given. */
/** For tests that perturb a stage: rewrites the soft-step WGSL before it compiles. */
export interface BatchOptions {
    shader?: (code: string) => string;
}

export interface StageStop {
    substep: number;
    stage: "velocities" | "warm" | "solve" | "positions" | "relax";
    color?: number;
}

export interface Pose {
    position: [number, number, number];
    rotation: [number, number, number, number];
}

/** Fixed-scene soft-step batches. Each stage/color dispatch spans every world.
 * No sleeping or continuous collision. */
class PhysicsBatch {
    readonly bodies: GPUBuffer;
    readonly joints: GPUBuffer;
    readonly contacts: GPUBuffer;
    /** One x-force in newtons per world, held over all four substeps. */
    readonly forces: GPUBuffer;
    private readonly shapes: GPUBuffer;
    /** Per-world contact lifecycle state for scenes whose contacts color as they touch. */
    protected readonly broad: GPUBuffer;
    protected readonly broadWords: number;
    private readonly contactCount: number;
    private readonly readback: GPUBuffer;
    private readonly group: GPUBindGroup;
    private readonly pipelines = new Map<string, GPUComputePipeline>();
    private readonly colorJoints = new Map<number, { offset: number; count: number }>();

    constructor(
        readonly device: GPUDevice,
        readonly worldCount: number,
        private readonly scene: SceneRows,
        options: BatchOptions = {},
    ) {
        this.contactCount = scene.contacts.length / CONTACT_FLOATS;
        if (!Number.isSafeInteger(worldCount) || worldCount < 1)
            throw new Error("worldCount must be a positive safe integer");
        const bodyBytes = worldCount * scene.bodyCount * BODY_FLOATS * 4;
        const jointBytes = worldCount * scene.jointCount * JOINT_FLOATS * 4;
        const contactBytes = Math.max(1, worldCount * this.contactCount) * CONTACT_FLOATS * 4;
        if (
            Math.max(bodyBytes, jointBytes, contactBytes) >
                device.limits.maxStorageBufferBindingSize ||
            Math.ceil(
                (worldCount * Math.max(scene.bodyCount, scene.jointCount, this.contactCount)) / 64,
            ) > device.limits.maxComputeWorkgroupsPerDimension
        )
            throw new Error("batch exceeds device limits");
        this.bodies = device.createBuffer({
            size: bodyBytes,
            usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST,
        });
        this.joints = device.createBuffer({
            size: jointBytes,
            usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST,
        });
        this.contacts = device.createBuffer({
            size: contactBytes,
            usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST,
        });
        this.forces = device.createBuffer({
            size: worldCount * 4,
            usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
        });
        this.broadWords = scene.dynamicContacts
            ? broadStride(scene.shapes.length / SHAPE_FLOATS, this.contactCount)
            : 0;
        this.broad = device.createBuffer({
            size: Math.max(16, worldCount * this.broadWords * 4),
            usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST,
        });
        this.shapes = device.createBuffer({
            size: Math.max(16, scene.shapes.byteLength),
            usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
        });
        device.queue.writeBuffer(this.shapes, 0, scene.shapes);
        this.readback = device.createBuffer({
            size: bodyBytes,
            usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
        });
        const layout = device.createBindGroupLayout({
            entries: [0, 1, 2, 3, 4, 5].map((binding) => ({
                binding,
                visibility: GPUShaderStage.COMPUTE,
                buffer: {
                    type: binding === 4 ? ("read-only-storage" as const) : ("storage" as const),
                },
            })),
        });
        this.group = device.createBindGroup({
            layout,
            entries: [
                this.bodies,
                this.joints,
                this.contacts,
                this.forces,
                this.shapes,
                this.broad,
            ].map((buffer, binding) => ({
                binding,
                resource: { buffer },
            })),
        });
        const jointIds = new Uint32Array(scene.joints.buffer);
        const jointOrder: number[] = [];
        for (const color of scene.colors) {
            const offset = jointOrder.length;
            for (let j = 0; j < scene.jointCount; j++)
                if (jointIds[j * JOINT_FLOATS + 3] === color) jointOrder.push(j);
            this.colorJoints.set(color, { offset, count: jointOrder.length - offset });
        }
        const module = device.createShaderModule({
            code: (options.shader ?? ((code: string) => code))(
                solver +
                    contacts +
                    broadphase +
                    `\nconst jointOrder = array<u32, ${jointOrder.length}>(${jointOrder.map((j) => `${j}u`).join(",")});`,
            ),
            label: "Box3D soft-step stages",
        });
        const pipelineLayout = device.createPipelineLayout({ bindGroupLayouts: [layout] });
        for (const entryPoint of [
            "prepareBodies",
            "prepareJoints",
            "velocities",
            "positions",
            "finalize",
            "warmStage",
            "solveStage",
            "relaxStage",
            "prepareContacts",
            "warmContacts",
            "solveContacts",
            "relaxContacts",
            "restitutionContacts",
            "storeContacts",
            ...(scene.dynamicContacts ? ["updatePairs", "updateGraph", "finalizeShapes"] : []),
        ]) {
            const jointColored = entryPoint.endsWith("Stage");
            const contactColored = [
                "warmContacts",
                "solveContacts",
                "relaxContacts",
                "restitutionContacts",
            ].includes(entryPoint);
            const colors = jointColored ? scene.colors : contactColored ? scene.contactColors : [0];
            for (const color of colors) {
                const colorJoints = this.colorJoints.get(color);
                this.pipelines.set(
                    `${entryPoint}/${color}`,
                    device.createComputePipeline({
                        layout: pipelineLayout,
                        compute: {
                            module,
                            entryPoint,
                            constants: {
                                color,
                                jointsPerWorld: scene.jointCount,
                                colorJointCount: colorJoints?.count || 1,
                                colorJointOffset: colorJoints?.offset ?? 0,
                                gravityX: scene.gravity[0],
                                gravityY: scene.gravity[1],
                                gravityZ: scene.gravity[2],
                                bodiesPerWorld: scene.bodyCount,
                                forceBody: scene.bodyCount === 3 ? 1 : 0,
                                shapesPerWorld: Math.max(1, scene.shapes.length / SHAPE_FLOATS),
                                contactsPerWorld: Math.max(1, this.contactCount),
                                dynamicContacts: scene.dynamicContacts ? 1 : 0,
                            },
                        },
                    }),
                );
            }
        }
        this.reset();
    }

    reset(): void {
        const { bodyCount, jointCount } = this.scene;
        const bodies = new Float32Array(this.worldCount * bodyCount * BODY_FLOATS);
        const joints = new Float32Array(this.worldCount * jointCount * JOINT_FLOATS);
        const ids = new Uint32Array(joints.buffer);
        const contactRows = new Uint32Array(this.worldCount * this.contactCount * CONTACT_FLOATS);
        for (let world = 0; world < this.worldCount; world++) {
            contactRows.set(this.scene.contacts, world * this.contactCount * CONTACT_FLOATS);
            for (let c = 0; c < this.contactCount; c++) {
                const o = (world * this.contactCount + c) * CONTACT_FLOATS;
                contactRows[o] += world * bodyCount;
                contactRows[o + 1] += world * bodyCount;
            }
            bodies.set(this.scene.bodies, world * bodyCount * BODY_FLOATS);
            joints.set(this.scene.joints, world * jointCount * JOINT_FLOATS);
            for (let j = 0; j < jointCount; j++) {
                const o = (world * jointCount + j) * JOINT_FLOATS;
                ids[o] += world * bodyCount;
                ids[o + 1] += world * bodyCount;
            }
        }
        this.device.queue.writeBuffer(this.forces, 0, new Float32Array(this.worldCount));
        if (this.broadWords) {
            const template = initialBroad(this.scene, this.broadWords);
            const broad = new Uint32Array(this.worldCount * this.broadWords);
            for (let world = 0; world < this.worldCount; world++)
                broad.set(template, world * this.broadWords);
            this.device.queue.writeBuffer(this.broad, 0, broad);
        }
        this.device.queue.writeBuffer(this.bodies, 0, bodies);
        this.device.queue.writeBuffer(this.joints, 0, joints);
        if (contactRows.length) this.device.queue.writeBuffer(this.contacts, 0, contactRows);
    }

    /** Encode one 60 Hz world-step, four substeps, with no readback or wait. */
    encode(
        encoder: GPUCommandEncoder,
        timestamps?: (stage: string) => GPUComputePassTimestampWrites,
        stop?: StageStop,
    ): void {
        const { bodyCount, jointCount, colors, contactColors } = this.scene;
        const dispatch = (name: string, count: number, color = 0) => {
            const pass = encoder.beginComputePass({
                label: `${name}/${color}`,
                timestampWrites: timestamps?.(name),
            });
            pass.setPipeline(this.pipelines.get(`${name}/${color}`)!);
            pass.setBindGroup(0, this.group);
            pass.dispatchWorkgroups(Math.ceil(count / 64));
            pass.end();
        };
        // A stage hook for tests: true once the stop's stage has been encoded.
        const stopped = (substep: number, stage: StageStop["stage"], color?: number) =>
            stop !== undefined &&
            stop.substep === substep &&
            stop.stage === stage &&
            (stop.color === undefined || stop.color === color);
        const coloredStage = (
            substep: number,
            stage: StageStop["stage"],
            joint: string,
            contact: string,
        ) => {
            for (const color of colors) {
                const count = this.colorJoints.get(color)!.count;
                if (count) dispatch(joint, this.worldCount * count, color);
                if (contactColors.includes(color))
                    dispatch(contact, this.worldCount * this.contactCount, color);
                if (stop?.color !== undefined && stopped(substep, stage, color)) return true;
            }
            return stop?.color === undefined && stopped(substep, stage);
        };
        dispatch("prepareBodies", this.worldCount * bodyCount);
        dispatch("prepareJoints", this.worldCount * jointCount);
        if (this.broadWords) dispatch("updatePairs", this.worldCount);
        if (this.contactCount) dispatch("prepareContacts", this.worldCount * this.contactCount);
        if (this.broadWords) dispatch("updateGraph", this.worldCount);
        for (let substep = 0; substep < 4; substep++) {
            dispatch("velocities", this.worldCount * bodyCount);
            if (stopped(substep, "velocities")) return;
            if (coloredStage(substep, "warm", "warmStage", "warmContacts")) return;
            if (coloredStage(substep, "solve", "solveStage", "solveContacts")) return;
            dispatch("positions", this.worldCount * bodyCount);
            if (stopped(substep, "positions")) return;
            if (coloredStage(substep, "relax", "relaxStage", "relaxContacts")) return;
        }
        for (const color of contactColors)
            dispatch("restitutionContacts", this.worldCount * this.contactCount, color);
        if (this.contactCount) dispatch("storeContacts", this.worldCount * this.contactCount);
        // Joint impulses are accumulated directly in their persistent rows.
        dispatch("finalize", this.worldCount * bodyCount);
        if (this.broadWords)
            dispatch("finalizeShapes", (this.worldCount * this.scene.shapes.length) / SHAPE_FLOATS);
    }

    step(): void {
        const encoder = this.device.createCommandEncoder();
        this.encode(encoder);
        this.device.queue.submit([encoder.finish()]);
    }

    /** World-major body rows, including velocities and poses. Do not overlap readbacks. */
    async values(): Promise<Float32Array> {
        const encoder = this.device.createCommandEncoder();
        encoder.copyBufferToBuffer(this.bodies, 0, this.readback, 0, this.bodies.size);
        this.device.queue.submit([encoder.finish()]);
        await this.readback.mapAsync(GPUMapMode.READ);
        try {
            return new Float32Array(this.readback.getMappedRange()).slice();
        } finally {
            this.readback.unmap();
        }
    }

    /** Every world's body, joint, contact and contact lifecycle rows, the state one step reads
     * besides forces. Lifecycle rows are empty for scenes whose contacts keep their colors. */
    async rows(): Promise<BatchRows> {
        const buffers = [this.bodies, this.joints, this.contacts, this.broad];
        const sizes = [
            this.bodies.size,
            this.joints.size,
            this.worldCount * this.contactCount * CONTACT_FLOATS * 4,
            this.worldCount * this.broadWords * 4,
        ];
        const readback = this.device.createBuffer({
            size: Math.max(
                4,
                sizes.reduce((a, b) => a + b, 0),
            ),
            usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
        });
        const encoder = this.device.createCommandEncoder();
        let offset = 0;
        buffers.forEach((buffer, i) => {
            if (sizes[i]) encoder.copyBufferToBuffer(buffer, 0, readback, offset, sizes[i]);
            offset += sizes[i];
        });
        this.device.queue.submit([encoder.finish()]);
        await readback.mapAsync(GPUMapMode.READ);
        const words = new Uint32Array(readback.getMappedRange().slice(0));
        readback.destroy();
        const [bodies, joints, contacts, broad] = sizes.map((size, i) => {
            const start = sizes.slice(0, i).reduce((a, b) => a + b, 0) / 4;
            return words.slice(start, start + size / 4);
        });
        return { bodies, joints, contacts, broad };
    }

    /** World-major poses, in scene body order. */
    async poses(): Promise<Pose[]> {
        const rows = await this.values();
        return Array.from({ length: this.worldCount * this.scene.bodyCount }, (_, i) =>
            readPose(rows, i * BODY_FLOATS),
        );
    }

    dispose(): void {
        this.bodies.destroy();
        this.joints.destroy();
        this.contacts.destroy();
        this.readback.destroy();
        this.forces.destroy();
        this.shapes.destroy();
        this.broad.destroy();
    }
}

export class CartpoleBatch extends PhysicsBatch {
    /** Device-written vec4f per world: cart x, pole angle about +z, x velocity, angular velocity. */
    readonly resetStates: GPUBuffer;
    /** Device-written u32 per world; nonzero selects a world. encodeReset does not clear it. */
    readonly resetMask: GPUBuffer;
    private readonly resetPipeline: GPUComputePipeline;
    private readonly resetGroup: GPUBindGroup;
    private readonly templates: GPUBuffer[];

    constructor(device: GPUDevice, worldCount: number) {
        const scene = cartpoleRows();
        super(device, worldCount, scene);
        const storage = (size: number) =>
            device.createBuffer({ size, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
        this.resetStates = storage(worldCount * 16);
        this.resetMask = storage(worldCount * 4);
        this.templates = [storage(scene.bodies.byteLength), storage(scene.joints.byteLength)];
        device.queue.writeBuffer(this.templates[0], 0, scene.bodies);
        device.queue.writeBuffer(this.templates[1], 0, scene.joints);
        const module = device.createShaderModule({
            code: `
@group(0) @binding(0) var<storage, read_write> bodies: array<f32>;
@group(0) @binding(1) var<storage, read_write> joints: array<u32>;
@group(0) @binding(2) var<storage, read> states: array<vec4f>;
@group(0) @binding(3) var<storage, read> mask: array<u32>;
@group(0) @binding(4) var<storage, read> initialBodies: array<f32>;
@group(0) @binding(5) var<storage, read> initialJoints: array<u32>;
@compute @workgroup_size(64) fn resetWorlds(@builtin(global_invocation_id) id: vec3u) {
    let w = id.x;
    if w >= arrayLength(&mask) { return; }
    if mask[w] == 0u { return; }
    let s = states[w];
    let base = w * ${3 * BODY_FLOATS}u;
    for (var i=0u; i<${3 * BODY_FLOATS}u; i++) { bodies[base+i] = initialBodies[i]; }
    let cart = base + ${BODY_FLOATS}u;
    let pole = cart + ${BODY_FLOATS}u;
    bodies[cart] = s.x; bodies[cart+8u] = s.z;
    bodies[pole] = s.x-0.5*sin(s.y); bodies[pole+1u] = 1.0+0.5*cos(s.y);
    bodies[pole+6u] = sin(0.5*s.y); bodies[pole+7u] = cos(0.5*s.y);
    bodies[pole+8u] = s.z-0.5*cos(s.y)*s.w;
    bodies[pole+9u] = -0.5*sin(s.y)*s.w; bodies[pole+14u] = s.w;
    let jb = w * ${2 * JOINT_FLOATS}u;
    for (var i=0u; i<${2 * JOINT_FLOATS}u; i++) { joints[jb+i] = initialJoints[i]; }
    for (var j=0u; j<2u; j++) {
        joints[jb+j*${JOINT_FLOATS}u] += w*3u;
        joints[jb+j*${JOINT_FLOATS}u+1u] += w*3u;
    }
}`,
        });
        this.resetPipeline = device.createComputePipeline({
            layout: "auto",
            compute: { module, entryPoint: "resetWorlds" },
        });
        this.resetGroup = device.createBindGroup({
            layout: this.resetPipeline.getBindGroupLayout(0),
            entries: [
                this.bodies,
                this.joints,
                this.resetStates,
                this.resetMask,
                ...this.templates,
            ].map((buffer, binding) => ({ binding, resource: { buffer } })),
        });
    }

    /** Reset selected worlds from device state before or after stepping, without readback.
     * Unselected rows and all forces are untouched; selected joint impulses are cleared. */
    encodeReset(encoder: GPUCommandEncoder): void {
        const pass = encoder.beginComputePass({ label: "cartpole subset reset" });
        pass.setPipeline(this.resetPipeline);
        pass.setBindGroup(0, this.resetGroup);
        pass.dispatchWorkgroups(Math.ceil(this.worldCount / 64));
        pass.end();
    }

    override dispose(): void {
        super.dispose();
        this.resetStates.destroy();
        this.resetMask.destroy();
        for (const buffer of this.templates) buffer.destroy();
    }
}

export class RagdollBatch extends PhysicsBatch {
    constructor(device: GPUDevice, worldCount: number, options?: BatchOptions) {
        super(device, worldCount, ragdollRows(), options);
    }
}

/** Playground's HumanoidWalk model translated onto Box3D; see `spawnHumanoid`. */
export class HumanoidBatch extends PhysicsBatch {
    /** Device-written f32 actions per world, in humanoid.xml's actuator order, clamped to ±1
     * and held until rewritten. Each step's motor torques come from them. */
    readonly actions: GPUBuffer;
    /** Device-written u32 per world; nonzero selects a world. encodeReset does not clear it. */
    readonly resetMask: GPUBuffer;
    private readonly actionPipeline: GPUComputePipeline;
    private readonly actionGroup: GPUBindGroup;
    private readonly resetPipeline: GPUComputePipeline;
    private readonly resetGroup: GPUBindGroup;
    private readonly template: GPUBuffer;

    constructor(device: GPUDevice, worldCount: number) {
        const scene = humanoidRows();
        super(device, worldCount, scene);
        const storage = (size: number) =>
            device.createBuffer({ size, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
        this.actions = storage(worldCount * ACTION_COUNT * 4);
        this.resetMask = storage(worldCount * 4);
        const broad = initialBroad(scene, this.broadWords);
        // One world's bodies, joints, contacts and lifecycle words, in that order.
        const sections = [scene.bodies, scene.joints, scene.contacts, broad].map(
            (rows) => new Uint32Array(rows.buffer, rows.byteOffset, rows.length),
        );
        const starts = sections.map((_, k) =>
            sections.slice(0, k).reduce((n, r) => n + r.length, 0),
        );
        const template = new Uint32Array(starts[3] + broad.length);
        sections.forEach((rows, k) => {
            template.set(rows, starts[k]);
        });
        this.template = storage(template.byteLength);
        device.queue.writeBuffer(this.template, 0, template);
        this.actionPipeline = device.createComputePipeline({
            layout: "auto",
            compute: {
                module: device.createShaderModule({
                    code: humanoidActionShader(),
                    label: "humanoid motors",
                }),
                entryPoint: "applyActions",
            },
        });
        this.actionGroup = device.createBindGroup({
            layout: this.actionPipeline.getBindGroupLayout(0),
            entries: [this.bodies, this.actions].map((buffer, binding) => ({
                binding,
                resource: { buffer },
            })),
        });
        const { bodyCount, jointCount } = scene;
        const contactCount = scene.contacts.length / CONTACT_FLOATS;
        const module = device.createShaderModule({
            label: "humanoid subset reset",
            code: /* wgsl */ `
@group(0) @binding(0) var<storage, read_write> bodies: array<u32>;
@group(0) @binding(1) var<storage, read_write> joints: array<u32>;
@group(0) @binding(2) var<storage, read_write> contacts: array<u32>;
@group(0) @binding(3) var<storage, read_write> broad: array<u32>;
@group(0) @binding(4) var<storage, read> mask: array<u32>;
@group(0) @binding(5) var<storage, read> initial: array<u32>;
@compute @workgroup_size(64) fn resetWorlds(@builtin(global_invocation_id) id: vec3u) {
    let w = id.x;
    if w >= arrayLength(&mask) { return; }
    if mask[w] == 0u { return; }
    let offset = w * ${bodyCount}u;
    let b = w * ${bodyCount * BODY_FLOATS}u;
    for (var i = 0u; i < ${bodyCount * BODY_FLOATS}u; i++) { bodies[b + i] = initial[i]; }
    let j = w * ${jointCount * JOINT_FLOATS}u;
    for (var i = 0u; i < ${jointCount * JOINT_FLOATS}u; i++) {
        joints[j + i] = initial[${starts[1]}u + i] + select(0u, offset, i % ${JOINT_FLOATS}u < 2u);
    }
    let c = w * ${contactCount * CONTACT_FLOATS}u;
    for (var i = 0u; i < ${contactCount * CONTACT_FLOATS}u; i++) {
        contacts[c + i] = initial[${starts[2]}u + i] + select(0u, offset, i % ${CONTACT_FLOATS}u < 2u);
    }
    let s = w * ${this.broadWords}u;
    for (var i = 0u; i < ${this.broadWords}u; i++) { broad[s + i] = initial[${starts[3]}u + i]; }
}`,
        });
        this.resetPipeline = device.createComputePipeline({
            layout: "auto",
            compute: { module, entryPoint: "resetWorlds" },
        });
        this.resetGroup = device.createBindGroup({
            layout: this.resetPipeline.getBindGroupLayout(0),
            entries: [
                this.bodies,
                this.joints,
                this.contacts,
                this.broad,
                this.resetMask,
                this.template,
            ].map((buffer, binding) => ({ binding, resource: { buffer } })),
        });
    }

    /** Encode one 60 Hz step: this step's motor torques from `actions`, then the soft step. */
    override encode(
        encoder: GPUCommandEncoder,
        timestamps?: (stage: string) => GPUComputePassTimestampWrites,
        stop?: StageStop,
    ): void {
        this.encodeActions(encoder, timestamps?.("applyActions"));
        super.encode(encoder, timestamps, stop);
    }

    /** Encode only the motors: each body row's torque lanes from `actions` and its rotation. */
    encodeActions(
        encoder: GPUCommandEncoder,
        timestampWrites?: GPUComputePassTimestampWrites,
    ): void {
        const pass = encoder.beginComputePass({ label: "applyActions/0", timestampWrites });
        pass.setPipeline(this.actionPipeline);
        pass.setBindGroup(0, this.actionGroup);
        pass.dispatchWorkgroups(Math.ceil(this.worldCount / 64));
        pass.end();
    }

    /** Return selected worlds to the default pose, at rest and with no contacts, without
     * readback. Unselected worlds' rows and all actions are untouched. */
    encodeReset(encoder: GPUCommandEncoder): void {
        const pass = encoder.beginComputePass({ label: "humanoid subset reset" });
        pass.setPipeline(this.resetPipeline);
        pass.setBindGroup(0, this.resetGroup);
        pass.dispatchWorkgroups(Math.ceil(this.worldCount / 64));
        pass.end();
    }

    /** Per-world contact lifecycle words; word 2 is nonzero once a contact overflowed Box3D's colors. */
    async lifecycle(): Promise<Uint32Array> {
        return (await this.rows()).broad;
    }

    override dispose(): void {
        super.dispose();
        this.actions.destroy();
        this.resetMask.destroy();
        this.template.destroy();
    }
}

/** One world's contact lifecycle state before its first step: Box3D's fat AABBs at shape
 * creation, joint colors' bodies, no contacts. */
function initialBroad(scene: SceneRows, words: number): Uint32Array {
    const state = new Uint32Array(words);
    const floats = new Float32Array(state.buffer);
    const shapeCount = scene.shapes.length / SHAPE_FLOATS;
    const contactCount = scene.contacts.length / CONTACT_FLOATS;
    const shapeIds = new Uint32Array(scene.shapes.buffer, scene.shapes.byteOffset);
    const jointIds = new Uint32Array(scene.joints.buffer, scene.joints.byteOffset);
    const dynamic = (body: number) => scene.bodies[body * BODY_FLOATS + 24] > 0;
    for (let j = 0; j < scene.jointCount; j++) {
        const [a, b, , color] = jointIds.subarray(j * JOINT_FLOATS, j * JOINT_FLOATS + 4);
        for (const body of [a, b]) if (dynamic(body)) state[4 + color] |= 1 << body;
    }
    const speculative = 0.02;
    for (let s = 0; s < shapeCount; s++) {
        const o = s * SHAPE_FLOATS;
        const body = shapeIds[o] * BODY_FLOATS;
        const p = scene.bodies.subarray(body, body + 3);
        const q = Array.from(scene.bodies.subarray(body + 4, body + 8));
        const center = rotate(q, scene.bodies.subarray(body + 52, body + 55));
        const origin = [0, 1, 2].map((k) => p[k] - center[k]);
        let lower: number[], upper: number[];
        if (shapeIds[o + 1] === SHAPE_KIND.box) {
            // A static box: its rotated extents, inflated by the speculative distance twice.
            const ext = scene.shapes.subarray(o + 8, o + 11);
            const axes = [rotate(q, [1, 0, 0]), rotate(q, [0, 1, 0]), rotate(q, [0, 0, 1])];
            const half = [0, 1, 2].map((k) =>
                axes.reduce((sum, axis, i) => sum + Math.abs(axis[k]) * ext[i], 0),
            );
            lower = origin.map((v, k) => v - half[k] - 2 * speculative);
            upper = origin.map((v, k) => v + half[k] + 2 * speculative);
        } else {
            const r = scene.shapes[o + 7],
                margin = scene.shapes[o + 11];
            const p1 = rotate(q, scene.shapes.subarray(o + 4, o + 7)).map((v, k) => v + origin[k]);
            const p2 = rotate(q, scene.shapes.subarray(o + 8, o + 11)).map((v, k) => v + origin[k]);
            lower = p1.map((v, k) => Math.min(v, p2[k]) - r - speculative - margin);
            upper = p1.map((v, k) => Math.max(v, p2[k]) + r + speculative + margin);
        }
        floats.set(lower, BROAD_HEADER + 8 * s);
        floats.set(upper, BROAD_HEADER + 8 * s + 4);
    }
    const rows = BROAD_HEADER + 8 * shapeCount + contactCount;
    state.fill(NO_ID, rows, rows + contactCount);
    return state;
}
