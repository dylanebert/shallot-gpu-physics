import { initialBroad, PhysicsBatch, type StageStop } from "./batch";
import { cartpoleRows } from "./cartpole";
import { CONTACT_FLOATS } from "./contacts";
import { ACTION_COUNT, humanoidActionShader, humanoidRows } from "./humanoid";
import { ragdollRows } from "./ragdoll";
import { BODY_FLOATS, JOINT_FLOATS } from "./scene";

export type { BatchRows, Pose, StageStop } from "./batch";

export { cartpole, spawnCartpole } from "./cartpole";
export {
    applyGo1Targets,
    GO1_FOOT,
    GO1_GROUND_HALF_EXTENT,
    GO1_HOME,
    GO1_KP,
    Go1Batch,
    Go1Plugin,
    go1Model,
    spawnGo1,
} from "./go1";
export {
    ACTION_COUNT,
    applyHumanoidActions,
    HumanoidPlugin,
    humanoidModel,
    spawnHumanoid,
} from "./humanoid";
export { spawnRagdoll } from "./ragdoll";
export { BODY_LAYOUT, colorJoints } from "./scene";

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
    // Each center of mass is at its body's origin.
    bodies[cart+60u] = bodies[cart]; bodies[pole+60u] = bodies[pole]; bodies[pole+61u] = bodies[pole+1u];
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
    constructor(device: GPUDevice, worldCount: number) {
        super(device, worldCount, ragdollRows());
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
