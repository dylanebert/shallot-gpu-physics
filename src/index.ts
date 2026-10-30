import { cartpoleRows } from "./cartpole";
import { CONTACT_FLOATS, contacts } from "./contacts";
import { ragdollRows } from "./ragdoll";
import { BODY_FLOATS, JOINT_FLOATS, readPose, type SceneRows } from "./scene";
import { solver } from "./solver";

export { cartpole, spawnCartpole } from "./cartpole";
export { spawnRagdoll } from "./ragdoll";
export { BODY_LAYOUT, colorJoints } from "./scene";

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
    private readonly contactCount: number;
    private readonly readback: GPUBuffer;
    private readonly group: GPUBindGroup;
    private readonly pipelines = new Map<string, GPUComputePipeline>();
    private readonly colorJoints = new Map<number, { offset: number; count: number }>();

    constructor(
        readonly device: GPUDevice,
        readonly worldCount: number,
        private readonly scene: SceneRows,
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
            usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
        });
        this.contacts = device.createBuffer({
            size: contactBytes,
            usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
        });
        this.forces = device.createBuffer({
            size: worldCount * 4,
            usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
        });
        this.readback = device.createBuffer({
            size: bodyBytes,
            usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
        });
        const layout = device.createBindGroupLayout({
            entries: [0, 1, 2, 3].map((binding) => ({
                binding,
                visibility: GPUShaderStage.COMPUTE,
                buffer: { type: "storage" as const },
            })),
        });
        this.group = device.createBindGroup({
            layout,
            entries: [this.bodies, this.joints, this.contacts, this.forces].map(
                (buffer, binding) => ({
                    binding,
                    resource: { buffer },
                }),
            ),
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
            code:
                solver +
                contacts +
                `\nconst jointOrder = array<u32, ${jointOrder.length}>(${jointOrder.map((j) => `${j}u`).join(",")});`,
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
        this.device.queue.writeBuffer(this.bodies, 0, bodies);
        this.device.queue.writeBuffer(this.joints, 0, joints);
        if (contactRows.length) this.device.queue.writeBuffer(this.contacts, 0, contactRows);
    }

    /** Encode one 60 Hz world-step, four substeps, with no readback or wait. */
    encode(
        encoder: GPUCommandEncoder,
        timestamps?: (stage: string) => GPUComputePassTimestampWrites,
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
        const coloredStage = (joint: string, contact: string) => {
            for (const color of colors) {
                const count = this.colorJoints.get(color)!.count;
                if (count) dispatch(joint, this.worldCount * count, color);
                if (contactColors.includes(color))
                    dispatch(contact, this.worldCount * this.contactCount, color);
            }
        };
        dispatch("prepareBodies", this.worldCount * bodyCount);
        dispatch("prepareJoints", this.worldCount * jointCount);
        if (this.contactCount) dispatch("prepareContacts", this.worldCount * this.contactCount);
        for (let substep = 0; substep < 4; substep++) {
            dispatch("velocities", this.worldCount * bodyCount);
            coloredStage("warmStage", "warmContacts");
            coloredStage("solveStage", "solveContacts");
            dispatch("positions", this.worldCount * bodyCount);
            coloredStage("relaxStage", "relaxContacts");
        }
        for (const color of contactColors)
            dispatch("restitutionContacts", this.worldCount * this.contactCount, color);
        if (this.contactCount) dispatch("storeContacts", this.worldCount * this.contactCount);
        // Joint impulses are accumulated directly in their persistent rows.
        dispatch("finalize", this.worldCount * bodyCount);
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
    constructor(device: GPUDevice, worldCount: number) {
        super(device, worldCount, ragdollRows());
    }
}
