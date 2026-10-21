import { cartpoleRows } from "./cartpole";
import { CONTACT_FLOATS, contacts } from "./contacts";
import { ragdollRows } from "./ragdoll";
import { BODY_FLOATS, JOINT_FLOATS, readPose, type SceneRows } from "./scene";
import { solver } from "./solver";

export { cartpole, spawnCartpole } from "./cartpole";
export { spawnRagdoll } from "./ragdoll";
export { colorJoints } from "./scene";

export interface Pose {
    position: [number, number, number];
    rotation: [number, number, number, number];
}

/** Fixed-scene soft-step batches. Each stage/color dispatch spans every world.
 * No sleeping, continuous collision, or external forces beyond gravity. */
class PhysicsBatch {
    readonly bodies: GPUBuffer;
    readonly joints: GPUBuffer;
    readonly contacts: GPUBuffer;
    private readonly contactCount: number;
    private readonly readback: GPUBuffer;
    private readonly group: GPUBindGroup;
    private readonly pipelines = new Map<string, GPUComputePipeline>();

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
        this.readback = device.createBuffer({
            size: bodyBytes,
            usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
        });
        const layout = device.createBindGroupLayout({
            entries: [0, 1, 2].map((binding) => ({
                binding,
                visibility: GPUShaderStage.COMPUTE,
                buffer: { type: "storage" as const },
            })),
        });
        this.group = device.createBindGroup({
            layout,
            entries: [this.bodies, this.joints, this.contacts].map((buffer, binding) => ({
                binding,
                resource: { buffer },
            })),
        });
        const module = device.createShaderModule({
            code: solver + contacts,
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
                this.pipelines.set(
                    `${entryPoint}/${color}`,
                    device.createComputePipeline({
                        layout: pipelineLayout,
                        compute: { module, entryPoint, constants: { color } },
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
        this.device.queue.writeBuffer(this.bodies, 0, bodies);
        this.device.queue.writeBuffer(this.joints, 0, joints);
        if (contactRows.length) this.device.queue.writeBuffer(this.contacts, 0, contactRows);
    }

    /** Encode one 60 Hz world-step, four substeps, with no readback or wait. */
    encode(encoder: GPUCommandEncoder): void {
        const { bodyCount, jointCount, colors, contactColors } = this.scene;
        const dispatch = (name: string, count: number, color = 0) => {
            const pass = encoder.beginComputePass({ label: `${name}/${color}` });
            pass.setPipeline(this.pipelines.get(`${name}/${color}`)!);
            pass.setBindGroup(0, this.group);
            pass.dispatchWorkgroups(Math.ceil(count / 64));
            pass.end();
        };
        const coloredStage = (joint: string, contact: string) => {
            for (const color of colors) {
                dispatch(joint, this.worldCount * jointCount, color);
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
    }
}

export class CartpoleBatch extends PhysicsBatch {
    constructor(device: GPUDevice, worldCount: number) {
        super(device, worldCount, cartpoleRows());
    }
}

export class RagdollBatch extends PhysicsBatch {
    constructor(device: GPUDevice, worldCount: number) {
        super(device, worldCount, ragdollRows());
    }
}
