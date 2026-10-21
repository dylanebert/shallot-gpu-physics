import { cartpole } from "./cartpole";
import { solver } from "./solver";

export { cartpole, spawnCartpole } from "./cartpole";

const BODY_FLOATS = 40;
const JOINT_FLOATS = 56;

/** Greedy Box3D-style coloring: static endpoints do not occupy a color. */
export function colorJoints(
    endpoints: readonly (readonly [number, number])[],
    dynamic: ReadonlySet<number>,
): number[] {
    const occupied: Set<number>[] = [];
    return endpoints.map(([a, b]) => {
        let color = occupied.findIndex((used) => !used.has(a) && !used.has(b));
        if (color === -1) {
            color = occupied.length;
            occupied.push(new Set());
        }
        if (dynamic.has(a)) occupied[color].add(a);
        if (dynamic.has(b)) occupied[color].add(b);
        return color;
    });
}

export interface Pose {
    position: [number, number, number];
    rotation: [number, number, number, number];
}

/** Fixed-topology cartpole batches. No sleeping, contacts, or external forces yet.
 * Each color/stage is a dispatch spanning every world, not one dispatch per world. */
export class CartpoleBatch {
    readonly bodies: GPUBuffer;
    readonly joints: GPUBuffer;
    private readonly readback: GPUBuffer;
    private readonly group: GPUBindGroup;
    private readonly pipelines = new Map<string, GPUComputePipeline>();
    private readonly colors = colorJoints(
        [
            [0, 1],
            [1, 2],
        ],
        new Set([1, 2]),
    );

    constructor(
        readonly device: GPUDevice,
        readonly worldCount: number,
    ) {
        if (!Number.isSafeInteger(worldCount) || worldCount < 1)
            throw new Error("worldCount must be a positive safe integer");
        const bodyBytes = worldCount * 3 * BODY_FLOATS * 4;
        const jointBytes = worldCount * 2 * JOINT_FLOATS * 4;
        if (
            Math.max(bodyBytes, jointBytes) > device.limits.maxStorageBufferBindingSize ||
            Math.ceil((worldCount * 3) / 64) > device.limits.maxComputeWorkgroupsPerDimension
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
        this.readback = device.createBuffer({
            size: bodyBytes,
            usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
        });
        const layout = device.createBindGroupLayout({
            entries: [0, 1].map((binding) => ({
                binding,
                visibility: GPUShaderStage.COMPUTE,
                buffer: { type: "storage" as const },
            })),
        });
        this.group = device.createBindGroup({
            layout,
            entries: [this.bodies, this.joints].map((buffer, binding) => ({
                binding,
                resource: { buffer },
            })),
        });
        const module = device.createShaderModule({ code: solver, label: "Box3D cartpole stages" });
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
        ]) {
            const colored = entryPoint.endsWith("Stage");
            for (const color of colored ? this.colors : [0]) {
                this.pipelines.set(
                    `${entryPoint}${color}`,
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
        const bodies = new Float32Array(this.worldCount * 3 * BODY_FLOATS);
        const joints = new Float32Array(this.worldCount * 2 * JOINT_FLOATS);
        const ids = new Uint32Array(joints.buffer);
        for (let world = 0; world < this.worldCount; world++) {
            for (let body = 0; body < 3; body++) {
                const o = (world * 3 + body) * BODY_FLOATS;
                bodies[o + 7] = 1;
                bodies[o + 23] = 1;
                if (body === 0) continue;
                const pole = body === 2;
                bodies[o] = pole ? -Math.sin(cartpole.angle) : 0;
                bodies[o + 1] = 2 + (pole ? Math.cos(cartpole.angle) : 0);
                bodies[o + 6] = pole ? Math.sin(cartpole.angle / 2) : 0;
                bodies[o + 7] = pole ? Math.cos(cartpole.angle / 2) : 1;
                const mass = pole ? cartpole.poleMass : cartpole.cartMass;
                const [x, y, z] = pole ? cartpole.poleHalfExtents : cartpole.cartHalfExtents;
                bodies.set(
                    [
                        1 / mass,
                        3 / (mass * (y * y + z * z)),
                        3 / (mass * (x * x + z * z)),
                        3 / (mass * (x * x + y * y)),
                    ],
                    o + 24,
                );
            }
            for (let joint = 0; joint < 2; joint++) {
                const o = (world * 2 + joint) * JOINT_FLOATS;
                ids.set([world * 3 + joint, world * 3 + joint + 1, joint, this.colors[joint]], o);
                if (joint === 0) joints[o + 5] = 2;
                else joints[o + 9] = -1;
                joints[o + 19] = 1;
                joints[o + 15] = 1;
            }
        }
        this.device.queue.writeBuffer(this.bodies, 0, bodies);
        this.device.queue.writeBuffer(this.joints, 0, joints);
    }

    /** Encode one 60 Hz world-step, four substeps, with no readback or wait. */
    encode(encoder: GPUCommandEncoder): void {
        const dispatch = (name: string, count: number, color = 0) => {
            const pass = encoder.beginComputePass({ label: `${name}/${color}` });
            pass.setPipeline(this.pipelines.get(`${name}${color}`)!);
            pass.setBindGroup(0, this.group);
            pass.dispatchWorkgroups(Math.ceil(count / 64));
            pass.end();
        };
        dispatch("prepareBodies", this.worldCount * 3);
        dispatch("prepareJoints", this.worldCount * 2);
        for (let substep = 0; substep < 4; substep++) {
            dispatch("velocities", this.worldCount * 3);
            for (const color of this.colors) dispatch("warmStage", this.worldCount, color);
            for (const color of this.colors) dispatch("solveStage", this.worldCount, color);
            dispatch("positions", this.worldCount * 3);
            for (const color of this.colors) dispatch("relaxStage", this.worldCount, color);
        }
        // Joints have no restitution or contact-impulse store stage; their
        // accumulated impulses already live in the persistent joint rows.
        dispatch("finalize", this.worldCount * 3);
    }

    step(): void {
        const encoder = this.device.createCommandEncoder();
        this.encode(encoder);
        this.device.queue.submit([encoder.finish()]);
    }

    /** World-major, ground/cart/pole order. Do not overlap readbacks. */
    async poses(): Promise<Pose[]> {
        const encoder = this.device.createCommandEncoder();
        encoder.copyBufferToBuffer(this.bodies, 0, this.readback, 0, this.bodies.size);
        this.device.queue.submit([encoder.finish()]);
        await this.readback.mapAsync(GPUMapMode.READ);
        try {
            const rows = new Float32Array(this.readback.getMappedRange());
            return Array.from({ length: this.worldCount * 3 }, (_, i) => {
                const o = i * BODY_FLOATS;
                return {
                    position: [rows[o], rows[o + 1], rows[o + 2]],
                    rotation: [rows[o + 4], rows[o + 5], rows[o + 6], rows[o + 7]],
                };
            });
        } finally {
            this.readback.unmap();
        }
    }

    dispose(): void {
        this.bodies.destroy();
        this.joints.destroy();
        this.readback.destroy();
    }
}
