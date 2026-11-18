import { BROAD_HEADER, broadphase, broadStride, NO_ID } from "./broadphase";
import { CONTACT_FLOATS, contacts, SHAPE_FLOATS, SHAPE_KIND } from "./contacts";
import { BODY_FLOATS, JOINT_FLOATS, readPose, rotate, type SceneRows } from "./scene";
import { solver } from "./solver";

/** World-major rows as `PhysicsBatch.rows` reads them, as raw 32-bit words. */
export interface BatchRows {
    bodies: Uint32Array;
    joints: Uint32Array;
    contacts: Uint32Array;
    broad: Uint32Array;
}

/** For tests that perturb a stage: rewrites the soft-step WGSL before it compiles. Not part of the
 * package's exports. */
export interface BatchOptions {
    shader?: (code: string) => string;
}

/** Where `encode` may stop within a step, for tests localizing a difference: after this stage of this
 * substep (0-based), and of this graph color for the colored stages if given. */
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
export class PhysicsBatch {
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
    private readonly contactIndex: GPUBuffer;
    private readonly contactColorBound: number;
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
        // A color never repeats a dynamic body, and each pair has a dynamic endpoint.
        // Thus a color has at most this many contacts, even when sharing static ground.
        this.contactColorBound = Array.from({ length: scene.bodyCount }, (_, b) =>
            scene.bodies[b * BODY_FLOATS + 24] > 0 ? 1 : 0,
        ).reduce<number>((sum, n) => sum + n, 0);
        if (scene.dynamicContacts) {
            if (scene.bodyCount > 32 || !this.contactColorBound)
                throw new Error("contact index requires 1–32 bodies and a dynamic endpoint");
            for (let c = 0; c < this.contactCount; c++) {
                const a = scene.contacts[c * CONTACT_FLOATS];
                const b = scene.contacts[c * CONTACT_FLOATS + 1];
                if (
                    !(
                        scene.bodies[a * BODY_FLOATS + 24] > 0 ||
                        scene.bodies[b * BODY_FLOATS + 24] > 0
                    )
                )
                    throw new Error("contact index requires a dynamic endpoint on every pair");
            }
        }
        const indexBytes = scene.dynamicContacts
            ? worldCount * 23 * (this.contactColorBound + 1) * 4
            : 4;
        if (
            Math.max(bodyBytes, jointBytes, contactBytes, indexBytes) >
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
        this.contactIndex = device.createBuffer({
            size: indexBytes,
            usage: GPUBufferUsage.STORAGE,
        });
        const layout = device.createBindGroupLayout({
            entries: [0, 1, 2, 3, 4, 5, 6].map((binding) => ({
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
                this.contactIndex,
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
                    contacts(scene.cachedBoxSphere) +
                    broadphase +
                    `\nconst jointOrder = array<u32, ${jointOrder.length}>(${jointOrder.map((j) => `${j}u`).join(",")});` +
                    fusedColors(
                        scene,
                        this.colorJoints,
                        device.limits.maxComputeWorkgroupsPerDimension,
                    ),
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
            "warmColored",
            "solveColored",
            "relaxColored",
            "restitutionColored",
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
                                contactColorBound: Math.max(1, this.contactColorBound),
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
            if (name.endsWith("Colored"))
                pass.dispatchWorkgroups(
                    Math.min(this.worldCount, this.device.limits.maxComputeWorkgroupsPerDimension),
                    Math.ceil(
                        this.worldCount / this.device.limits.maxComputeWorkgroupsPerDimension,
                    ),
                );
            else if (
                this.broadWords &&
                ["warmContacts", "solveContacts", "relaxContacts", "restitutionContacts"].includes(
                    name,
                )
            )
                pass.dispatchWorkgroups(Math.ceil((this.worldCount * this.contactColorBound) / 64));
            else pass.dispatchWorkgroups(Math.ceil(count / 64));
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
            // Color-specific diagnostic stops retain the old prefix path; ordinary stage
            // stops and all complete steps execute the fused world workgroup.
            if (stop?.color === undefined) {
                dispatch(`${stage}Colored`, this.worldCount);
                return stopped(substep, stage);
            }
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
        if (this.broadWords) {
            dispatch("updateGraph", this.worldCount);
        }
        for (let substep = 0; substep < 4; substep++) {
            dispatch("velocities", this.worldCount * bodyCount);
            if (stopped(substep, "velocities")) return;
            if (coloredStage(substep, "warm", "warmStage", "warmContacts")) return;
            if (coloredStage(substep, "solve", "solveStage", "solveContacts")) return;
            dispatch("positions", this.worldCount * bodyCount);
            if (stopped(substep, "positions")) return;
            if (coloredStage(substep, "relax", "relaxStage", "relaxContacts")) return;
        }
        if (this.contactCount) dispatch("restitutionColored", this.worldCount);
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
        this.contactIndex.destroy();
    }
}

function fusedColors(
    scene: SceneRows,
    joints: Map<number, { offset: number; count: number }>,
    worldStride: number,
): string {
    const values = (xs: number[]) => xs.map((n) => `${n}u`).join(",");
    return /* wgsl */ `
const fusedColors = array<u32, ${scene.colors.length}>(${values(scene.colors)});
const fusedOffsets = array<u32, ${scene.colors.length}>(${values(scene.colors.map((c) => joints.get(c)!.offset))});
const fusedCounts = array<u32, ${scene.colors.length}>(${values(scene.colors.map((c) => joints.get(c)!.count))});
fn coloredWorld(world: u32, lane: u32, mode: u32) {
    for (var c=0u; c<${scene.colors.length}u; c++) {
        let current=fusedColors[c];
        if mode<3u {
            for (var k=lane; k<fusedCounts[c]; k+=64u) {
                let i=world*jointsPerWorld+jointOrder[fusedOffsets[c]+k];
                if mode==0u { warm(i); } else { solve(i,mode==1u); }
            }
        }
        // Joint and contact colors share dynamic-body exclusion. The barrier also
        // preserves the old joint-dispatch-before-contact-dispatch ordering explicitly.
        storageBarrier(); workgroupBarrier();
        if dynamicContacts {
            let start=contactIndexBase(world,current);
            for (var k=lane; k<contactIndex[start]; k+=64u) {
                let i=contactIndex[start+1u+k];
                if mode==0u { warmContact(i); }
                else if mode==3u { restituteContact(i); }
                else { solveContact(i,mode==1u); }
            }
        } else {
            for (var k=lane; k<contactsPerWorld; k+=64u) {
                let i=world*contactsPerWorld+k;
                if i<arrayLength(&contacts) && contacts[i].ids.z==current {
                    if mode==0u { warmContact(i); }
                    else if mode==3u { restituteContact(i); }
                    else { solveContact(i,mode==1u); }
                }
            }
        }
        storageBarrier(); workgroupBarrier();
    }
}
@compute @workgroup_size(64) fn warmColored(@builtin(workgroup_id) group: vec3u, @builtin(local_invocation_index) lane: u32) {
    let world=group.x+group.y*${worldStride}u;
    if world*bodiesPerWorld>=arrayLength(&bodies) { return; }
    coloredWorld(world,lane,0u);
}
@compute @workgroup_size(64) fn solveColored(@builtin(workgroup_id) group: vec3u, @builtin(local_invocation_index) lane: u32) {
    let world=group.x+group.y*${worldStride}u;
    if world*bodiesPerWorld>=arrayLength(&bodies) { return; }
    coloredWorld(world,lane,1u);
}
@compute @workgroup_size(64) fn relaxColored(@builtin(workgroup_id) group: vec3u, @builtin(local_invocation_index) lane: u32) {
    let world=group.x+group.y*${worldStride}u;
    if world*bodiesPerWorld>=arrayLength(&bodies) { return; }
    coloredWorld(world,lane,2u);
}
@compute @workgroup_size(64) fn restitutionColored(@builtin(workgroup_id) group: vec3u, @builtin(local_invocation_index) lane: u32) {
    let world=group.x+group.y*${worldStride}u;
    if world*bodiesPerWorld>=arrayLength(&bodies) { return; }
    coloredWorld(world,lane,3u);
}
`;
}

/** One world's contact lifecycle state before its first step: Box3D's fat AABBs at shape
 * creation, joint colors' bodies, no contacts. */
export function initialBroad(scene: SceneRows, words: number): Uint32Array {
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
