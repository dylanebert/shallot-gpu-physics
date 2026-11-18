// Model parameters from MuJoCo Playground d59156e0, Go1 feet-only MJCF (Apache-2.0).
import {
    applyTorque,
    Body,
    BodyType,
    Hulls,
    type Plugin,
    RevoluteJoint,
    recoverResource,
    Shape,
    ShapeKind,
    Transform,
    type World,
} from "@dylanebert/shallot";
import {
    getAngularVelocity,
    PhysicsWorldDefinition,
    StandardPhysicsPlugin,
    SyncPhysicsConstraintsSystem,
    SyncPhysicsSystem,
    setMassData,
} from "@dylanebert/shallot/standard/physics";
import { initialBroad, PhysicsBatch, type StageStop } from "./batch";
import { NO_ID } from "./broadphase";
import { CONTACT_FLOATS, SHAPE_FLOATS, SHAPE_KIND } from "./contacts";
import { axisAngle, conjugate, invert, qmul, rotate, twistAngle, UP } from "./humanoid";
import { BODY_FLOATS, colorJoints, JOINT_FLOATS, type SceneRows } from "./scene";

type V3 = [number, number, number];
type Q4 = [number, number, number, number];
type HingeClass = "abduction" | "hip" | "knee";
type BodyData = [
    name: string,
    parent: number,
    offset: V3,
    center: V3,
    principalFrame: Q4,
    moments: V3,
    mass: number,
    hinge?: HingeClass,
];
// Inertial frame quaternions are in MJCF order, wxyz. Body indices are in actuator order after the trunk.
const data: BodyData[] = [
    [
        "trunk",
        -1,
        [0, 0, 0.445],
        [0.0223, 0.002, -0.0005],
        [-0.00342088, 0.705204, 0.000106698, 0.708996],
        [0.0716565, 0.0630105, 0.0168101],
        5.204,
    ],
    [
        "FR_hip",
        0,
        [0.1881, -0.04675, 0],
        [-0.0049166, 0.00762615, -0.00008865],
        [0.507341, 0.514169, 0.495027, 0.482891],
        [0.000734064, 0.000468438, 0.000398719],
        0.68,
        "abduction",
    ],
    [
        "FR_thigh",
        1,
        [0, -0.08, 0],
        [-0.00304722, 0.019315, -0.0305004],
        [0.65243, -0.0272313, 0.0775126, 0.753383],
        [0.00478717, 0.00460903, 0.000709268],
        1.009,
        "hip",
    ],
    [
        "FR_calf",
        2,
        [0, 0, -0.213],
        [0.00429862, 0.000976676, -0.146197],
        [0.691246, 0.00357467, 0.00511118, 0.722592],
        [0.00149767, 0.00148468, 0.0000358427],
        0.195862,
        "knee",
    ],
    [
        "FL_hip",
        0,
        [0.1881, 0.04675, 0],
        [-0.0049166, -0.00762615, -0.00008865],
        [0.482891, 0.495027, 0.514169, 0.507341],
        [0.000734064, 0.000468438, 0.000398719],
        0.68,
        "abduction",
    ],
    [
        "FL_thigh",
        4,
        [0, 0.08, 0],
        [-0.00304722, -0.019315, -0.0305004],
        [0.753383, 0.0775126, -0.0272313, 0.65243],
        [0.00478717, 0.00460903, 0.000709268],
        1.009,
        "hip",
    ],
    [
        "FL_calf",
        5,
        [0, 0, -0.213],
        [0.00429862, 0.000976676, -0.146197],
        [0.691246, 0.00357467, 0.00511118, 0.722592],
        [0.00149767, 0.00148468, 0.0000358427],
        0.195862,
        "knee",
    ],
    [
        "RR_hip",
        0,
        [-0.1881, -0.04675, 0],
        [0.0049166, 0.00762615, -0.00008865],
        [0.495027, 0.482891, 0.507341, 0.514169],
        [0.000734064, 0.000468438, 0.000398719],
        0.68,
        "abduction",
    ],
    [
        "RR_thigh",
        7,
        [0, -0.08, 0],
        [-0.00304722, 0.019315, -0.0305004],
        [0.65243, -0.0272313, 0.0775126, 0.753383],
        [0.00478717, 0.00460903, 0.000709268],
        1.009,
        "hip",
    ],
    [
        "RR_calf",
        8,
        [0, 0, -0.213],
        [0.00429862, 0.000976676, -0.146197],
        [0.691246, 0.00357467, 0.00511118, 0.722592],
        [0.00149767, 0.00148468, 0.0000358427],
        0.195862,
        "knee",
    ],
    [
        "RL_hip",
        0,
        [-0.1881, 0.04675, 0],
        [0.0049166, -0.00762615, -0.00008865],
        [0.514169, 0.507341, 0.482891, 0.495027],
        [0.000734064, 0.000468438, 0.000398719],
        0.68,
        "abduction",
    ],
    [
        "RL_thigh",
        10,
        [0, 0.08, 0],
        [-0.00304722, -0.019315, -0.0305004],
        [0.753383, 0.0775126, -0.0272313, 0.65243],
        [0.00478717, 0.00460903, 0.000709268],
        1.009,
        "hip",
    ],
    [
        "RL_calf",
        11,
        [0, 0, -0.213],
        [0.00429862, 0.000976676, -0.146197],
        [0.691246, 0.00357467, 0.00511118, 0.722592],
        [0.00149767, 0.00148468, 0.0000358427],
        0.195862,
        "knee",
    ],
];

const hinges = {
    abduction: { axis: [1, 0, 0], range: [-0.863, 0.863], frictionLoss: 0.3, maxForce: 23.7 },
    hip: { axis: [0, 1, 0], range: [-0.686, 4.501], frictionLoss: 0.3, maxForce: 23.7 },
    knee: { axis: [0, 1, 0], range: [-2.818, -0.888], frictionLoss: 1, maxForce: 35.55 },
} as const;

export const GO1_HOME = [0.1, 0.9, -1.8, -0.1, 0.9, -1.8, 0.1, 0.9, -1.8, -0.1, 0.9, -1.8] as const;
export const GO1_ARMATURE = 0.005;
export const GO1_KP = 35;
export const GO1_KD = 0.5;
export const GO1_FOOT = { center: [0, 0, -0.213], radius: 0.023, friction: 0.6 } as const;

/** Body frames stay MJCF-local; only the root transform changes from z-up to y-up. */
export function go1Model() {
    const bodies: { position: V3; rotation: Q4 }[] = [];
    return data.map(([name, parent, offset, center, [w, x, y, z], moments, mass, kind], i) => {
        const hinge = kind ? hinges[kind] : undefined;
        const parentPose = bodies[parent];
        const position: V3 = parentPose
            ? ([0, 1, 2].map(
                  (k) => parentPose.position[k] + rotate(parentPose.rotation, offset)[k],
              ) as V3)
            : [0, 0.278, 0];
        const rotation = hinge
            ? qmul(parentPose.rotation, axisAngle(hinge.axis, GO1_HOME[i - 1]))
            : UP;
        bodies.push({ position, rotation });
        const norm = Math.hypot(w, x, y, z);
        const principalFrame = [x / norm, y / norm, z / norm, w / norm];
        const axes = [
            rotate(principalFrame, [1, 0, 0]),
            rotate(principalFrame, [0, 1, 0]),
            rotate(principalFrame, [0, 0, 1]),
        ];
        const inertia = axes.map((_, row) =>
            axes.map(
                (__, col) =>
                    axes.reduce((v, axis, k) => v + moments[k] * axis[row] * axis[col], 0) +
                    (hinge ? GO1_ARMATURE * hinge.axis[row] * hinge.axis[col] : 0),
            ),
        );
        // Box3D's revolute angle is wrapped to ±pi. Subtract the midpoint from
        // its measured angle and limits; targets remain in MJCF coordinates.
        const midpoint = hinge ? (hinge.range[0] + hinge.range[1]) / 2 : 0;
        return {
            name,
            parent,
            offset,
            center,
            mass,
            inertia,
            position,
            rotation,
            hinge,
            midpoint,
            foot: kind === "knee",
        };
    });
}

const PendingMass = {
    create: () => ({
        composed: false,
        pending: [] as { entity: number; body: ReturnType<typeof go1Model>[number] }[],
    }),
};

export const Go1Plugin: Plugin = {
    name: "Go1",
    dependencies: [StandardPhysicsPlugin],
    recovery(world) {
        world.resource(PendingMass).composed = true;
        return recoverResource(PendingMass)(world);
    },
    systems: [
        {
            name: "go1-mass",
            group: "fixed",
            after: [SyncPhysicsSystem],
            before: [SyncPhysicsConstraintsSystem],
            update(world) {
                const { pending } = world.resource(PendingMass);
                const vec = ([x, y, z]: readonly number[]) => ({ x, y, z });
                for (const { entity, body } of pending) {
                    const [cx, cy, cz] = body.inertia.map(vec);
                    setMassData(world, entity, {
                        mass: body.mass,
                        center: vec(body.center),
                        inertia: { cx, cy, cz },
                    });
                }
                pending.length = 0;
            },
        },
    ],
};

/** Spawn the feet-only collision model; returns ground, trunk, and limbs in MJCF order. */
export function spawnGo1(world: World, groundHalfExtent = GO1_GROUND_HALF_EXTENT): number[] {
    const state = world.resource(PendingMass);
    if (!state.composed) throw new Error("spawnGo1 requires Go1Plugin");
    const definition = world.resource(PhysicsWorldDefinition);
    definition.gravity = { x: 0, y: -9.81, z: 0 };
    definition.enableContinuous = false;
    definition.contactRecycleDistance = 0;
    const ground = world.create();
    world.add(ground, Transform, { translation: [0, -1, 0] });
    world.add(ground, Body);
    world.add(ground, Shape, {
        geometry: world.resource(Hulls).add({
            name: "go1 ground",
            halfExtents: [groundHalfExtent, 1, groundHalfExtent],
        }),
        friction: GO1_FOOT.friction,
        filterCategoryLow: 1,
        filterCategoryHigh: 0,
        filterMaskLow: 2,
        filterMaskHigh: 0,
    });
    const model = go1Model();
    const entities = [
        ground,
        ...model.map((body) => {
            const entity = world.create();
            world.add(entity, Transform, { translation: body.position, rotation: body.rotation });
            world.add(entity, Body, { type: BodyType.Dynamic, enableSleep: 0 });
            if (body.foot)
                world.add(entity, Shape, {
                    kind: ShapeKind.Sphere,
                    sphereCenter: [...GO1_FOOT.center],
                    radius: GO1_FOOT.radius,
                    friction: GO1_FOOT.friction,
                    filterCategoryLow: 2,
                    filterCategoryHigh: 0,
                    filterMaskLow: 1,
                    filterMaskHigh: 0,
                });
            state.pending.push({ entity, body });
            return entity;
        }),
    ];
    for (const joint of go1Joints(model)) {
        world.add(world.create(), RevoluteJoint, {
            a: entities[joint.a],
            b: entities[joint.b],
            localAnchorA: joint.anchorA,
            localAnchorB: joint.anchorB,
            localRotationA: joint.frameA,
            localRotationB: joint.frameB,
            enableLimit: 1,
            lowerAngle: joint.lower,
            upperAngle: joint.upper,
        });
    }
    return entities;
}

export const GO1_GROUND_HALF_EXTENT = 50;
const dot = (a: readonly number[], b: readonly number[]) => a.reduce((s, x, i) => s + x * b[i], 0);
const clamp = (x: number, limit: number) => Math.min(limit, Math.max(-limit, x));

/** Axial mobility for the child and parent, ignoring other constraints. */
function axialMobility(body: ReturnType<typeof go1Model>[number], rotation: Q4, axis: V3) {
    const localAxis = rotate(conjugate(rotation), axis);
    return dot(
        localAxis,
        invert(body.inertia).map((row) => dot(row, localAxis)),
    );
}

function appliedTorque(drive: number, speed: number, mobility: number, loss: number) {
    // Integrate the isolated axis with constant drive and passive coefficients.
    // Friction chooses the bounded force that brings this estimate closest to rest.
    const k = mobility / 60;
    const decay = Math.exp(-GO1_KD * k);
    const response = (1 - decay) / GO1_KD;
    const friction = clamp(drive + (decay * speed) / response, loss);
    return (response * (drive - friction) + (decay - 1) * speed) / k;
}

/** Frame-sampled drive with an isolated-axis estimate for damping and friction loss. */
export function go1Torques(
    rotations: readonly Q4[],
    angularVelocities: readonly V3[],
    targets: ArrayLike<number>,
): V3[] {
    const model = go1Model();
    const torques = model.map(() => [0, 0, 0] as V3);
    for (const [i, joint] of go1Joints(model).entries()) {
        const a = joint.a - 1,
            b = joint.b - 1;
        const hinge = model[b].hinge!;
        const qa = qmul(rotations[a], joint.frameA);
        const qb = qmul(rotations[b], joint.frameB);
        const axis = rotate(qa, [0, 0, 1]);
        const angle = twistAngle(qmul(conjugate(qa), qb)) + model[b].midpoint;
        const speed = dot(
            axis,
            angularVelocities[b].map((v, k) => v - angularVelocities[a][k]),
        );
        const target = Math.min(hinge.range[1], Math.max(hinge.range[0], targets[i]));
        const drive = clamp(GO1_KP * (target - angle), hinge.maxForce);
        const mobility =
            axialMobility(model[a], rotations[a], axis) +
            axialMobility(model[b], rotations[b], axis);
        const torque = appliedTorque(drive, speed, mobility, hinge.frictionLoss);
        for (let k = 0; k < 3; k++) {
            torques[a][k] -= torque * axis[k];
            torques[b][k] += torque * axis[k];
        }
    }
    return torques;
}

/** Apply device-equivalent targets to the spawned model before a fixed step. */
export function applyGo1Targets(
    world: World,
    entities: readonly number[],
    targets: ArrayLike<number>,
): void {
    const t = world.storage(Transform);
    const dynamic = entities.slice(1);
    const rotations = dynamic.map(
        (e): Q4 => [
            t.rotation.x.get(e),
            t.rotation.y.get(e),
            t.rotation.z.get(e),
            t.rotation.w.get(e),
        ],
    );
    const velocities = dynamic.map((e): V3 => {
        const v = getAngularVelocity(world, e);
        return v ? [v.x, v.y, v.z] : [0, 0, 0];
    });
    go1Torques(rotations, velocities, targets).forEach(([x, y, z], i) => {
        applyTorque(world, entities[i + 1], { x, y, z });
    });
}

/** Device targets are radians in MJCF actuator order (one row of 12 per world). */
export function go1TargetShader(): string {
    const model = go1Model();
    const joints = go1Joints(model);
    const fl = (x: number) => Math.fround(x).toPrecision(9);
    const q = (xs: Q4) => `vec4f(${xs.map(fl).join(",")})`;
    return /* wgsl */ `
@group(0) @binding(0) var<storage, read_write> bodies: array<vec4f>;
@group(0) @binding(1) var<storage, read> targets: array<f32>;
fn quat(a: vec4f,b: vec4f) -> vec4f {
    return vec4f(a.w*b.xyz+b.w*a.xyz+cross(a.xyz,b.xyz),a.w*b.w-dot(a.xyz,b.xyz));
}
fn rotate(q: vec4f, v: vec3f) -> vec3f { return v+2.0*cross(q.xyz,cross(q.xyz,v)+q.w*v); }
fn mobility(o: u32, axis: vec3f) -> f32 {
    let q = bodies[o+1u];
    let u = rotate(vec4f(-q.xyz,q.w),axis);
    return dot(u,mat3x3f(bodies[o+10u].xyz,bodies[o+11u].xyz,bodies[o+12u].xyz)*u);
}
@compute @workgroup_size(64) fn applyTargets(@builtin(global_invocation_id) id: vec3u) {
    let world = id.x;
    if world >= arrayLength(&targets)/12u { return; }
    let base = world*${model.length + 1}u;
    let stride = ${BODY_FLOATS / 4}u;
    var torque: array<vec3f, ${model.length + 1}>;
${joints
    .map((joint, i) => {
        const body = model[joint.b - 1];
        const hinge = body.hinge!;
        return `    {
        let a = (base+${joint.a}u)*stride;
        let b = (base+${joint.b}u)*stride;
        let qa = quat(bodies[a+1u],${q(joint.frameA)});
        let qb = quat(bodies[b+1u],${q(joint.frameB)});
        let rel = quat(vec4f(-qa.xyz,qa.w),qb);
        let sign = select(-1.0,1.0,rel.w>=0.0);
        let angle = 2.0*atan2(sign*rel.z,abs(rel.w))+${fl(body.midpoint)};
        let axis = rotate(qa,vec3f(0,0,1));
        let speed = dot(axis,bodies[b+3u].xyz-bodies[a+3u].xyz);
        let goal = clamp(targets[world*12u+${i}u],${fl(hinge.range[0])},${fl(hinge.range[1])});
        let drive = clamp(${fl(GO1_KP)}*(goal-angle),-${fl(hinge.maxForce)},${fl(hinge.maxForce)});
        let k = (mobility(a,axis)+mobility(b,axis))/60.0;
        let decay = exp(-${fl(GO1_KD)}*k);
        let response = (1.0-decay)/${fl(GO1_KD)};
        let loss = clamp(drive+decay*speed/response,-${fl(hinge.frictionLoss)},${fl(hinge.frictionLoss)});
        let t = axis*(response*(drive-loss)+(decay-1.0)*speed)/k;
        torque[${joint.a}] -= t;
        torque[${joint.b}] += t;
    }`;
    })
    .join("\n")}
    for (var i=1u; i<${model.length + 1}u; i++) { bodies[(base+i)*stride+14u] = vec4f(torque[i],0); }
}`;
}
const identity: Q4 = [0, 0, 0, 1];

export function go1Joints(model = go1Model()) {
    return model.slice(1).map((body, i) => {
        const hinge = body.hinge!;
        // Revolute frames use local +Z as the hinge axis.
        const frameB = hinge.axis[0] ? axisAngle([0, 1, 0], Math.PI / 2) : UP;
        return {
            a: body.parent + 1,
            b: i + 2,
            anchorA: body.offset,
            anchorB: [0, 0, 0] as V3,
            frameA: qmul(axisAngle(hinge.axis, body.midpoint), frameB),
            frameB,
            lower: hinge.range[0] - body.midpoint,
            upper: hinge.range[1] - body.midpoint,
        };
    });
}

export class Go1Batch extends PhysicsBatch {
    readonly targets: GPUBuffer;
    readonly resetMask: GPUBuffer;
    /** Four vec4f per dynamic body: origin, quaternion xyzw, center velocity, angular velocity. */
    readonly resetStates: GPUBuffer;
    private readonly template: GPUBuffer;
    private readonly drive: [GPUComputePipeline, GPUBindGroup];
    private readonly resetWorlds: [GPUComputePipeline, GPUBindGroup];

    constructor(device: GPUDevice, worldCount: number, groundHalfExtent = GO1_GROUND_HALF_EXTENT) {
        const scene = go1Rows(groundHalfExtent);
        super(device, worldCount, scene);
        const storage = (size: number) =>
            device.createBuffer({ size, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
        const { bodyCount, jointCount } = scene;
        this.targets = storage(worldCount * jointCount * 4);
        device.queue.writeBuffer(
            this.targets,
            0,
            Float32Array.from(
                { length: worldCount * jointCount },
                (_, i) => GO1_HOME[i % jointCount],
            ),
        );
        this.resetMask = storage(worldCount * 4);
        this.resetStates = storage(worldCount * (bodyCount - 1) * 64);
        const initial = [
            scene.bodies,
            scene.joints,
            scene.contacts,
            initialBroad(scene, this.broadWords),
        ];
        const offsets = initial.map((_, i) =>
            initial.slice(0, i).reduce((n, data) => n + data.byteLength, 0),
        );
        this.template = storage(initial.reduce((n, data) => n + data.byteLength, 0));
        initial.forEach((data, i) => {
            device.queue.writeBuffer(this.template, offsets[i], data);
        });
        const pipeline = (
            label: string,
            code: string,
            entryPoint: string,
            buffers: GPUBuffer[],
        ): [GPUComputePipeline, GPUBindGroup] => {
            const p = device.createComputePipeline({
                label,
                layout: "auto",
                compute: { module: device.createShaderModule({ label, code }), entryPoint },
            });
            return [
                p,
                device.createBindGroup({
                    layout: p.getBindGroupLayout(0),
                    entries: buffers.map((buffer, binding) => ({ binding, resource: { buffer } })),
                }),
            ];
        };
        this.drive = pipeline("Go1 targets", go1TargetShader(), "applyTargets", [
            this.bodies,
            this.targets,
        ]);
        const resetBuffers = [this.bodies, this.joints, this.contacts, this.broad];
        const strides = [BODY_FLOATS, JOINT_FLOATS, CONTACT_FLOATS, this.broadWords];
        this.resetWorlds = pipeline(
            "Go1 subset reset",
            /* wgsl */ `
${resetBuffers.map((_, i) => `@group(0) @binding(${i}) var<storage, read_write> rows${i}: array<u32>;`).join("\n")}
@group(0) @binding(4) var<storage, read> mask: array<u32>;
@group(0) @binding(5) var<storage, read> initial: array<u32>;
@group(0) @binding(6) var<storage, read> states: array<vec4f>;
@compute @workgroup_size(64) fn resetWorlds(@builtin(global_invocation_id) id: vec3u) {
    let w = id.x;
    if w >= arrayLength(&mask) { return; }
    if mask[w] == 0u { return; }
${initial
    .map(
        (data, i) => `    for (var i=0u; i<${data.length}u; i++) {
        rows${i}[w*${data.length}u+i] = initial[${offsets[i] / 4}u+i]${i === 1 || i === 2 ? ` + select(0u,w*${bodyCount}u,i%${strides[i]}u<2u)` : ""};
    }`,
    )
    .join("\n")}
    for (var b=1u; b<${bodyCount}u; b++) {
        let s = 4u*(w*${bodyCount - 1}u+b-1u);
        let o = ${BODY_FLOATS}u*(w*${bodyCount}u+b);
        let p = states[s].xyz;
        let q = states[s+1u];
        let c = vec3f(bitcast<f32>(rows0[o+52u]),bitcast<f32>(rows0[o+53u]),bitcast<f32>(rows0[o+54u]));
        let center = p+c+2.0*cross(q.xyz,cross(q.xyz,c)+q.w*c);
        for (var k=0u; k<3u; k++) {
            rows0[o+k] = bitcast<u32>(center[k]);
            rows0[o+60u+k] = bitcast<u32>(p[k]);
            rows0[o+8u+k] = bitcast<u32>(states[s+2u][k]);
            rows0[o+12u+k] = bitcast<u32>(states[s+3u][k]);
        }
        for (var k=0u; k<4u; k++) { rows0[o+4u+k] = bitcast<u32>(q[k]); }
    }
}`,
            "resetWorlds",
            [...resetBuffers, this.resetMask, this.template, this.resetStates],
        );
    }

    private dispatch(
        encoder: GPUCommandEncoder,
        [pipeline, group]: [GPUComputePipeline, GPUBindGroup],
        timestampWrites?: GPUComputePassTimestampWrites,
    ): void {
        const pass = encoder.beginComputePass({ timestampWrites });
        pass.setPipeline(pipeline);
        pass.setBindGroup(0, group);
        pass.dispatchWorkgroups(Math.ceil(this.worldCount / 64));
        pass.end();
    }

    encodeTargets(
        encoder: GPUCommandEncoder,
        timestampWrites?: GPUComputePassTimestampWrites,
    ): void {
        this.dispatch(encoder, this.drive, timestampWrites);
    }

    override encode(
        encoder: GPUCommandEncoder,
        timestamps?: (stage: string) => GPUComputePassTimestampWrites,
        stop?: StageStop,
    ): void {
        this.encodeTargets(encoder, timestamps?.("applyTargets"));
        super.encode(encoder, timestamps, stop);
    }

    encodeReset(encoder: GPUCommandEncoder): void {
        this.dispatch(encoder, this.resetWorlds);
    }

    override dispose(): void {
        super.dispose();
        for (const buffer of [this.targets, this.resetMask, this.resetStates, this.template])
            buffer.destroy();
    }
}

export function go1Rows(groundHalfExtent = GO1_GROUND_HALF_EXTENT): SceneRows {
    const model = go1Model();
    const definitions = go1Joints(model);
    const bodyCount = model.length + 1;
    const jointCount = definitions.length;
    const bodies = new Float32Array(bodyCount * BODY_FLOATS);
    bodies.set([0, -1, 0, 0, ...identity]);
    bodies.set([0, -1, 0], 60);
    model.forEach((body, i) => {
        const o = (i + 1) * BODY_FLOATS;
        const offset = rotate(body.rotation, body.center);
        bodies.set(
            body.position.map((p, k) => p + offset[k]),
            o,
        );
        bodies.set(body.rotation, o + 4);
        bodies[o + 23] = 1;
        bodies[o + 24] = 1 / body.mass;
        const inv = invert(body.inertia);
        for (let col = 0; col < 3; col++)
            for (let row = 0; row < 3; row++) bodies[o + 40 + 4 * col + row] = inv[row][col];
        bodies.set(body.center, o + 52);
        bodies.set(body.position, o + 60);
    });
    const colors = colorJoints(
        definitions.map(({ a, b }) => [a, b]),
        new Set(model.map((_, i) => i + 1)),
    );
    const joints = new Float32Array(jointCount * JOINT_FLOATS);
    const jointIds = new Uint32Array(joints.buffer);
    definitions.forEach((joint, i) => {
        const o = i * JOINT_FLOATS;
        jointIds.set([joint.a, joint.b, 1, colors[i]], o);
        joints.set(joint.anchorA, o + 4);
        joints.set(joint.anchorB, o + 8);
        joints.set(joint.frameA, o + 12);
        joints.set(joint.frameB, o + 16);
        // Zero hertz disables the spring; a nonzero damping ratio keeps soft() finite.
        joints.set([0, 1, 0, 1], o + 56);
        joints.set([joint.lower, joint.upper, 0, 0], o + 60);
    });
    const feet = model.flatMap((body, i) => (body.foot ? [i + 1] : []));
    const shapes = new Float32Array((feet.length + 1) * SHAPE_FLOATS);
    const shapeIds = new Uint32Array(shapes.buffer);
    shapeIds.set([0, SHAPE_KIND.box]);
    shapes.set([groundHalfExtent, 1, groundHalfExtent], 8);
    const contacts = new Uint32Array(feet.length * CONTACT_FLOATS);
    const materials = new Float32Array(contacts.buffer);
    feet.forEach((body, i) => {
        const s = (i + 1) * SHAPE_FLOATS;
        shapeIds.set([body, SHAPE_KIND.sphere], s);
        // Box3D 3362633 src/shape.c:27–75: sphere margin is 1/8 radius, capped at 0.05 m.
        const margin = Math.min(0.05, 0.125 * GO1_FOOT.radius);
        shapes.set([...GO1_FOOT.center, GO1_FOOT.radius, ...GO1_FOOT.center, margin], s + 4);
        const c = i * CONTACT_FLOATS;
        contacts.set([0, body, NO_ID, 0, 0, i + 1, 0, 0], c);
        materials[c + 8] = GO1_FOOT.friction;
    });
    // Box3D tries color 22 first for static contacts. Each foot is on a
    // different dynamic body and no joint occupies that color, so no foot
    // can fall back to a lower color, even as contacts end and restart.
    const contactColors = [22];
    if (colors.includes(22)) throw new Error("Go1 joints must leave color 22 free");
    return {
        gravity: [0, -9.81, 0],
        bodyCount,
        jointCount,
        bodies,
        joints,
        contacts,
        shapes,
        colors: [...new Set([...colors, ...contactColors])].sort((a, b) => a - b),
        contactColors,
        dynamicContacts: true,
    };
}
