// The port held to upstream Box3D one step at a time: the port's own rows before each step load
// box3d-oracle's step lane, and the port's rows after it are compared with upstream's result.
import {
    type Aabb,
    openStepOracle,
    type StepOracle,
    type StepResult,
    type StepScene,
    type StepState,
} from "box3d-oracle/bin/step.ts";
import type { BatchRows } from "../src";
import { BROAD_HEADER } from "../src/broadphase";
import { cartpole } from "../src/cartpole";
import { CONTACT_FLOATS, SHAPE_FLOATS } from "../src/contacts";
import { bones, normalized, radians } from "../src/ragdoll";
import { BODY_FLOATS, JOINT_FLOATS, type SceneRows } from "../src/scene";

/** The Box3D Shallot's kernel equals and the port follows. */
export const BOX3D_SHA = "336263320469e5e9febfe18697ab562488f7e97a";

type V3 = [number, number, number];
const f = Math.fround;
const identity: [number, number, number, number] = [0, 0, 0, 1];
const step = { timeStep: 1 / 60, subStepCount: 4 };

/** spawnCartpole as Box3D definitions. */
export function cartpoleScene(): StepScene {
    const { angle, cartHalfExtents, poleRadius: r, cartMass, poleMass } = cartpole;
    return {
        world: { gravity: [...cartpole.gravity], ...step },
        bodies: [
            { type: "static", position: [0, 0, 0], rotation: identity },
            { type: "dynamic", position: [0, 1, 0], rotation: identity },
            {
                type: "dynamic",
                position: [-0.5 * Math.sin(angle), 1 + 0.5 * Math.cos(angle), 0],
                rotation: [0, 0, Math.sin(angle / 2), Math.cos(angle / 2)],
            },
        ],
        shapes: [
            {
                body: 1,
                kind: "box",
                halfExtents: [...cartHalfExtents],
                density: cartMass / (8 * 0.2 * 0.1 * 0.15),
            },
            {
                body: 2,
                kind: "capsule",
                center1: [0, -0.5, 0],
                center2: [0, 0.5, 0],
                radius: r,
                density: poleMass / (Math.PI * r ** 2 * (1 + (4 * r) / 3)),
            },
        ],
        joints: [
            {
                kind: "prismatic",
                bodyA: 0,
                bodyB: 1,
                localFrameA: { p: [0, 1, 0], q: identity },
                enableLimit: true,
                lowerTranslation: -cartpole.limit,
                upperTranslation: cartpole.limit,
            },
            { kind: "revolute", bodyA: 1, bodyB: 2, localFrameB: { p: [0, -0.5, 0], q: identity } },
        ],
    };
}

/** spawnRagdoll as Box3D definitions: ground, then human.c's bones and joints. */
export function ragdollScene(): StepScene {
    return {
        world: { gravity: [0, -10, 0], ...step },
        bodies: [
            { type: "static", position: [0, -1, 0], rotation: identity },
            ...bones.map((bone) => ({
                type: "dynamic" as const,
                position: [bone.refP[0], f(2 + f(bone.refP[1])), bone.refP[2]] as V3,
                rotation: bone.refQ,
            })),
        ],
        shapes: [
            { body: 0, kind: "box", halfExtents: [20, 1, 20], density: 1000 },
            ...bones.map((bone, i) => ({
                body: i + 1,
                kind: "capsule" as const,
                center1: bone.cap1,
                center2: bone.cap2,
                radius: bone.radius,
                density: 1000,
                rollingResistance: 0.2,
                groupIndex: bone.negGroup ? -1 : 0,
            })),
        ],
        joints: [
            ...bones.slice(1).map((bone, i) => {
                const base = {
                    bodyA: bone.parent + 1,
                    bodyB: i + 2,
                    localFrameA: { p: bone.lfaP!, q: normalized(bone.lfaQ!) },
                    localFrameB: { p: bone.lfbP!, q: normalized(bone.lfbQ!) },
                    enableSpring: true,
                    hertz: 1,
                    dampingRatio: 0.7,
                    enableMotor: true,
                    maxMotorTorque: f(f(bone.friction) * 5),
                };
                const [lower, upper] = bone.twistDeg!.map(radians);
                return bone.joint === "revolute"
                    ? {
                          ...base,
                          kind: "revolute" as const,
                          enableLimit: true,
                          lowerAngle: lower,
                          upperAngle: upper,
                      }
                    : {
                          ...base,
                          kind: "spherical" as const,
                          enableConeLimit: true,
                          coneAngle: radians(bone.swingDeg!),
                          enableTwistLimit: true,
                          lowerTwistAngle: lower,
                          upperTwistAngle: upper,
                      };
            }),
            { kind: "filter", bodyA: 7, bodyB: 9 },
        ],
    };
}

const NONE = 0xffffffff;
/** The port's joint rows' warm-start impulses in box3d-oracle's JOINT_IMPULSES order, by row kind. */
const JOINT_LANES: Record<number, number[]> = {
    // Prismatic: perpendicular (linear.xy), angular (angular.xyz), no spring or motor, limits (bounds.xy).
    0: [40, 41, 44, 45, 46, -1, -1, 72, 73],
    // Revolute: linear.xyz, perpendicular (angular.xy), spring.x, motor.x, limits (bounds.xy).
    1: [40, 41, 42, 44, 45, 64, 68, 72, 73],
    // Spherical: linear.xyz, spring.xyz, motor.xyz, twist limits (bounds.xy), swing (bounds.z).
    2: [40, 41, 42, 64, 65, 66, 68, 69, 70, 72, 73, 74],
    3: [],
};

/** One world's rows as views. */
function worldRows(scene: SceneRows, rows: BatchRows, world: number) {
    const contactCount = scene.contacts.length / CONTACT_FLOATS;
    const shapeCount = scene.shapes.length / SHAPE_FLOATS;
    const stride =
        rows.broad.length / Math.max(1, rows.bodies.length / BODY_FLOATS / scene.bodyCount);
    const slice = (words: Uint32Array, size: number) =>
        words.subarray(world * size, (world + 1) * size);
    const bodies = slice(rows.bodies, scene.bodyCount * BODY_FLOATS);
    const joints = slice(rows.joints, scene.jointCount * JOINT_FLOATS);
    const contacts = slice(rows.contacts, contactCount * CONTACT_FLOATS);
    const broad = scene.dynamicContacts ? slice(rows.broad, stride) : new Uint32Array(0);
    return {
        bodies: new Float32Array(bodies.buffer, bodies.byteOffset, bodies.length),
        joints,
        jointFloats: new Float32Array(joints.buffer, joints.byteOffset, joints.length),
        contacts,
        contactFloats: new Float32Array(contacts.buffer, contacts.byteOffset, contacts.length),
        broad,
        broadFloats: new Float32Array(broad.buffer, broad.byteOffset, broad.length),
        contactCount,
        shapeCount,
    };
}

function liveContacts(r: ReturnType<typeof worldRows>) {
    const live: number[] = [];
    for (let c = 0; c < r.contactCount; c++)
        if (r.contacts[c * CONTACT_FLOATS + 6] & 1) live.push(c);
    return live.sort(
        (a, b) => r.contacts[a * CONTACT_FLOATS + 7] - r.contacts[b * CONTACT_FLOATS + 7],
    );
}

/** The step lane's state from one world's rows. `forces` is the port's per-world x-force on its
 * force body; scenes without contact lifecycle rows carry no shapes, so their fat AABBs come from
 * upstream's previous result and touch no pair, since the only shapes are joined. */
export function portState(
    scene: SceneRows,
    rows: BatchRows,
    world: number,
    force: number,
    previousFat: Aabb[],
): StepState {
    const r = worldRows(scene, rows, world);
    const forceBody = scene.bodyCount === 3 ? 1 : -1;
    const bodies = Array.from({ length: scene.bodyCount }, (_, i) => {
        const b = r.bodies.subarray(i * BODY_FLOATS, (i + 1) * BODY_FLOATS);
        return {
            center: [b[0], b[1], b[2]] as V3,
            rotation: [b[4], b[5], b[6], b[7]] as [number, number, number, number],
            linearVelocity: [b[8], b[9], b[10]] as V3,
            angularVelocity: [b[12], b[13], b[14]] as V3,
            force: [i === forceBody ? force : 0, 0, 0] as V3,
            torque: [b[56], b[57], b[58]] as V3,
        };
    });
    const joints = Array.from({ length: scene.jointCount }, (_, j) =>
        JOINT_LANES[r.joints[j * JOINT_FLOATS + 2]].map((lane) =>
            lane < 0 ? 0 : r.jointFloats[j * JOINT_FLOATS + lane],
        ),
    );
    if (!scene.dynamicContacts)
        return { bodies, joints, fatAabbs: previousFat, pool: { next: 0, free: [] }, contacts: [] };
    const fat = (s: number): Aabb => {
        const o = BROAD_HEADER + 8 * s;
        return {
            lower: [r.broadFloats[o], r.broadFloats[o + 1], r.broadFloats[o + 2]],
            upper: [r.broadFloats[o + 4], r.broadFloats[o + 5], r.broadFloats[o + 6]],
        };
    };
    const stack = BROAD_HEADER + 8 * r.shapeCount;
    return {
        bodies,
        joints,
        fatAabbs: Array.from({ length: r.shapeCount }, (_, s) => fat(s)),
        pool: { next: r.broad[0], free: Array.from(r.broad.subarray(stack, stack + r.broad[1])) },
        contacts: liveContacts(r).map((c) => {
            const o = c * CONTACT_FLOATS;
            const w = r.contacts,
                x = r.contactFloats;
            const touching = (w[o + 6] & 2) !== 0;
            return {
                id: w[o + 7],
                shapeA: w[o + 4],
                shapeB: w[o + 5],
                touching,
                color: w[o + 2] === NONE ? -1 : w[o + 2],
                points: touching
                    ? Array.from({ length: w[o + 3] }, (_, k) => ({
                          featureId: x[o + 52 + 16 * k + 13],
                          normalImpulse: x[o + 52 + 16 * k + 12],
                      }))
                    : [],
                frictionImpulse: [x[o + 44], x[o + 45], x[o + 46]] as V3,
                twistImpulse: x[o + 47],
                rollingImpulse: [x[o + 48], x[o + 49], x[o + 50]] as V3,
            };
        }),
    };
}

/** Largest error per quantity, relative to the larger of one and upstream's magnitude. */
export type Errors = Record<string, number>;

export class StepMismatch extends Error {}

/** Compares the port's rows after a step with upstream's result: discrete state exactly,
 * continuous state into `errors`. */
export function compare(
    scene: SceneRows,
    rows: BatchRows,
    world: number,
    result: StepResult,
    errors: Errors,
): void {
    const r = worldRows(scene, rows, world);
    const track = (name: string, port: ArrayLike<number>, box3d: ArrayLike<number>, sign = 1) => {
        for (let k = 0; k < box3d.length; k++) {
            const e = Math.abs(sign * port[k] - box3d[k]) / Math.max(1, Math.abs(box3d[k]));
            if (!(e <= (errors[name] ?? 0))) errors[name] = Number.isNaN(e) ? Infinity : e;
        }
    };
    const exact = (name: string, port: unknown, box3d: unknown) => {
        if (JSON.stringify(port) !== JSON.stringify(box3d))
            throw new StepMismatch(
                `${name}: port ${JSON.stringify(port)}, Box3D ${JSON.stringify(box3d)}`,
            );
    };
    result.bodies.forEach((b, i) => {
        const row = r.bodies.subarray(i * BODY_FLOATS, (i + 1) * BODY_FLOATS);
        if (row[24] === 0) return;
        const q = row.subarray(4, 8);
        const sign =
            q[0] * b.rotation[0] +
                q[1] * b.rotation[1] +
                q[2] * b.rotation[2] +
                q[3] * b.rotation[3] <
            0
                ? -1
                : 1;
        track("body center", row.subarray(0, 3), b.center);
        track("body rotation", q, b.rotation, sign);
        track("body linear velocity", row.subarray(8, 11), b.linearVelocity);
        track("body angular velocity", row.subarray(12, 15), b.angularVelocity);
    });
    result.joints.forEach((j, i) => {
        const o = i * JOINT_FLOATS;
        exact(`joint ${i} color`, r.joints[o + 3], j.color);
        const lanes = JOINT_LANES[r.joints[o + 2]];
        track(
            `joint impulses`,
            lanes.map((lane) => (lane < 0 ? 0 : r.jointFloats[o + lane])),
            j.impulses,
        );
    });
    if (!scene.dynamicContacts) {
        exact("contacts", [], result.contacts);
        return;
    }
    const stack = BROAD_HEADER + 8 * r.shapeCount;
    exact(
        "contact id pool",
        { next: r.broad[0], free: Array.from(r.broad.subarray(stack, stack + r.broad[1])) },
        result.pool,
    );
    result.fatAabbs.forEach((a, s) => {
        const o = BROAD_HEADER + 8 * s;
        track(
            "fat AABB",
            [...r.broadFloats.subarray(o, o + 3), ...r.broadFloats.subarray(o + 4, o + 7)],
            [...a.lower, ...a.upper],
        );
    });
    const live = liveContacts(r);
    exact(
        "contact pairs",
        live.map((c) => [
            r.contacts[c * CONTACT_FLOATS + 7],
            r.contacts[c * CONTACT_FLOATS + 4],
            r.contacts[c * CONTACT_FLOATS + 5],
        ]),
        result.contacts.map((c) => [c.id, c.shapeA, c.shapeB]),
    );
    result.contacts.forEach((c, k) => {
        const o = live[k] * CONTACT_FLOATS;
        const w = r.contacts,
            x = r.contactFloats;
        const touching = (w[o + 6] & 2) !== 0;
        exact(`contact ${c.id} touching`, touching, c.touching);
        exact(`contact ${c.id} color`, w[o + 2] === NONE ? -1 : w[o + 2], c.color);
        const m = c.manifold;
        exact(`contact ${c.id} point count`, touching ? w[o + 3] : 0, m?.points.length ?? 0);
        if (!m) return;
        exact(
            `contact ${c.id} feature ids`,
            Array.from({ length: w[o + 3] }, (_, p) => x[o + 52 + 16 * p + 13]),
            m.points.map((p) => p.featureId),
        );
        track("contact normal", x.subarray(o + 12, o + 15), m.normal);
        m.points.forEach((p, k) => {
            const po = o + 52 + 16 * k;
            track("contact anchor A", x.subarray(po, po + 3), p.anchorA);
            track("contact anchor B", x.subarray(po + 4, po + 7), p.anchorB);
            track("contact separation", [x[po + 14]], [p.separation]);
            track("contact normal impulse", [x[po + 12]], [p.normalImpulse]);
            track("contact total normal impulse", [x[po + 9]], [p.totalNormalImpulse]);
        });
        track("contact friction impulse", x.subarray(o + 44, o + 47), m.frictionImpulse);
        track("contact twist impulse", [x[o + 47]], [m.twistImpulse]);
        track("contact rolling impulse", x.subarray(o + 48, o + 51), m.rollingImpulse);
        track(
            "contact materials",
            [x[o + 8], x[o + 9], x[o + 10]],
            [m.friction, m.rollingResistance, m.restitution],
        );
    });
}

/** Box3D's mass properties against the port's body rows. */
export function compareMass(scene: SceneRows, oracle: StepOracle, errors: Errors): void {
    oracle.mass.forEach((m, i) => {
        const row = scene.bodies.subarray(i * BODY_FLOATS, (i + 1) * BODY_FLOATS);
        const track = (port: ArrayLike<number>, box3d: ArrayLike<number>) => {
            for (let k = 0; k < box3d.length; k++) {
                const e = Math.abs(port[k] - box3d[k]) / Math.max(1, Math.abs(box3d[k]));
                errors["body mass"] = Math.max(errors["body mass"] ?? 0, e);
            }
        };
        track([row[24]], [m.invMass]);
        track(row.subarray(52, 55), m.localCenter);
        m.invInertiaLocal.forEach((column, c) => {
            track(row.subarray(40 + 4 * c, 43 + 4 * c), column);
        });
    });
}

export { openStepOracle };
