// The port held to upstream Box3D one step at a time: the port's own rows before each step load
// box3d-oracle's step lane, and the port's rows after it are compared with upstream's result.
import {
    type Aabb,
    type Bound,
    type Bounds,
    CACHE_WORDS,
    JOINT_IMPULSES,
    openStepOracle,
    rotationAngle,
    type StepOracle,
    type StepResult,
    type StepScene,
    type StepState,
    tolerance as spreadTolerance,
} from "box3d-oracle/bin/step.ts";
import type { BatchRows } from "../src";
import { BROAD_HEADER } from "../src/broadphase";
import { cartpole } from "../src/cartpole";
import { CONTACT_FLOATS, SHAPE_FLOATS, SHAPE_KIND } from "../src/contacts";
import { GO1_FOOT, GO1_GROUND_HALF_EXTENT, go1Joints, go1Model } from "../src/go1";
import { humanoidModel, parts } from "../src/humanoid";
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

/** spawnHumanoid as Box3D definitions: ground, then each part's geoms and hinge groups. */
export function go1Scene(): StepScene {
    const model = go1Model();
    return {
        world: { gravity: [0, -9.81, 0], timeStep: 1 / 60, subStepCount: 4 },
        bodies: [
            { type: "static", position: [0, -1, 0], rotation: [0, 0, 0, 1] },
            ...model.map((b) => ({
                type: "dynamic" as const,
                position: b.position,
                rotation: b.rotation,
                massData: {
                    mass: b.mass,
                    center: b.center,
                    inertia: [
                        b.inertia[0][0],
                        b.inertia[0][1],
                        b.inertia[0][2],
                        b.inertia[1][1],
                        b.inertia[1][2],
                        b.inertia[2][2],
                    ] as [number, number, number, number, number, number],
                },
            })),
        ],
        shapes: [
            {
                body: 0,
                kind: "box",
                halfExtents: [GO1_GROUND_HALF_EXTENT, 1, GO1_GROUND_HALF_EXTENT],
                friction: GO1_FOOT.friction,
                categoryBits: 1n,
                maskBits: 2n,
            },
            ...model.flatMap((b, i) =>
                b.foot
                    ? [
                          {
                              body: i + 1,
                              kind: "sphere" as const,
                              center: [...GO1_FOOT.center] as [number, number, number],
                              radius: GO1_FOOT.radius,
                              friction: GO1_FOOT.friction,
                              categoryBits: 2n,
                              maskBits: 1n,
                          },
                      ]
                    : [],
            ),
        ],
        joints: go1Joints(model).map((j) => ({
            kind: "revolute",
            bodyA: j.a,
            bodyB: j.b,
            localFrameA: { p: j.anchorA, q: j.frameA },
            localFrameB: { p: j.anchorB, q: j.frameB },
            enableLimit: true,
            lowerAngle: j.lower,
            upperAngle: j.upper,
            enableSpring: true,
            hertz: j.hertz,
            dampingRatio: j.dampingRatio,
            enableMotor: true,
            maxMotorTorque: j.maxMotorTorque,
        })),
    };
}

export function humanoidScene(): StepScene {
    const model = humanoidModel();
    const floor = 1n;
    return {
        world: { gravity: [0, -9.81, 0], maxFrictionMaterial: floor, ...step },
        bodies: model.bodies.map((b, i) => ({
            type: i === 0 ? ("static" as const) : ("dynamic" as const),
            position: b.position,
            rotation: b.rotation,
            ...(i > 0 && parts[i - 1].hinges.some((h) => h.armature !== 0)
                ? {
                      massData: {
                          mass: b.mass,
                          center: b.center,
                          inertia: b.inertia as [number, number, number, number, number, number],
                      },
                  }
                : {}),
        })),
        shapes: [
            {
                body: 0,
                kind: "box",
                halfExtents: [100, 1, 100],
                density: 1000,
                friction: 1,
                userMaterialId: floor,
            },
            ...parts.flatMap((part, i) =>
                part.geoms.map((g) =>
                    g.to
                        ? {
                              body: i + 1,
                              kind: "capsule" as const,
                              center1: g.from,
                              center2: g.to,
                              radius: g.radius,
                              density: 1000,
                              friction: 0.7,
                          }
                        : {
                              body: i + 1,
                              kind: "sphere" as const,
                              center: g.from,
                              radius: g.radius,
                              density: 1000,
                              friction: 0.7,
                          },
                ),
            ),
        ],
        joints: model.joints.map((j) => {
            const base = {
                bodyA: j.a,
                bodyB: j.b,
                localFrameA: { p: j.anchorA, q: j.frameA },
                localFrameB: { p: j.anchorB, q: j.frameB },
                enableSpring: true,
                hertz: j.hertz,
                dampingRatio: j.dampingRatio,
            };
            return j.kind === "revolute"
                ? {
                      ...base,
                      kind: "revolute" as const,
                      enableLimit: true,
                      lowerAngle: j.lower,
                      upperAngle: j.upper,
                  }
                : {
                      ...base,
                      kind: "spherical" as const,
                      targetRotation: j.target,
                      enableConeLimit: true,
                      coneAngle: j.cone,
                      enableTwistLimit: true,
                      lowerTwistAngle: j.lower,
                      upperTwistAngle: j.upper,
                  };
        }),
    };
}

const NONE = 0xffffffff;

function boxConvexCache(scene: SceneRows, words: Uint32Array, floats: Float32Array, o: number) {
    const shapes = new Uint32Array(
        scene.shapes.buffer,
        scene.shapes.byteOffset,
        scene.shapes.length,
    );
    if (shapes[words[o + 4] * SHAPE_FLOATS + 1] !== SHAPE_KIND.box) return undefined;
    const kind = shapes[words[o + 5] * SHAPE_FLOATS + 1];
    const packed = floats[o + 11];
    if (kind === SHAPE_KIND.box || kind === SHAPE_KIND.hull)
        return [
            words[o + 15],
            (packed & 7) | (((packed >>> 3) & 255) << 8) | (((packed >>> 11) & 255) << 16),
            0,
            0,
        ];
    // CUDA tags its four-bit capsule vertex lanes.
    const segment = kind === SHAPE_KIND.capsule && (packed & (1 << 19)) !== 0;
    if (!segment && kind !== SHAPE_KIND.sphere) return undefined;
    // b3ContactCache starts with metric, uint16 count, then the two arrays of uint8 indices.
    const index = (i: number) => (packed >>> (3 + (segment ? 4 : 3) * i)) & 7;
    const endpoint = (i: number) => (segment ? (packed >>> (6 + 4 * i)) & 1 : 0);
    return [
        words[o + 15],
        (packed & 7) | (index(0) << 16) | (index(1) << 24),
        index(2) | (index(3) << 8) | (endpoint(0) << 16) | (endpoint(1) << 24),
        endpoint(2) | (endpoint(3) << 8),
    ];
}
function portFeatureId(scene: SceneRows, shapeA: number, shapeB: number, feature: number) {
    const shapes = new Uint32Array(
        scene.shapes.buffer,
        scene.shapes.byteOffset,
        scene.shapes.length,
    );
    if (
        shapes[shapeA * SHAPE_FLOATS + 1] !== SHAPE_KIND.box ||
        shapes[shapeB * SHAPE_FLOATS + 1] < SHAPE_KIND.box
    )
        return feature;
    // CUDA packs the owner/index pairs into 18 bits so the row float stays exact.
    return ((feature & 511) << 16) | (((feature >>> 17) & 1) << 8) | ((feature >>> 9) & 255);
}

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

/** The step lane's state from one world's rows and upstream's previous result for that world.
 * Each body's origin is the one the port stores, as Box3D does. Convex pairs without a ported cache
 * use upstream's previous cache for the same contact, or an empty cache for a new one. Scenes without
 * contact lifecycle rows carry no shapes, so their fat AABBs are upstream's and touch no pair,
 * since the only shapes are joined. `force` is the port's x-force on its force body. */
export function portState(
    scene: SceneRows,
    rows: BatchRows,
    world: number,
    force: number,
    previous: StepResult,
): StepState {
    const r = worldRows(scene, rows, world);
    const forceBody = scene.bodyCount === 3 ? 1 : -1;
    const bodies = Array.from({ length: scene.bodyCount }, (_, i) => {
        const b = r.bodies.subarray(i * BODY_FLOATS, (i + 1) * BODY_FLOATS);
        return {
            origin: [b[60], b[61], b[62]] as V3,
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
        return {
            bodies,
            joints,
            fatAabbs: previous.fatAabbs,
            pool: { next: 0, free: [] },
            contacts: [],
        };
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
            const prior = previous.contacts.find(
                (p) => p.id === w[o + 7] && p.shapeA === w[o + 4] && p.shapeB === w[o + 5],
            );
            return {
                cache:
                    boxConvexCache(scene, w, x, o) ??
                    prior?.cache ??
                    new Array(CACHE_WORDS).fill(0),
                id: w[o + 7],
                shapeA: w[o + 4],
                shapeB: w[o + 5],
                touching,
                color: w[o + 2] === NONE ? -1 : w[o + 2],
                points: touching
                    ? Array.from({ length: w[o + 3] }, (_, k) => ({
                          featureId: portFeatureId(
                              scene,
                              w[o + 4],
                              w[o + 5],
                              x[o + 52 + 16 * k + 13],
                          ),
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

/** The continuous tolerance: a quantity passes within its tolerance over upstream's randomly rounded
 * runs at that state (box3d-oracle's stepWithSpread and `tolerance` at the scene's family quantile k)
 * or FLOOR relative to the larger of one and its magnitude, whichever is larger. FLOOR was fixed before
 * the ragdoll was run against it. */
export const FLOOR = 1e-4;

/** Upstream's bounds at a state and the quantile k their tolerance takes (box3d-oracle's
 * familyQuantile of the quantities the scene's schedule compares). */
export interface Spreads {
    bounds: Bounds;
    k: number;
}

/** The quantities `compare` can hold in one world-step of a scene, every contact touching with its
 * most points, counting each component of a vector: the N of a schedule's Bonferroni quantile is this
 * times its steps and worlds. */
export function quantitiesPerStep(scene: SceneRows, rows: BatchRows): number {
    const r = worldRows(scene, rows, 0);
    let n = 0;
    for (let i = 0; i < scene.bodyCount; i++) if (r.bodies[i * BODY_FLOATS + 24] !== 0) n += 12;
    for (let j = 0; j < scene.jointCount; j++)
        n += JOINT_IMPULSES[JOINT_KINDS[r.joints[j * JOINT_FLOATS + 2]]].length;
    if (!scene.dynamicContacts) return n;
    const points = (CONTACT_FLOATS - 52) / 16;
    return n + 6 * r.shapeCount + r.contactCount * (3 + points * 9 + 3 + 1 + 3 + 3);
}
const JOINT_KINDS = ["prismatic", "revolute", "spherical", "filter"] as const;

/** Where the derived tolerance exceeded the floor: its largest ratio to the floor and where; and the
 * models their bounds took over the quantities compared and over those above the floor. */
export interface Derived {
    above: boolean;
    ratio: number;
    where: string;
    values: number;
    aboveValues: number;
    /** Compared quantities whose error exceeded their tolerance. */
    exceed: number;
    /** Compared quantities by the model their bound took (box3d-oracle's BoundModel), over all and
     * over those above the floor. */
    models: Record<string, number>;
    aboveModels: Record<string, number>;
    /** Per quantity, where its largest error over tolerance was and that tolerance. */
    worst: Record<string, string>;
}

/** What `compareResults` reads of a world beyond its results: which bodies are dynamic (static ones
 * are not compared), its joints' kinds, and whether it carries contact lifecycle state. */
export interface WorldMeta {
    dynamic: boolean[];
    jointKinds: (typeof JOINT_KINDS)[number][];
    dynamicContacts: boolean;
}

/** One world's rows after a step as a step result, as compare reads them: every live contact, by id,
 * with its manifold, its point count zero unless touching. Body origins are not compared. */
export function portResult(
    scene: SceneRows,
    rows: BatchRows,
    world: number,
): { meta: WorldMeta; result: StepResult } {
    const r = worldRows(scene, rows, world);
    const v3 = (a: ArrayLike<number>, o: number): V3 => [a[o], a[o + 1], a[o + 2]];
    const bodies = Array.from({ length: scene.bodyCount }, (_, i) => {
        const o = i * BODY_FLOATS;
        const b = r.bodies;
        return {
            origin: [0, 0, 0] as V3,
            center: v3(b, o),
            rotation: [b[o + 4], b[o + 5], b[o + 6], b[o + 7]] as [number, number, number, number],
            linearVelocity: v3(b, o + 8),
            angularVelocity: v3(b, o + 12),
        };
    });
    const joints = Array.from({ length: scene.jointCount }, (_, j) => {
        const o = j * JOINT_FLOATS;
        return {
            color: r.joints[o + 3],
            impulses: JOINT_LANES[r.joints[o + 2]].map((lane) =>
                lane < 0 ? 0 : r.jointFloats[o + lane],
            ),
        };
    });
    const meta: WorldMeta = {
        dynamic: bodies.map((_, i) => r.bodies[i * BODY_FLOATS + 24] !== 0),
        jointKinds: joints.map((_, j) => JOINT_KINDS[r.joints[j * JOINT_FLOATS + 2]]),
        dynamicContacts: scene.dynamicContacts === true,
    };
    const result: StepResult = {
        bodies,
        joints,
        fatAabbs: [],
        pool: { next: 0, free: [] },
        contacts: [],
        illConditioned: [],
        near: [],
        decisions: [],
    };
    if (!scene.dynamicContacts) return { meta, result };
    const stack = BROAD_HEADER + 8 * r.shapeCount;
    result.pool = {
        next: r.broad[0],
        free: Array.from(r.broad.subarray(stack, stack + r.broad[1])),
    };
    result.fatAabbs = Array.from({ length: r.shapeCount }, (_, s) => {
        const o = BROAD_HEADER + 8 * s;
        return { lower: v3(r.broadFloats, o), upper: v3(r.broadFloats, o + 4) };
    });
    result.contacts = liveContacts(r).map((c) => {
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
            cache: [],
            manifold: {
                normal: v3(x, o + 12),
                points: Array.from({ length: touching ? w[o + 3] : 0 }, (_, k) => {
                    const po = o + 52 + 16 * k;
                    return {
                        featureId: portFeatureId(scene, w[o + 4], w[o + 5], x[po + 13]),
                        anchorA: v3(x, po),
                        anchorB: v3(x, po + 4),
                        separation: x[po + 14],
                        normalImpulse: x[po + 12],
                        totalNormalImpulse: x[po + 9],
                    };
                }),
                frictionImpulse: v3(x, o + 44),
                twistImpulse: x[o + 47],
                rollingImpulse: v3(x, o + 48),
                friction: x[o + 8],
                restitution: x[o + 10],
                rollingResistance: x[o + 9],
            },
        };
    });
    return { meta, result };
}

const emptyDerived = (): Derived => ({
    above: false,
    ratio: 1,
    where: "",
    values: 0,
    aboveValues: 0,
    exceed: 0,
    models: {},
    aboveModels: {},
    worst: {},
});

/** Compares the port's rows after a step with upstream's result: discrete state exactly, continuous
 * state into `errors` as each quantity's largest error over its tolerance (passing at most 1). */
export function compare(
    scene: SceneRows,
    rows: BatchRows,
    world: number,
    result: StepResult,
    errors: Errors,
    spread: Spreads = { bounds: { values: new Map(), vectors: new Map() }, k: 0 },
    derived: Derived = emptyDerived(),
): void {
    const { meta, result: port } = portResult(scene, rows, world);
    compareResults(meta, port, result, errors, spread, derived);
}

/** Compares a port's step result, or any stand-in for one, with upstream's, as compare does. */
export function compareResults(
    meta: WorldMeta,
    port: StepResult,
    result: StepResult,
    errors: Errors,
    spread: Spreads = { bounds: { values: new Map(), vectors: new Map() }, k: 0 },
    derived: Derived = emptyDerived(),
): void {
    // One compared quantity against max(its tolerance at k, FLOOR times max(1, |x|)).
    const hold = (name: string, at: string, error: number, magnitude: number, of?: Bound) => {
        const floor = FLOOR * Math.max(1, magnitude);
        const fromSpread = of ? spreadTolerance(of, spread.k) : 0;
        derived.values++;
        const model = of?.model ?? "none";
        derived.models[model] = (derived.models[model] ?? 0) + 1;
        if (fromSpread > floor) {
            derived.above = true;
            derived.aboveValues++;
            derived.aboveModels[model] = (derived.aboveModels[model] ?? 0) + 1;
            if (fromSpread / floor > derived.ratio) {
                derived.ratio = fromSpread / floor;
                derived.where = at;
            }
        }
        const tolerance = Math.max(floor, fromSpread);
        const e = error / tolerance;
        if (!(e <= 1)) derived.exceed++;
        if (!(e <= (errors[name] ?? 0))) {
            errors[name] = Number.isNaN(e) ? Infinity : e;
            derived.worst[name] =
                `${at}, tolerance ${tolerance.toExponential(2)}${fromSpread > floor ? ` (derived, ${of && of.model !== "range" ? `${of.model}, sigma ${of.sigma.toExponential(2)}, mean ${of.mean.toExponential(2)}, lattice ${of.lattice.toExponential(2)}` : "range"})` : " (floor)"}`;
        }
    };
    // A vector by its error's Euclidean norm against its tolerance.
    const vector = (name: string, key: string, at: ArrayLike<number>, box3d: ArrayLike<number>) =>
        hold(
            name,
            key,
            Math.hypot(...Array.from(box3d, (x, k) => at[k] - x)),
            Math.hypot(...Array.from(box3d)),
            spread.bounds.vectors.get(key),
        );
    // A rotation by the angle between port and upstream against its tolerance.
    const rotation = (name: string, key: string, at: ArrayLike<number>, box3d: ArrayLike<number>) =>
        hold(
            name,
            key,
            rotationAngle(Array.from(at), Array.from(box3d)),
            1,
            spread.bounds.vectors.get(key),
        );
    const scalar = (name: string, key: string, at: number, box3d: number) =>
        hold(name, key, Math.abs(at - box3d), Math.abs(box3d), spread.bounds.values.get(key));
    const exact = (name: string, at: unknown, box3d: unknown) => {
        if (JSON.stringify(at) !== JSON.stringify(box3d))
            throw new StepMismatch(
                `${name}: port ${JSON.stringify(at)}, Box3D ${JSON.stringify(box3d)}`,
            );
    };
    result.bodies.forEach((b, i) => {
        if (!meta.dynamic[i]) return;
        const p = port.bodies[i];
        vector("body center", `bodies.${i}.center`, p.center, b.center);
        rotation("body rotation", `bodies.${i}.rotation`, p.rotation, b.rotation);
        vector(
            "body linear velocity",
            `bodies.${i}.linearVelocity`,
            p.linearVelocity,
            b.linearVelocity,
        );
        vector(
            "body angular velocity",
            `bodies.${i}.angularVelocity`,
            p.angularVelocity,
            b.angularVelocity,
        );
    });
    result.joints.forEach((j, i) => {
        exact(`joint ${i} color`, port.joints[i].color, j.color);
        const at = port.joints[i].impulses;
        // Named as JOINT_IMPULSES names them: "base.x" members form one vector, the rest are scalars.
        const names: readonly string[] = JOINT_IMPULSES[meta.jointKinds[i]];
        const groups = new Map<string, number[]>();
        names.forEach((name, k) => {
            const dot = name.indexOf(".");
            if (dot < 0)
                scalar("joint impulses", `joints.${i}.impulses.${k}`, at[k], j.impulses[k]);
            else groups.set(name.slice(0, dot), [...(groups.get(name.slice(0, dot)) ?? []), k]);
        });
        for (const [base, members] of groups)
            vector(
                "joint impulses",
                `joints.${i}.impulses.${base}`,
                members.map((k) => at[k]),
                members.map((k) => j.impulses[k]),
            );
    });
    if (!meta.dynamicContacts) {
        exact("contacts", [], result.contacts);
        return;
    }
    exact("contact id pool", port.pool, result.pool);
    result.fatAabbs.forEach((a, s) => {
        vector("fat AABB", `fatAabbs.${s}.lower`, port.fatAabbs[s].lower, a.lower);
        vector("fat AABB", `fatAabbs.${s}.upper`, port.fatAabbs[s].upper, a.upper);
    });
    exact(
        "contact pairs",
        port.contacts.map((c) => [c.id, c.shapeA, c.shapeB]),
        result.contacts.map((c) => [c.id, c.shapeA, c.shapeB]),
    );
    result.contacts.forEach((c, n) => {
        const pc = port.contacts[n];
        exact(`contact ${c.id} touching`, pc.touching, c.touching);
        exact(`contact ${c.id} color`, pc.color, c.color);
        const m = c.manifold;
        const pm = pc.manifold;
        exact(`contact ${c.id} point count`, pm?.points.length ?? 0, m?.points.length ?? 0);
        if (!m || !pm) return;
        exact(
            `contact ${c.id} feature ids`,
            pm.points.map((p) => p.featureId),
            m.points.map((p) => p.featureId),
        );
        const key = `contacts.${c.id}.manifold`;
        vector("contact normal", `${key}.normal`, pm.normal, m.normal);
        m.points.forEach((p, k) => {
            const pp = pm.points[k];
            vector("contact anchor A", `${key}.points.${k}.anchorA`, pp.anchorA, p.anchorA);
            vector("contact anchor B", `${key}.points.${k}.anchorB`, pp.anchorB, p.anchorB);
            scalar(
                "contact separation",
                `${key}.points.${k}.separation`,
                pp.separation,
                p.separation,
            );
            scalar(
                "contact normal impulse",
                `${key}.points.${k}.normalImpulse`,
                pp.normalImpulse,
                p.normalImpulse,
            );
            scalar(
                "contact total normal impulse",
                `${key}.points.${k}.totalNormalImpulse`,
                pp.totalNormalImpulse,
                p.totalNormalImpulse,
            );
        });
        vector(
            "contact friction impulse",
            `${key}.frictionImpulse`,
            pm.frictionImpulse,
            m.frictionImpulse,
        );
        scalar("contact twist impulse", `${key}.twistImpulse`, pm.twistImpulse, m.twistImpulse);
        vector(
            "contact rolling impulse",
            `${key}.rollingImpulse`,
            pm.rollingImpulse,
            m.rollingImpulse,
        );
        scalar("contact materials", `${key}.friction`, pm.friction, m.friction);
        scalar(
            "contact materials",
            `${key}.rollingResistance`,
            pm.rollingResistance,
            m.rollingResistance,
        );
        scalar("contact materials", `${key}.restitution`, pm.restitution, m.restitution);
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
