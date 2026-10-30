// Derived from Box3D shared/human.c. Copyright (c) 2026 Erin Catto.
// MIT license: ../LICENSE-BOX3D. Bone data transcribed by Shallot's parity fixture.
import {
    Body,
    BodyType,
    FilterJoint,
    Hulls,
    RevoluteJoint,
    Shape,
    ShapeKind,
    SphericalJoint,
    Transform,
    type World,
} from "@dylanebert/shallot";
import { CONTACT_FLOATS } from "./contacts";
import table from "./human.json";
import { BODY_FLOATS, colorJoints, JOINT_FLOATS, rotate, type SceneRows } from "./scene";

type V3 = [number, number, number];
type Q4 = [number, number, number, number];
interface Bone {
    parent: number;
    refP: V3;
    refQ: Q4;
    cap1: V3;
    cap2: V3;
    radius: number;
    negGroup: boolean;
    friction: number;
    joint?: string;
    lfaP?: V3;
    lfaQ?: Q4;
    lfbP?: V3;
    lfbQ?: Q4;
    swingDeg?: number;
    twistDeg?: [number, number];
}
export const bones = table as Bone[];
const f = Math.fround;
const radians = (degrees: number) => f(degrees * f(0.01745329251));
const normalized = (q: Q4): Q4 => {
    const length = Math.hypot(...q);
    return q.map((x) => f(x / length)) as Q4;
};

/** human.c at (0,2,0), over a box whose upper face is y=0.
 * Returned order is ground followed by human.c's fourteen bones. */
export function spawnRagdoll(world: World, observeContacts = false): number[] {
    const ground = world.create();
    world.add(ground, Transform, { translation: [0, -1, 0] });
    world.add(ground, Body);
    world.add(ground, Shape, {
        geometry: world.resource(Hulls).add({ name: "ground", halfExtents: [20, 1, 20] }),
        enableContactEvents: Number(observeContacts),
    });
    const bodies = bones.map((bone) => {
        const entity = world.create();
        world.add(entity, Transform, {
            translation: [bone.refP[0], f(2 + f(bone.refP[1])), bone.refP[2]],
            rotation: bone.refQ,
        });
        world.add(entity, Body, { type: BodyType.Dynamic, enableSleep: 0 });
        world.add(entity, Shape, {
            kind: ShapeKind.Capsule,
            capsuleCenter1: bone.cap1,
            capsuleCenter2: bone.cap2,
            radius: bone.radius,
            rollingResistance: 0.2,
            enableContactEvents: Number(observeContacts),
            filterGroupIndex: bone.negGroup ? -1 : 0,
        });
        return entity;
    });
    for (let i = 1; i < bones.length; i++) {
        const bone = bones[i];
        const base = {
            a: bodies[bone.parent],
            b: bodies[i],
            localAnchorA: bone.lfaP!,
            localAnchorB: bone.lfbP!,
            localRotationA: normalized(bone.lfaQ!),
            localRotationB: normalized(bone.lfbQ!),
            enableSpring: 1,
            hertz: 1,
            dampingRatio: 0.7,
            enableMotor: 1,
            maxMotorTorque: f(f(bone.friction) * 5),
        };
        const twist = bone.twistDeg!;
        if (bone.joint === "revolute") {
            world.add(world.create(), RevoluteJoint, {
                ...base,
                enableLimit: 1,
                lowerAngle: radians(twist[0]),
                upperAngle: radians(twist[1]),
            });
        } else {
            world.add(world.create(), SphericalJoint, {
                ...base,
                enableConeLimit: 1,
                coneAngle: radians(bone.swingDeg!),
                enableTwistLimit: 1,
                lowerTwistAngle: radians(twist[0]),
                upperTwistAngle: radians(twist[1]),
            });
        }
    }
    world.add(world.create(), FilterJoint, { a: bodies[6], b: bodies[8] });
    return [ground, ...bodies];
}

export function ragdollRows(): SceneRows {
    const bodyCount = bones.length + 1,
        jointCount = bones.length;
    const bodies = new Float32Array(bodyCount * BODY_FLOATS);
    const joints = new Float32Array(jointCount * JOINT_FLOATS);
    const endpoints: [number, number][] = bones.slice(1).map((bone, i) => [bone.parent + 1, i + 2]);
    endpoints.push([7, 9]);
    // Public ECS authoring synchronizes by component kind: Filter, Revolute,
    // then Spherical; within a kind, ascending entity id. Match its graph colors.
    const order = [
        jointCount - 1,
        ...bones.slice(1).flatMap((b, i) => (b.joint === "revolute" ? [i] : [])),
        ...bones.slice(1).flatMap((b, i) => (b.joint === "spherical" ? [i] : [])),
    ];
    const assigned = colorJoints(
        order.map((i) => endpoints[i]),
        new Set(bones.map((_, i) => i + 1)),
    );
    const colors: number[] = [];
    order.forEach((index, i) => {
        colors[index] = assigned[i];
    });
    bodies[1] = -1;
    bodies[7] = 1;
    bodies[23] = 1;
    bodies.set([20, 1, 20, 0.25], 56);
    bodies[64] = 0.6;
    for (let i = 0; i < bones.length; i++) {
        const bone = bones[i];
        const o = (i + 1) * BODY_FLOATS;
        const center = bone.cap1.map((v, k) => (v + bone.cap2[k]) * 0.5);
        const q = bone.refQ.map(f) as Q4;
        const rc = rotate(q, center);
        bodies.set(
            [bone.refP[0] + rc[0], f(2 + f(bone.refP[1])) + rc[1], bone.refP[2] + rc[2], 0, ...q],
            o,
        );
        bodies[o + 23] = 1;
        bodies.set(center, o + 52);
        bodies.set([...bone.cap1, bone.radius, ...bone.cap2, 0, 0.6, 0.2, 0, 0], o + 56);
        const d = bone.cap2.map((v, k) => v - bone.cap1[k]);
        const height = Math.hypot(...d),
            r = bone.radius;
        const cm = Math.PI * r * r * height * 1000,
            sm = (4 / 3) * Math.PI * r * r * r * 1000;
        const transverse =
            (cm * (3 * r * r + height * height)) / 12 +
            0.4 * sm * r * r +
            0.125 * sm * (3 * r + 2 * height) * height;
        const axial = 0.5 * cm * r * r + 0.4 * sm * r * r;
        bodies[o + 24] = 1 / (cm + sm);
        for (let col = 0; col < 3; col++)
            for (let row = 0; row < 3; row++) {
                bodies[o + 40 + 4 * col + row] =
                    (col === row ? 1 / transverse : 0) +
                    ((1 / axial - 1 / transverse) * d[col] * d[row]) / (height * height);
            }
    }
    const ids = new Uint32Array(joints.buffer);
    for (let i = 0; i < jointCount - 1; i++) {
        const bone = bones[i + 1],
            o = i * JOINT_FLOATS;
        ids.set([bone.parent + 1, i + 2, bone.joint === "revolute" ? 1 : 2, colors[i]], o);
        joints.set(bone.lfaP!, o + 4);
        joints.set(bone.lfbP!, o + 8);
        joints.set(normalized(bone.lfaQ!), o + 12);
        joints.set(normalized(bone.lfbQ!), o + 16);
        joints.set([1, 0.7, 5 * bone.friction, 1], o + 56);
        joints.set(
            [
                radians(bone.twistDeg![0]),
                radians(bone.twistDeg![1]),
                radians(bone.swingDeg ?? 0),
                0,
            ],
            o + 60,
        );
    }
    ids.set([7, 9, 3, colors[jointCount - 1]], (jointCount - 1) * JOINT_FLOATS);
    const pairs: [number, number][] = [];
    for (let a = 0; a < bodyCount; a++)
        for (let b = a + 1; b < bodyCount; b++) {
            if (a > 0) {
                if (bones[b - 1].parent === a - 1 || bones[a - 1].parent === b - 1) continue;
                if (bones[a - 1].negGroup && bones[b - 1].negGroup) continue;
                if (a === 7 && b === 9) continue;
            }
            // Use the higher-id capsule as primary for this scene's fixed rows;
            // hull/capsule keeps the hull primary.
            pairs.push(a === 0 ? [a, b] : [b, a]);
        }
    const occupied = Array.from({ length: 23 }, () => new Set<number>());
    endpoints.forEach(([a, b], i) => {
        occupied[colors[i]].add(a);
        occupied[colors[i]].add(b);
    });
    const contactColors = pairs.map(([a, b]) => {
        const color =
            a === 0 ? 22 : occupied.findIndex((used, i) => i < 20 && !used.has(a) && !used.has(b));
        if (color < 0) throw new Error("scene requires serial overflow");
        if (a !== 0) occupied[color].add(a);
        occupied[color].add(b);
        return color;
    });
    const contacts = new Uint32Array(pairs.length * CONTACT_FLOATS);
    pairs.forEach(([a, b], i) => {
        contacts.set([a, b, contactColors[i], 0], i * CONTACT_FLOATS);
    });
    return {
        gravity: [0, -10, 0],
        bodyCount,
        jointCount,
        bodies,
        joints,
        colors: [...new Set([...colors, ...contactColors])].sort((a, b) => a - b),
        contacts,
        contactColors: [...new Set(contactColors)].sort((a, b) => a - b),
    };
}
