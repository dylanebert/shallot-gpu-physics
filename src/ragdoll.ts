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
import { PhysicsWorldDefinition } from "@dylanebert/shallot/standard/physics";
import { NO_ID } from "./broadphase";
import { CONTACT_FLOATS, SHAPE_FLOATS, SHAPE_KIND } from "./contacts";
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
export const radians = (degrees: number) => f(degrees * f(0.01745329251));
export const normalized = (q: Q4): Q4 => {
    const length = Math.hypot(...q);
    return q.map((x) => f(x / length)) as Q4;
};

/** human.c at (0,2,0), over a box whose upper face is y=0. Turns off continuous collision and
 * contact recycling, which the port does not have.
 * Returned order is ground followed by human.c's fourteen bones. */
export function spawnRagdoll(world: World, observeContacts = false): number[] {
    const definition = world.resource(PhysicsWorldDefinition);
    definition.enableContinuous = false;
    definition.contactRecycleDistance = 0;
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
    // Box3D colors joints as they are created, which public ECS authoring does in spawn order.
    const colors = colorJoints(endpoints, new Set(bones.map((_, i) => i + 1)));
    bodies[1] = bodies[61] = -1;
    bodies[7] = 1;
    bodies[23] = 1;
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
        // The origin Box3D stores: the authored position.
        bodies.set([bone.refP[0], f(2 + f(bone.refP[1])), bone.refP[2]], o + 60);
        bodies[o + 23] = 1;
        bodies.set(center, o + 52);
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
        joints[o + 91] = 1;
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
            // Pair-key order, shape A the lower id; the ground hull is shape zero.
            pairs.push([a, b]);
        }
    const contacts = new Uint32Array(pairs.length * CONTACT_FLOATS);
    const materials = new Float32Array(contacts.buffer);
    const contactColors = Array.from({ length: 23 }, (_, i) => i);
    // Box3D's rolling radius for a hull is a quarter of its inner radius, here 1.
    const radius = (body: number) => (body === 0 ? 0.25 : bones[body - 1].radius);
    pairs.forEach(([a, b], i) => {
        contacts.set([a, b, NO_ID, 0, a, b, 0, 0], i * CONTACT_FLOATS);
        materials.set([0.6, f(0.2 * f(Math.max(radius(a), radius(b))))], i * CONTACT_FLOATS + 8);
    });
    const shapes = new Float32Array(bodyCount * SHAPE_FLOATS);
    const shapeIds = new Uint32Array(shapes.buffer);
    shapeIds.set([0, SHAPE_KIND.box], 0);
    shapes.set([20, 1, 20], 8);
    bones.forEach((bone, i) => {
        const o = (i + 1) * SHAPE_FLOATS;
        shapeIds.set([i + 1, SHAPE_KIND.capsule], o);
        const length = Math.hypot(...bone.cap2.map((v, k) => v - bone.cap1[k]));
        const margin = Math.min(0.05, 0.125 * (0.5 * length + bone.radius));
        shapes.set([...bone.cap1, bone.radius, ...bone.cap2, margin], o + 4);
    });
    return {
        gravity: [0, -10, 0],
        bodyCount,
        jointCount,
        bodies,
        joints,
        colors: [...new Set([...colors, ...contactColors])].sort((a, b) => a - b),
        contacts,
        shapes,
        contactColors,
        dynamicContacts: true,
    };
}
