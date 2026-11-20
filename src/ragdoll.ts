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
import { bones, normalized, radians } from "./ragdoll-rows";

export * from "./ragdoll-rows";

const f = Math.fround;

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
