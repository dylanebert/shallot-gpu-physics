// Translated from MuJoCo Playground's dm_control_suite/xmls/humanoid.xml at d59156e0
// (Apache-2.0, after DeepMind's dm_control) onto Box3D's bodies, joints and contacts.
// Box3D-derived rows: Copyright (c) 2026 Erin Catto. MIT license: ../LICENSE-BOX3D.
import {
    applyTorque,
    Body,
    BodyType,
    Hulls,
    RevoluteJoint,
    Shape,
    ShapeKind,
    SphericalJoint,
    Transform,
    type World,
} from "@dylanebert/shallot";
import {
    PhysicsWorldDefinition,
    StandardPhysicsPlugin,
} from "@dylanebert/shallot/standard/physics";
import {
    BODY_FRICTION,
    DENSITY,
    FLOOR_FRICTION,
    FLOOR_MATERIAL,
    GRAVITY,
    GROUND_HALF_EXTENT,
    humanoidModel,
    humanoidTorques,
    parts,
} from "./humanoid-rows";
import { linkMasses } from "./link-mass";

export * from "./humanoid-rows";

type Q4 = [number, number, number, number];

const masses = linkMasses("Humanoid", "spawnHumanoid", "humanoid-armature", [
    StandardPhysicsPlugin,
]);
/** Compose with StandardPhysicsPlugin for setup-time spawning and recoverable armature installation. */
export const HumanoidPlugin = masses.plugin;

/** Playground's HumanoidWalk scene: a box ground whose top face is y = 0, then the 13 bodies of
 * `parts` in their default pose. Returns the ground and body entities in that order.
 * Requires HumanoidPlugin and StandardPhysicsPlugin in the app composition; callable in setup.
 * Sets gravity, MuJoCo's friction mixing, and turns off continuous collision and contact
 * recycling, which the port does not have. */
export function spawnHumanoid(world: World): number[] {
    masses.require(world);
    const definition = world.resource(PhysicsWorldDefinition);
    definition.gravity = { x: 0, y: -GRAVITY, z: 0 };
    definition.enableContinuous = false;
    definition.contactRecycleDistance = 0;
    definition.frictionCallback = (_world, a, idA, b, idB) =>
        idA === FLOOR_MATERIAL || idB === FLOOR_MATERIAL ? Math.max(a, b) : 0;
    const model = humanoidModel();
    const entities: number[] = [];
    const shapeDefaults = {
        density: DENSITY,
        friction: BODY_FRICTION,
    };
    const ground = world.create();
    world.add(ground, Transform, { translation: model.bodies[0].position });
    world.add(ground, Body);
    world.add(ground, Shape, {
        geometry: world.resource(Hulls).add({
            name: "humanoid ground",
            halfExtents: [GROUND_HALF_EXTENT, 1, GROUND_HALF_EXTENT],
        }),
        friction: FLOOR_FRICTION,
        userMaterialIdLow: Number(FLOOR_MATERIAL),
    });
    entities.push(ground);
    parts.forEach((part, i) => {
        const body = model.bodies[i + 1];
        const entity = world.create();
        world.add(entity, Transform, { translation: body.position, rotation: body.rotation });
        world.add(entity, Body, { type: BodyType.Dynamic, enableSleep: 0 });
        part.geoms.forEach((g, k) => {
            const shape = k === 0 ? entity : world.create();
            world.add(
                shape,
                Shape,
                g.to
                    ? {
                          ...shapeDefaults,
                          body: k === 0 ? 0 : entity,
                          kind: ShapeKind.Capsule,
                          capsuleCenter1: g.from,
                          capsuleCenter2: g.to,
                          radius: g.radius,
                      }
                    : {
                          ...shapeDefaults,
                          body: k === 0 ? 0 : entity,
                          kind: ShapeKind.Sphere,
                          sphereCenter: g.from,
                          radius: g.radius,
                      },
            );
        });
        const [xx, xy, xz, yy, yz, zz] = body.inertia;
        masses.add(world, entity, {
            mass: body.mass,
            center: body.center,
            inertia: [
                [xx, xy, xz],
                [xy, yy, yz],
                [xz, yz, zz],
            ],
        });
        entities.push(entity);
    });
    for (const joint of model.joints) {
        const base = {
            a: entities[joint.a],
            b: entities[joint.b],
            localAnchorA: joint.anchorA,
            localAnchorB: joint.anchorB,
            localRotationA: joint.frameA,
            localRotationB: joint.frameB,
            enableSpring: 1,
            hertz: joint.hertz,
            dampingRatio: joint.dampingRatio,
        };
        if (joint.kind === "revolute")
            world.add(world.create(), RevoluteJoint, {
                ...base,
                enableLimit: 1,
                lowerAngle: joint.lower,
                upperAngle: joint.upper,
            });
        else
            world.add(world.create(), SphericalJoint, {
                ...base,
                targetRotation: joint.target,
                enableConeLimit: 1,
                coneAngle: joint.cone,
                enableTwistLimit: 1,
                lowerTwistAngle: joint.lower,
                upperTwistAngle: joint.upper,
            });
    }
    return entities;
}

/** The port's motors through Shallot's public API: each action clamps to ±1, and its gear times
 * it is MuJoCo's generalized force on its own hinge; see `humanoidTorques`. */
export function applyHumanoidActions(
    world: World,
    entities: readonly number[],
    actions: ArrayLike<number>,
): void {
    const model = humanoidModel();
    const t = world.storage(Transform);
    const rotations = entities.map(
        (e) =>
            [
                t.rotation.x.get(e),
                t.rotation.y.get(e),
                t.rotation.z.get(e),
                t.rotation.w.get(e),
            ] as Q4,
    );
    const torques = humanoidTorques(model, rotations, actions);
    for (let body = 1; body < entities.length; body++)
        applyTorque(world, entities[body], {
            x: torques[body][0],
            y: torques[body][1],
            z: torques[body][2],
        });
}
