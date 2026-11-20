// Translated from MuJoCo Playground's dm_control_suite/xmls/humanoid.xml at d59156e0
// (Apache-2.0, after DeepMind's dm_control) onto Box3D's bodies, joints and contacts.
// Box3D-derived rows: Copyright (c) 2026 Erin Catto. MIT license: ../LICENSE-BOX3D.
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
    SphericalJoint,
    Transform,
    type World,
} from "@dylanebert/shallot";
import {
    PhysicsWorldDefinition,
    StandardPhysicsPlugin,
    SyncPhysicsConstraintsSystem,
    SyncPhysicsSystem,
    setMassData,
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

export * from "./humanoid-rows";

type Q4 = [number, number, number, number];

/** Playground's HumanoidWalk scene: a box ground whose top face is y = 0, then the 13 bodies of
 * `parts` in their default pose. Returns the ground and body entities in that order.
 * Requires HumanoidPlugin and StandardPhysicsPlugin in the app composition; callable in setup.
 * Sets gravity, MuJoCo's friction mixing, and turns off continuous collision and contact
 * recycling, which the port does not have. */
export function spawnHumanoid(world: World): number[] {
    const armature = world.resource(HumanoidArmature);
    if (!armature.composed)
        throw new Error("spawnHumanoid requires HumanoidPlugin in the app's plugins");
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
    armature.pending.push({ entities, bodies: model.bodies });
    return entities;
}

const HumanoidArmature = {
    create: () => ({
        composed: false,
        pending: [] as { entities: number[]; bodies: ReturnType<typeof humanoidModel>["bodies"] }[],
    }),
};

/** Compose with StandardPhysicsPlugin for setup-time spawning and recoverable armature installation. */
export const HumanoidPlugin: Plugin = {
    name: "Humanoid",
    dependencies: [StandardPhysicsPlugin],
    recovery(world) {
        world.resource(HumanoidArmature).composed = true;
        return recoverResource(HumanoidArmature)(world);
    },
    systems: [
        {
            name: "humanoid-armature",
            group: "fixed",
            after: [SyncPhysicsSystem],
            before: [SyncPhysicsConstraintsSystem],
            update(world) {
                const state = world.resource(HumanoidArmature);
                // The override requires bound bodies. Shape mass edits, not ordinary ticks,
                // replace it; StandardPhysicsPlugin recovers installed solver mass data.
                for (const { entities, bodies } of state.pending) {
                    for (let i = 1; i < entities.length; i++) {
                        const body = bodies[i];
                        const [xx, xy, xz, yy, yz, zz] = body.inertia;
                        setMassData(world, entities[i], {
                            mass: body.mass,
                            center: { x: body.center[0], y: body.center[1], z: body.center[2] },
                            inertia: {
                                cx: { x: xx, y: xy, z: xz },
                                cy: { x: xy, y: yy, z: yz },
                                cz: { x: xz, y: yz, z: zz },
                            },
                        });
                    }
                }
                state.pending.length = 0;
            },
        },
    ],
};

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
