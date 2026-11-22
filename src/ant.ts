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
    PhysicsWorldDefinition,
    StandardPhysicsPlugin,
    SyncPhysicsConstraintsSystem,
    SyncPhysicsSystem,
    setMassData,
} from "@dylanebert/shallot/standard/physics";
import {
    ANT_FRICTION,
    ANT_GROUND_HALF_EXTENT,
    ANT_JOINT_HERTZ,
    ANT_SUB_STEP_COUNT,
    antModel,
} from "./ant-rows";
import { rotate } from "./humanoid-rows";

type Model = ReturnType<typeof antModel>;
const PendingMass = {
    create: () => ({
        composed: false,
        pending: [] as { entity: number; body: Model["bodies"][number] }[],
    }),
};

export const AntPlugin: Plugin = {
    name: "Ant",
    dependencies: [StandardPhysicsPlugin],
    recovery(world) {
        world.resource(PendingMass).composed = true;
        return recoverResource(PendingMass)(world);
    },
    systems: [
        {
            name: "ant-mass",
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

/** Returns ground, torso and the eight hinged bodies in MJCF order. */
export function spawnAnt(
    world: World,
    scale = 1,
    groundHalfExtent = ANT_GROUND_HALF_EXTENT * scale,
): number[] {
    const state = world.resource(PendingMass);
    if (!state.composed) throw new Error("spawnAnt requires AntPlugin");
    const model = antModel(scale);
    const definition = world.resource(PhysicsWorldDefinition);
    definition.gravity = { x: 0, y: -9.81, z: 0 };
    definition.subStepCount = ANT_SUB_STEP_COUNT;
    definition.contactSpeed = model.units.contactSpeed;
    definition.enableContinuous = false;
    definition.contactRecycleDistance = 0;
    const ground = world.create();
    world.add(ground, Transform, { translation: [0, -scale, 0] });
    world.add(ground, Body);
    world.add(ground, Shape, {
        geometry: world
            .resource(Hulls)
            .add({ name: "ant ground", halfExtents: [groundHalfExtent, scale, groundHalfExtent] }),
        friction: ANT_FRICTION,
        filterCategoryLow: 1,
        filterCategoryHigh: 0,
        filterMaskLow: 2,
        filterMaskHigh: 0,
    });
    const entities = [
        ground,
        ...model.bodies.map((body) => {
            const entity = world.create();
            world.add(entity, Transform, { translation: body.position, rotation: body.rotation });
            world.add(entity, Body, { type: BodyType.Dynamic, enableSleep: 0 });
            if (body.foot)
                world.add(entity, Shape, {
                    kind: ShapeKind.Sphere,
                    sphereCenter: body.foot,
                    radius: model.radius,
                    friction: ANT_FRICTION,
                    filterCategoryLow: 2,
                    filterCategoryHigh: 0,
                    filterMaskLow: 1,
                    filterMaskHigh: 0,
                });
            state.pending.push({ entity, body });
            return entity;
        }),
    ];
    for (const j of model.joints)
        world.add(world.create(), RevoluteJoint, {
            a: entities[j.a],
            b: entities[j.b],
            localAnchorA: j.anchorA,
            localRotationA: j.frameA,
            localRotationB: j.frameB,
            enableLimit: 1,
            lowerAngle: j.lower,
            upperAngle: j.upper,
            constraintHertz: ANT_JOINT_HERTZ,
            enableSpring: 1,
            hertz: j.hertz,
            dampingRatio: j.dampingRatio,
        });
    return entities;
}

export function applyAntActions(
    world: World,
    entities: readonly number[],
    actions: ArrayLike<number>,
    scale = 1,
) {
    const model = antModel(scale);
    const t = world.storage(Transform);
    for (const [i, { a, b, axis }] of model.motors.entries()) {
        const entity = entities[a];
        const [x, y, z] = rotate(
            [
                t.rotation.x.get(entity),
                t.rotation.y.get(entity),
                t.rotation.z.get(entity),
                t.rotation.w.get(entity),
            ],
            axis,
        );
        const torque = model.units.gear * Math.max(-1, Math.min(1, actions[i]));
        applyTorque(world, entity, { x: -x * torque, y: -y * torque, z: -z * torque });
        applyTorque(world, entities[b], { x: x * torque, y: y * torque, z: z * torque });
    }
}
