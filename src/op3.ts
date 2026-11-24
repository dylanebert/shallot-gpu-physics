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
import { addLimpContact } from "./limp-contact";
import {
    OP3_FRICTION,
    OP3_GROUND_HALF_EXTENT,
    OP3_JOINT_HERTZ,
    OP3_SUB_STEP_COUNT,
    op3Joints,
    op3Model,
    op3Scale,
    op3Torques,
} from "./op3-rows";

export * from "./op3-rows";

type Q4 = [number, number, number, number];

const PendingMass = {
    create: () => ({
        composed: false,
        pending: [] as { entity: number; body: ReturnType<typeof op3Model>[number] }[],
    }),
};

export const Op3Plugin: Plugin = {
    name: "Op3",
    dependencies: [StandardPhysicsPlugin],
    recovery(world) {
        world.resource(PendingMass).composed = true;
        return recoverResource(PendingMass)(world);
    },
    systems: [
        {
            name: "op3-mass",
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
export function spawnOp3(
    world: World,
    scale = 1,
    groundHalfExtent = OP3_GROUND_HALF_EXTENT * scale,
): number[] {
    const state = world.resource(PendingMass);
    if (!state.composed) throw new Error("spawnOp3 requires Op3Plugin");
    const definition = world.resource(PhysicsWorldDefinition);
    definition.gravity = { x: 0, y: -9.81, z: 0 };
    definition.subStepCount = OP3_SUB_STEP_COUNT;
    definition.contactSpeed = op3Scale(scale).contactSpeed;
    definition.enableContinuous = false;
    definition.contactRecycleDistance = 0;
    const ground = world.create();
    world.add(ground, Transform, { translation: [0, -scale, 0] });
    world.add(ground, Body);
    world.add(ground, Shape, {
        geometry: world.resource(Hulls).add({
            name: "op3 ground",
            halfExtents: [groundHalfExtent, scale, groundHalfExtent],
        }),
        friction: OP3_FRICTION,
        filterCategoryLow: 1,
        filterCategoryHigh: 0,
        filterMaskLow: 2,
        filterMaskHigh: 0,
    });
    const model = op3Model(scale);
    const entities = [
        ground,
        ...model.map((body) => {
            const entity = world.create();
            world.add(entity, Transform, { translation: body.position, rotation: body.rotation });
            world.add(entity, Body, { type: BodyType.Dynamic, enableSleep: 0 });
            for (const [i, foot] of body.feet.entries()) {
                world.add(world.create(), Shape, {
                    body: entity,
                    kind: ShapeKind.Hull,
                    geometry: world.resource(Hulls).add({
                        name: `${body.name} sole ${i + 1}`,
                        halfExtents: foot.halfExtents,
                        transform: { position: foot.center, rotation: [0, 0, 0, 1] },
                    }),
                    density: 0,
                    updateBodyMass: 0,
                    friction: OP3_FRICTION,
                    filterCategoryLow: 2,
                    filterCategoryHigh: 0,
                    filterMaskLow: 3,
                    filterMaskHigh: 0,
                });
            }
            state.pending.push({ entity, body });
            return entity;
        }),
    ];
    for (const joint of op3Joints(scale, model)) {
        world.add(world.create(), RevoluteJoint, {
            a: entities[joint.a],
            b: entities[joint.b],
            localAnchorA: joint.anchor,
            localAnchorB: [0, 0, 0],
            localRotationA: joint.frame,
            localRotationB: joint.frame,
            enableLimit: 0,
            enableSpring: 1,
            hertz: joint.hertz,
            dampingRatio: joint.dampingRatio,
            enableMotor: 1,
            maxMotorTorque: joint.frictionLoss,
            constraintHertz: OP3_JOINT_HERTZ,
            motorSpeed: 0,
        });
    }
    return entities;
}

/** Drop the joint-space rotor inertia when the spawned body stops driving. */
export function releaseOp3Armature(world: World, entities: readonly number[], scale = 1): void {
    const vec = ([x, y, z]: readonly number[]) => ({ x, y, z });
    for (const [i, body] of op3Model(scale, false).entries()) {
        if (body.parent < 0) continue;
        const [cx, cy, cz] = body.inertia.map(vec);
        setMassData(world, entities[i + 1], {
            mass: body.mass,
            center: vec(body.center),
            inertia: { cx, cy, cz },
        });
    }
}

/** Give a limp OP3 ground-only contacts along its trunk and limbs. */
export function enableOp3LimpContacts(world: World, entities: readonly number[], scale = 1): void {
    const model = op3Model(scale);
    addLimpContact(world, entities[1], OP3_FRICTION, {
        name: "OP3 torso",
        halfExtents: [0.0405 * scale, 0.0545 * scale, 0.068 * scale],
        center: [-0.011 * scale, 0, 0.064 * scale],
    });
    for (const [i, link] of model.entries()) {
        if (i === 0) continue;
        const end = model.find((child) => child.parent === i)?.offset ?? link.center;
        addLimpContact(world, entities[i + 1], OP3_FRICTION, {
            end,
            radius: (/hip|knee/.test(link.name) ? 0.022 : 0.019) * scale,
        });
    }
}

/** Apply device-equivalent targets to the spawned model before a fixed step. */
export function applyOp3Targets(
    world: World,
    entities: readonly number[],
    targets: ArrayLike<number>,
    scale = 1,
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
    op3Torques(rotations, targets, scale).forEach(([x, y, z], i) => {
        applyTorque(world, entities[i + 1], { x, y, z });
    });
}
