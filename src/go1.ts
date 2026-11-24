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
    PhysicsWorldDefinition,
    StandardPhysicsPlugin,
    SyncPhysicsConstraintsSystem,
    SyncPhysicsSystem,
    setMassData,
} from "@dylanebert/shallot/standard/physics";
import {
    GO1_FOOT,
    GO1_GROUND_HALF_EXTENT,
    go1Joints,
    go1Model,
    go1ModelWithoutArmature,
    go1Torques,
} from "./go1-rows";

import { addLimpContact } from "./limp-contact";

export * from "./go1-rows";

type Q4 = [number, number, number, number];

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
            enableSpring: 1,
            hertz: joint.hertz,
            dampingRatio: joint.dampingRatio,
            enableMotor: 1,
            maxMotorTorque: joint.maxMotorTorque,
            motorSpeed: 0,
        });
    }
    return entities;
}

/** Drop the joint-space rotor inertia when the spawned body stops driving. */
export function releaseGo1Armature(world: World, entities: readonly number[]): void {
    const vec = ([x, y, z]: readonly number[]) => ({ x, y, z });
    for (const [i, body] of go1ModelWithoutArmature().entries()) {
        if (body.parent < 0) continue;
        const [cx, cy, cz] = body.inertia.map(vec);
        setMassData(world, entities[i + 1], {
            mass: body.mass,
            center: vec(body.center),
            inertia: { cx, cy, cz },
        });
    }
}

/** Give a limp Go1 ground-only contacts along its trunk and legs. */
export function enableGo1LimpContacts(world: World, entities: readonly number[]): void {
    const model = go1Model();
    addLimpContact(world, entities[1], GO1_FOOT.friction, {
        name: "Go1 torso",
        halfExtents: [0.19, 0.065, 0.055],
        center: [0, 0, 0],
    });
    for (const [i, link] of model.entries()) {
        if (i === 0) continue;
        const end = link.foot ? ([0, 0, -0.18] as const) : model[i + 1].offset;
        addLimpContact(world, entities[i + 1], GO1_FOOT.friction, {
            end: [...end],
            radius: i % 3 === 1 ? 0.038 : i % 3 === 2 ? 0.024 : 0.017,
        });
    }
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
    go1Torques(rotations, targets).forEach(([x, y, z], i) => {
        applyTorque(world, entities[i + 1], { x, y, z });
    });
}
