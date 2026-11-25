import {
    applyTorque,
    Body,
    BodyType,
    FilterJoint,
    Hulls,
    type Plugin,
    RevoluteJoint,
    recoverResource,
    Shape,
    Transform,
    type World,
} from "@dylanebert/shallot";
import {
    SyncPhysicsConstraintsSystem,
    SyncPhysicsSystem,
    setMassData,
} from "@dylanebert/shallot/standard/physics";
import { addMenagerieShapes } from "./menagerie-shapes";
import {
    OP3_CONTACT_EXCLUDES,
    OP3_FRICTION,
    OP3_GROUND_HALF_EXTENT,
    OP3_JOINT_HERTZ,
    op3Joints,
    op3Model,
    op3Torques,
} from "./op3-rows";

import {
    clearRaceDrive,
    configureRacePhysics,
    queueRaceDrive,
    RacePhysicsPlugin,
} from "./race-physics";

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
    dependencies: [RacePhysicsPlugin],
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

/** Spawn the collision model; returns ground, trunk, and limbs in MJCF order. */
export function spawnOp3(
    world: World,
    scale = 1,
    groundHalfExtent = OP3_GROUND_HALF_EXTENT * scale,
): number[] {
    const state = world.resource(PendingMass);
    if (!state.composed) throw new Error("spawnOp3 requires Op3Plugin");
    configureRacePhysics(world);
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
            addMenagerieShapes(world, entity, body.geometries, OP3_FRICTION);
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
    for (const [a, b] of OP3_CONTACT_EXCLUDES) {
        world.add(world.create(), FilterJoint, {
            a: entities[model.findIndex((body) => body.name === a) + 1],
            b: entities[model.findIndex((body) => body.name === b) + 1],
        });
    }
    return entities;
}

/** Drop the joint-space rotor inertia when the spawned body stops driving. */
export function releaseOp3Armature(world: World, entities: readonly number[], scale = 1): void {
    clearRaceDrive(world, entities[1]);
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

/** Set the position targets for the next frame. */
export function applyOp3Targets(
    world: World,
    entities: readonly number[],
    targets: ArrayLike<number>,
    scale = 1,
): void {
    const held = Array.from(targets);
    const ids = Array.from(entities);
    queueRaceDrive(world, ids[1], (world) => driveOp3(world, ids, held, scale));
}

function driveOp3(
    world: World,
    entities: readonly number[],
    targets: readonly number[],
    scale: number,
) {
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
