// Model parameters from MuJoCo Playground d59156e0, BerkeleyHumanoid feet-only MJCF (Apache-2.0).
import {
    applyTorque,
    Body,
    BodyType,
    Hulls,
    type Plugin,
    RevoluteJoint,
    recoverResource,
    Shape,
    Transform,
    type World,
} from "@dylanebert/shallot";
import {
    PhysicsWorldDefinition,
    SyncPhysicsConstraintsSystem,
    SyncPhysicsSystem,
    setMassData,
} from "@dylanebert/shallot/standard/physics";
import {
    BERKELEY_FLOOR_MATERIAL,
    BERKELEY_FRICTION,
    BERKELEY_GROUND_HALF_EXTENT,
    BERKELEY_JOINT_HERTZ,
    berkeleyJoints,
    berkeleyModel,
    berkeleyTorques,
} from "./berkeley-rows";

import { addMenagerieShapes } from "./menagerie-shapes";
import {
    clearRaceDrive,
    configureRacePhysics,
    queueRaceDrive,
    RacePhysicsPlugin,
} from "./race-physics";

export * from "./berkeley-rows";

type Q4 = [number, number, number, number];

const PendingMass = {
    create: () => ({
        composed: false,
        pending: [] as { entity: number; body: ReturnType<typeof berkeleyModel>[number] }[],
    }),
};

export const BerkeleyHumanoidPlugin: Plugin = {
    name: "BerkeleyHumanoid",
    dependencies: [RacePhysicsPlugin],
    recovery(world) {
        world.resource(PendingMass).composed = true;
        return recoverResource(PendingMass)(world);
    },
    systems: [
        {
            name: "berkeley-mass",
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
export function spawnBerkeleyHumanoid(
    world: World,
    groundHalfExtent = BERKELEY_GROUND_HALF_EXTENT,
): number[] {
    const state = world.resource(PendingMass);
    if (!state.composed) throw new Error("spawnBerkeleyHumanoid requires BerkeleyHumanoidPlugin");
    configureRacePhysics(world);
    const definition = world.resource(PhysicsWorldDefinition);
    definition.frictionCallback = (_world, a, idA, b, idB) =>
        idA === BERKELEY_FLOOR_MATERIAL || idB === BERKELEY_FLOOR_MATERIAL ? Math.max(a, b) : 0;
    const ground = world.create();
    world.add(ground, Transform, { translation: [0, -1, 0] });
    world.add(ground, Body);
    world.add(ground, Shape, {
        geometry: world.resource(Hulls).add({
            name: "berkeley ground",
            halfExtents: [groundHalfExtent, 1, groundHalfExtent],
        }),
        friction: BERKELEY_FRICTION,
        userMaterialIdLow: Number(BERKELEY_FLOOR_MATERIAL),
        filterCategoryLow: 1,
        filterCategoryHigh: 0,
        filterMaskLow: 2,
        filterMaskHigh: 0,
    });
    const model = berkeleyModel();
    const entities = [
        ground,
        ...model.map((body) => {
            const entity = world.create();
            world.add(entity, Transform, { translation: body.position, rotation: body.rotation });
            world.add(entity, Body, { type: BodyType.Dynamic, enableSleep: 0 });
            addMenagerieShapes(world, entity, body.geometries, 0);
            state.pending.push({ entity, body });
            return entity;
        }),
    ];
    for (const joint of berkeleyJoints(model)) {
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
            constraintHertz: BERKELEY_JOINT_HERTZ,
            motorSpeed: 0,
        });
    }
    return entities;
}

/** Drop the joint-space rotor inertia when the spawned body stops driving. */
export function releaseBerkeleyHumanoidArmature(world: World, entities: readonly number[]): void {
    clearRaceDrive(world, entities[1]);
    const vec = ([x, y, z]: readonly number[]) => ({ x, y, z });
    for (const [i, body] of berkeleyModel(undefined, undefined, undefined, false).entries()) {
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
export function applyBerkeleyHumanoidTargets(
    world: World,
    entities: readonly number[],
    targets: ArrayLike<number>,
): void {
    const held = Array.from(targets);
    const ids = Array.from(entities);
    queueRaceDrive(world, ids[1], (world) => driveBerkeley(world, ids, held));
}

function driveBerkeley(world: World, entities: readonly number[], targets: readonly number[]) {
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
    berkeleyTorques(rotations, targets).forEach(([x, y, z], i) => {
        applyTorque(world, entities[i + 1], { x, y, z });
    });
}
