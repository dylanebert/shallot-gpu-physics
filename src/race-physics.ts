import type { Plugin, World } from "@dylanebert/shallot";
import {
    PhysicsWorldDefinition,
    StandardPhysicsPlugin,
    StepPhysicsSystem,
    stepPhysics,
} from "@dylanebert/shallot/standard/physics";
import {
    RACE_CONTACT_SPEED,
    RACE_STEP_DT,
    RACE_STEPS_PER_FRAME,
    RACE_SUB_STEP_COUNT,
} from "./race-frame";

// Internal observers can sample the published pose at every collision boundary.
export const RacePhysicsStepObserver = {
    create: (): { afterStep?: (world: World) => void } => ({}),
};

const RacePhysics = {
    create: () => ({ active: false, drives: new Map<number, (world: World) => void>() }),
};

export const RacePhysicsPlugin: Plugin = {
    name: "RacePhysics",
    dependencies: [StandardPhysicsPlugin],
    recovery(world) {
        const live = world.resource(RacePhysics);
        return {
            snapshot: () => ({ active: live.active, drives: new Map(live.drives) }),
            restore(state: typeof live) {
                live.active = state.active;
                live.drives = new Map(state.drives);
            },
        };
    },
    systems: [
        {
            name: "race-physics-step",
            group: "fixed",
            after: [StepPhysicsSystem],
            update(world) {
                const { active, drives } = world.resource(RacePhysics);
                if (!active) return;
                const definition = world.resource(PhysicsWorldDefinition);
                // The world may have been configured further after the bodies were spawned.
                definition.subStepCount = RACE_SUB_STEP_COUNT;
                definition.contactSpeed = RACE_CONTACT_SPEED;
                definition.enableContinuous = false;
                const { afterStep } = world.resource(RacePhysicsStepObserver);
                for (let i = 0; i < RACE_STEPS_PER_FRAME; i++) {
                    for (const drive of drives.values()) drive(world);
                    stepPhysics(world, RACE_STEP_DT, RACE_SUB_STEP_COUNT);
                    afterStep?.(world);
                }
                drives.clear();
            },
        },
    ],
};

export function configureRacePhysics(world: World) {
    world.resource(RacePhysics).active = true;
    const definition = world.resource(PhysicsWorldDefinition);
    definition.enableAutomaticStep = false;
    definition.gravity = { x: 0, y: -9.81, z: 0 };
    definition.subStepCount = RACE_SUB_STEP_COUNT;
    definition.contactSpeed = RACE_CONTACT_SPEED;
    definition.enableContinuous = false;
    definition.contactRecycleDistance = 0;
}

// Drive callbacks capture only the copied entity IDs, targets and model parameters.
export function queueRaceDrive(world: World, trunk: number, drive: (world: World) => void) {
    world.resource(RacePhysics).drives.set(trunk, drive);
}

export function clearRaceDrive(world: World, trunk: number) {
    world.resource(RacePhysics).drives.delete(trunk);
}
