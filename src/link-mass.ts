import { type Plugin, recoverResource, type World } from "@dylanebert/shallot";
import {
    SyncPhysicsConstraintsSystem,
    SyncPhysicsSystem,
    setMassData,
} from "@dylanebert/shallot/standard/physics";

interface LinkMass {
    mass: number;
    center: readonly number[];
    inertia: readonly (readonly number[])[];
}

const vec = ([x, y, z]: readonly number[]) => ({ x, y, z });

function install(world: World, entity: number, { mass, center, inertia }: LinkMass) {
    const [cx, cy, cz] = inertia.map(vec);
    setMassData(world, entity, { mass, center: vec(center), inertia: { cx, cy, cz } });
}

/** Installs a spawned model's mass data once the solver holds its bodies, before their first step.
 * setMassData ignores a body the solver does not hold yet. */
export function linkMasses(name: string, spawn: string, system: string, dependencies: Plugin[]) {
    const State = {
        create: () => ({ composed: false, pending: [] as { entity: number; link: LinkMass }[] }),
    };
    const plugin: Plugin = {
        name,
        dependencies,
        recovery(world) {
            world.resource(State).composed = true;
            return recoverResource(State)(world);
        },
        systems: [
            {
                name: system,
                group: "fixed",
                after: [SyncPhysicsSystem],
                before: [SyncPhysicsConstraintsSystem],
                update(world) {
                    const { pending } = world.resource(State);
                    for (const { entity, link } of pending) install(world, entity, link);
                    pending.length = 0;
                },
            },
        ],
    };
    return {
        plugin,
        require(world: World) {
            if (!world.resource(State).composed)
                throw new Error(`${spawn} requires ${name}Plugin in the app's plugins`);
        },
        add(world: World, entity: number, link: LinkMass) {
            world.resource(State).pending.push({ entity, link });
        },
        /** Replace a link's mass data now, or where it still waits for its body. */
        replace(world: World, entity: number, link: LinkMass) {
            const waiting = world.resource(State).pending.find((p) => p.entity === entity);
            if (waiting) waiting.link = link;
            else install(world, entity, link);
        },
    };
}
