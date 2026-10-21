import {
    type App,
    createApp,
    StandardPhysicsPlugin,
    Transform,
    type WorldSnapshot,
} from "@dylanebert/shallot";
import { PhysicsWorldDefinition, StepPhysicsSystem } from "@dylanebert/shallot/standard/physics";
import { spawnCartpole, spawnRagdoll } from "../src";

let apps: App[] = [];
let entities: number[] = [];
let snapshots: WorldSnapshot[] = [];
function restore() {
    for (let i = 0; i < apps.length; i++) apps[i]!.world.restore(snapshots[i]!);
}
function step(steps: number, readback: boolean, count = apps.length) {
    for (let tick = 0; tick < steps; tick++) {
        const observation = readback ? new Float32Array(count * 4) : undefined;
        for (let i = 0; i < count; i++) {
            const world = apps[i]!.world;
            world.tick();
            if (observation) {
                const r = world.storage(Transform).rotation;
                const e = entities[i]!;
                observation.set([r.x.get(e), r.y.get(e), r.z.get(e), r.w.get(e)], i * 4);
            }
        }
        if (observation) self.postMessage({ observation }, [observation.buffer]);
    }
}
self.onmessage = async ({ data }) => {
    try {
        if (data.kind === "build") {
            for (const app of apps) app.dispose();
            apps = [];
            entities = [];
            snapshots = [];
            Bun.gc(true);
            for (let i = 0; i < data.count; i++) {
                const app = await createApp({
                    defaults: false,
                    plugins: [StandardPhysicsPlugin],
                    setup(world) {
                        world.resource(PhysicsWorldDefinition).workerCount = 0;
                        const ids =
                            data.scene === "cartpole" ? spawnCartpole(world) : spawnRagdoll(world);
                        entities.push(ids[1]!);
                    },
                });
                // Materialize authoring before timing, just as GPU rows are built in setup.
                for (const system of StandardPhysicsPlugin.systems!) {
                    if (system === StepPhysicsSystem) break;
                    system.update?.(app.world);
                }
                apps.push(app);
                snapshots.push(app.world.snapshot());
            }
            // Keep the warmed WASM instances: rebuilding discards their tiering and caches.
            for (let repeat = 0; repeat < 4; repeat++) {
                step(data.steps, false);
                restore();
            }
            // Warm observation extraction/transfer too, on the SAME instances.
            step(data.steps, true);
            restore();
            Bun.gc(true);
        } else if (data.kind === "restore") {
            restore();
        } else {
            step(data.steps, data.readback, data.count);
        }
        self.postMessage({ done: true });
    } catch (error) {
        self.postMessage({ error: String(error) });
    }
};
