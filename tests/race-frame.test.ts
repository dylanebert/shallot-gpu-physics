import { expect, test } from "bun:test";
import { Body, BodyType, createApp, Shape, Transform } from "@dylanebert/shallot";
import { PhysicsWorldDefinition, setLinearVelocity } from "@dylanebert/shallot/standard/physics";
import {
    applyGo1Targets,
    BerkeleyHumanoidPlugin,
    GO1_HOME,
    Go1Plugin,
    Op3Plugin,
    releaseGo1Armature,
    spawnBerkeleyHumanoid,
    spawnGo1,
    spawnOp3,
} from "../src";

test("mixed race bodies advance one frame in one world tick", async () => {
    let probe = -1;
    const app = await createApp({
        defaults: false,
        plugins: [Go1Plugin, Op3Plugin, BerkeleyHumanoidPlugin],
        setup(world) {
            spawnGo1(world);
            spawnOp3(world, 1.83);
            spawnBerkeleyHumanoid(world);
            const definition = world.resource(PhysicsWorldDefinition);
            definition.gravity = { x: 0, y: 0, z: 0 };
            // The heat builder still writes its legacy contact settings after spawning.
            definition.enableContinuous = true;
            definition.subStepCount = 16;
            definition.contactSpeed = 3 * Math.sqrt(0.585);
            probe = world.create();
            world.add(probe, Transform, { translation: [0, 5, 0] });
            world.add(probe, Body, { type: BodyType.Dynamic });
            world.add(probe, Shape, { radius: 0.1 });
        },
    });
    try {
        const { world } = app;
        world.tick();
        setLinearVelocity(world, probe, { x: 1, y: 0, z: 0 });
        world.tick();
        expect(world.storage(Transform).translation.x.get(probe)).toBeCloseTo(1 / 60, 6);
        const definition = world.resource(PhysicsWorldDefinition);
        expect(definition.subStepCount).toBe(4);
        expect(definition.contactSpeed).toBe(3);
        expect(definition.enableContinuous).toBe(false);
    } finally {
        app.dispose();
    }
});

test("pending race targets survive snapshot but do not drive a released body", async () => {
    let entities: number[] = [];
    const app = await createApp({
        defaults: false,
        plugins: [Go1Plugin],
        setup(world) {
            entities = spawnGo1(world);
        },
    });
    try {
        const { world } = app;
        const t = world.storage(Transform);
        const rotations = () =>
            entities
                .slice(1)
                .map((e) => [
                    t.rotation.x.get(e),
                    t.rotation.y.get(e),
                    t.rotation.z.get(e),
                    t.rotation.w.get(e),
                ]);
        world.tick();
        const idle = world.snapshot();
        applyGo1Targets(
            world,
            entities,
            GO1_HOME.map((q) => q + 0.4),
        );
        const queued = world.snapshot();
        world.tick();
        const driven = rotations();
        world.restore(queued);
        world.tick();
        expect(rotations()).toEqual(driven);
        world.restore(idle);
        releaseGo1Armature(world, entities);
        world.tick();
        const released = rotations();
        expect(released).not.toEqual(driven);
        world.restore(queued);
        releaseGo1Armature(world, entities);
        world.tick();
        expect(rotations()).toEqual(released);
    } finally {
        app.dispose();
    }
});
