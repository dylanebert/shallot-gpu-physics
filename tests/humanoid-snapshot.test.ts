import { expect, test } from "bun:test";
import { createApp, StandardPhysicsPlugin } from "@dylanebert/shallot";
import { getMassData, setMassData } from "@dylanebert/shallot/standard/physics";
import { HumanoidPlugin, humanoidModel, spawnHumanoid } from "../src";

test("spawned humanoid snapshots before its first tick and restores armature mass", async () => {
    let entities: number[] = [];
    const app = await createApp({
        defaults: false,
        plugins: [StandardPhysicsPlugin, HumanoidPlugin],
        setup(world) {
            entities = spawnHumanoid(world);
        },
    });
    try {
        const world = app.world;
        const spawned = world.snapshot();
        const masses = () => entities.slice(1).map((entity) => getMassData(world, entity));
        const expected = humanoidModel()
            .bodies.slice(1)
            .map((body) => {
                const [xx, xy, xz, yy, yz, zz] = body.inertia;
                return {
                    mass: body.mass,
                    center: { x: body.center[0], y: body.center[1], z: body.center[2] },
                    inertia: {
                        cx: { x: xx, y: xy, z: xz },
                        cy: { x: xy, y: yy, z: yz },
                        cz: { x: xz, y: yz, z: zz },
                    },
                };
            });
        // Compare the full tensor, including rotor inertia, rather than mass alone.
        const checkMasses = () => {
            masses().forEach((mass, i) => {
                expect(mass).not.toBeNull();
                expect(mass!.mass).toBeCloseTo(expected[i].mass, 5);
                for (const axis of ["x", "y", "z"] as const) {
                    expect(mass!.center[axis]).toBeCloseTo(expected[i].center[axis], 6);
                    for (const column of ["cx", "cy", "cz"] as const)
                        expect(mass!.inertia[column][axis]).toBeCloseTo(
                            expected[i].inertia[column][axis],
                            6,
                        );
                }
            });
        };
        world.tick();
        checkMasses();
        world.restore(spawned);
        world.tick();
        checkMasses();
        const running = world.snapshot();
        const installed = masses();
        for (let i = 0; i < 3; i++) world.tick();
        expect(masses()).toEqual(installed);
        setMassData(world, entities[1], {
            ...expected[0],
            mass: expected[0].mass * 2,
        });
        expect(masses()).not.toEqual(installed);
        world.tick();
        expect(masses()[0]!.mass).toBeCloseTo(expected[0].mass * 2, 5);
        world.restore(running);
        expect(masses()).toEqual(installed);
        world.tick();
        expect(masses()).toEqual(installed);
        world.restore(spawned);
        world.tick();
        checkMasses();
    } finally {
        app.dispose();
    }
});

test("spawnHumanoid without HumanoidPlugin fails before creating entities", async () => {
    const app = await createApp({ defaults: false, plugins: [StandardPhysicsPlugin] });
    try {
        const before = app.world.entities();
        expect(() => spawnHumanoid(app.world)).toThrow(
            "spawnHumanoid requires HumanoidPlugin in the app's plugins",
        );
        expect(app.world.entities()).toEqual(before);
    } finally {
        app.dispose();
    }
});
