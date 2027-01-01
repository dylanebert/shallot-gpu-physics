import { expect, test } from "bun:test";
import { createApp, type Plugin, StandardPhysicsPlugin, type World } from "@dylanebert/shallot";
import { getMassData, PhysicsWorldDefinition } from "@dylanebert/shallot/standard/physics";
import {
    AntPlugin,
    antModel,
    BerkeleyHumanoidPlugin,
    berkeleyModel,
    Go1Plugin,
    go1Model,
    HumanoidPlugin,
    humanoidModel,
    Op3Plugin,
    op3Model,
    releaseBerkeleyHumanoidArmature,
    releaseGo1Armature,
    releaseOp3Armature,
    spawnAnt,
    spawnBerkeleyHumanoid,
    spawnGo1,
    spawnHumanoid,
    spawnOp3,
} from "../src";
import { BERKELEY_FLOOR_MATERIAL } from "../src/berkeley-rows";
import { go1ModelWithoutArmature } from "../src/go1-rows";

type Inertia = readonly (readonly number[])[];
interface Model {
    plugin: Plugin;
    spawn(world: World): number[];
    refusal: string;
    links: readonly { mass: number; inertia: Inertia }[];
    release?: (world: World, entities: readonly number[]) => void;
    released?: readonly { mass: number; inertia: Inertia }[];
}
const models: Record<string, Model> = {
    go1: {
        plugin: Go1Plugin,
        spawn: spawnGo1,
        refusal: "spawnGo1 requires Go1Plugin in the app's plugins",
        links: go1Model(),
        release: releaseGo1Armature,
        released: go1ModelWithoutArmature(),
    },
    op3: {
        plugin: Op3Plugin,
        spawn: (world) => spawnOp3(world, 1.83),
        refusal: "spawnOp3 requires Op3Plugin in the app's plugins",
        links: op3Model(1.83),
        release: (world, entities) => releaseOp3Armature(world, entities, 1.83),
        released: op3Model(1.83, false),
    },
    berkeley: {
        plugin: BerkeleyHumanoidPlugin,
        spawn: spawnBerkeleyHumanoid,
        refusal: "spawnBerkeleyHumanoid requires BerkeleyHumanoidPlugin in the app's plugins",
        links: berkeleyModel(),
        release: releaseBerkeleyHumanoidArmature,
        released: berkeleyModel(undefined, undefined, undefined, false),
    },
    ant: {
        plugin: AntPlugin,
        spawn: spawnAnt,
        refusal: "spawnAnt requires AntPlugin in the app's plugins",
        links: antModel().bodies,
    },
    humanoid: {
        plugin: HumanoidPlugin,
        spawn: spawnHumanoid,
        refusal: "spawnHumanoid requires HumanoidPlugin in the app's plugins",
        links: humanoidModel()
            .bodies.slice(1)
            .map(({ mass, inertia: [xx, xy, xz, yy, yz, zz] }) => ({
                mass,
                inertia: [
                    [xx, xy, xz],
                    [xy, yy, yz],
                    [xz, yz, zz],
                ],
            })),
    },
};

function expectLinks(world: World, entities: readonly number[], links: Model["links"]) {
    for (const [i, link] of links.entries()) {
        const { mass, inertia } = getMassData(world, entities[i + 1])!;
        expect(mass).toBeCloseTo(link.mass, 5);
        for (const [r, row] of [inertia.cx, inertia.cy, inertia.cz].entries())
            for (const [c, x] of [row.x, row.y, row.z].entries())
                expect(x, `link ${i} [${r}][${c}]`).toBeCloseTo(link.inertia[r][c], 6);
    }
}

for (const [name, model] of Object.entries(models))
    test(`${name}: its links keep their mass through snapshots, and a release holds whenever it comes`, async () => {
        const open = async (plugin: Plugin, setup: (world: World) => void) =>
            createApp({ defaults: false, plugins: [plugin], setup });
        const bare = await open(StandardPhysicsPlugin, () => {});
        try {
            const before = bare.world.entities();
            expect(() => model.spawn(bare.world)).toThrow(new Error(model.refusal));
            expect(bare.world.entities()).toEqual(before);
        } finally {
            bare.dispose();
        }
        let entities: number[] = [];
        const app = await open(model.plugin, (world) => {
            entities = model.spawn(world);
        });
        const { world } = app;
        try {
            const spawned = world.snapshot();
            world.tick();
            expectLinks(world, entities, model.links);
            world.restore(spawned);
            world.tick();
            expectLinks(world, entities, model.links);
            const { release, released } = model;
            if (!release || !released) return;
            release(world, entities);
            expectLinks(world, entities.slice(1), released.slice(1));
            world.tick();
            expectLinks(world, entities.slice(1), released.slice(1));
            // Before the solver holds the bodies.
            world.restore(spawned);
            release(world, entities);
            world.tick();
            expectLinks(world, entities.slice(1), released.slice(1));
        } finally {
            app.dispose();
        }
    });

test("a Berkeley Humanoid's floor friction leaves other pairs their own", async () => {
    const app = await createApp({
        defaults: false,
        plugins: [BerkeleyHumanoidPlugin],
        setup: (world) => void spawnBerkeleyHumanoid(world),
    });
    try {
        const mix = app.world.resource(PhysicsWorldDefinition).frictionCallback!;
        expect(mix(app.world, 0.6, BERKELEY_FLOOR_MATERIAL, 0, 0n)).toBe(0.6);
        expect(mix(app.world, 0, 0n, 0.6, BERKELEY_FLOOR_MATERIAL)).toBe(0.6);
        expect(mix(app.world, 0, 0n, 0, 0n)).toBe(0);
        // A Go1 in the same world, its feet on its own ground.
        expect(mix(app.world, 0.6, 0n, 0.6, 0n)).toBe(0.6);
    } finally {
        app.dispose();
    }
});
