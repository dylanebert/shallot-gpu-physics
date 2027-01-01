// Each model's three authorings agree with native Box3D: the rows CUDA is given, and the entities
// standard physics is given, driven as a game drives them.
import { expect, test } from "bun:test";
import {
    applyForceToCenter,
    createApp,
    FilterJoint,
    type Plugin,
    StandardPhysicsPlugin,
    Transform,
    type World,
} from "@dylanebert/shallot";
import { PhysicsWorldDefinition } from "@dylanebert/shallot/standard/physics";
import { nextState, type StepScene } from "box3d-oracle/bin/step.ts";
import {
    AntPlugin,
    antModel,
    applyAntActions,
    applyBerkeleyHumanoidTargets,
    applyGo1Targets,
    applyHumanoidActions,
    applyOp3Targets,
    BerkeleyHumanoidPlugin,
    Go1Plugin,
    HumanoidPlugin,
    humanoidModel,
    Op3Plugin,
    spawnAnt,
    spawnBerkeleyHumanoid,
    spawnCartpole,
    spawnGo1,
    spawnHumanoid,
    spawnOp3,
    spawnRagdoll,
} from "../src";
import { antRows } from "../src/ant-rows";
import { initialBroad } from "../src/batch";
import { BERKELEY_HOME, berkeleyRows, berkeleyTorques } from "../src/berkeley-rows";
import { BROAD_HEADER, broadStride } from "../src/broadphase";
import { cartpoleRows } from "../src/cartpole-rows";
import { CONTACT_FLOATS, SHAPE_FLOATS } from "../src/contacts";
import { GO1_HOME, go1Rows, go1Torques } from "../src/go1-rows";
import { ACTION_COUNT, humanoidRows, humanoidTorques } from "../src/humanoid-rows";
import { OP3_HOME, op3Rows, op3Torques } from "../src/op3-rows";
import { RACE_STEPS_PER_FRAME } from "../src/race-frame";
import { ragdollRows } from "../src/ragdoll-rows";
import { BODY_FLOATS, JOINT_FLOATS, rotate, type SceneRows } from "../src/scene";
import { antScene } from "./ant-stage";
import { berkeleyScene } from "./berkeley-scene";
import { op3Scene } from "./op3-stage";
import {
    BOX3D_SHA,
    cartpoleScene,
    compareMass,
    type Errors,
    go1Scene,
    humanoidScene,
    openStepOracle,
    ragdollScene,
} from "./step-oracle";

type Q4 = [number, number, number, number];
type V3 = [number, number, number];
const SCALE = 1.83;
const ANT_SCALE = 0.585;
const ant = antModel(ANT_SCALE);

interface Model {
    rows: SceneRows;
    scene: StepScene;
    plugin: Plugin;
    spawn(world: World): number[];
    /** An input off the model's rest, and what it does: through the public call, and as torques or forces
     * on every body, ground first. */
    inputs: number[];
    drive?(world: World, entities: number[], inputs: number[]): void;
    torques?(rotations: Q4[], inputs: number[]): V3[];
    forces?(inputs: number[]): V3[];
    collisions?: number;
    /** Frames to run, six unless the model meets its limits later. */
    frames?: number;
}
const ground: V3 = [0, 0, 0];
const near = (home: readonly number[]) => home.map((q, i) => q + 0.3 * Math.sin(3 * i + 1));
const models: Record<string, Model> = {
    cartpole: {
        rows: cartpoleRows(),
        scene: cartpoleScene(),
        plugin: StandardPhysicsPlugin,
        spawn: spawnCartpole,
        inputs: [7],
        drive: (world, [, cart], [x]) => applyForceToCenter(world, cart, { x, y: 0, z: 0 }),
        forces: ([x]) => [ground, [x, 0, 0], ground],
    },
    ragdoll: {
        rows: ragdollRows(),
        scene: ragdollScene(),
        plugin: StandardPhysicsPlugin,
        spawn: spawnRagdoll,
        inputs: [],
        frames: 90,
    },
    humanoid: {
        rows: humanoidRows(),
        scene: humanoidScene(),
        plugin: HumanoidPlugin,
        spawn: spawnHumanoid,
        inputs: Array.from({ length: ACTION_COUNT }, (_, i) => 1.5 * Math.sin(3 * i + 1)),
        drive: applyHumanoidActions,
        torques: (rotations, inputs) =>
            humanoidTorques(
                humanoidModel(),
                rotations,
                inputs.map((u) => Math.max(-1, Math.min(1, u))),
            ),
    },
    ant: {
        rows: antRows(ANT_SCALE),
        scene: antScene(ANT_SCALE),
        plugin: AntPlugin,
        spawn: (world) => spawnAnt(world, ANT_SCALE),
        inputs: [0.02, -0.03, 0.01, 0.02, -0.02, 0.03, 0.01, -1.5],
        drive: (world, entities, inputs) => applyAntActions(world, entities, inputs, ANT_SCALE),
        torques(rotations, inputs) {
            const out = rotations.map((): V3 => [0, 0, 0]);
            for (const [i, { a, b, axis }] of ant.motors.entries()) {
                const u = 150 * ANT_SCALE ** 4 * Math.max(-1, Math.min(1, inputs[i]));
                for (const [k, x] of rotate(rotations[a], axis).entries()) {
                    out[a][k] -= u * x;
                    out[b][k] += u * x;
                }
            }
            return out;
        },
    },
    go1: {
        rows: go1Rows(),
        scene: go1Scene(),
        plugin: Go1Plugin,
        spawn: spawnGo1,
        inputs: near(GO1_HOME),
        drive: applyGo1Targets,
        torques: ([, ...links], inputs) => [ground, ...go1Torques(links, inputs)],
        collisions: RACE_STEPS_PER_FRAME,
    },
    berkeley: {
        rows: berkeleyRows(),
        scene: berkeleyScene(),
        plugin: BerkeleyHumanoidPlugin,
        spawn: spawnBerkeleyHumanoid,
        inputs: near(BERKELEY_HOME),
        drive: applyBerkeleyHumanoidTargets,
        torques: ([, ...links], inputs) => [ground, ...berkeleyTorques(links, inputs)],
        collisions: RACE_STEPS_PER_FRAME,
    },
    op3: {
        rows: op3Rows(SCALE),
        scene: op3Scene(SCALE),
        plugin: Op3Plugin,
        spawn: (world) => spawnOp3(world, SCALE),
        inputs: near(OP3_HOME),
        drive: (world, entities, inputs) => applyOp3Targets(world, entities, inputs, SCALE),
        torques: ([, ...links], inputs) => [ground, ...op3Torques(links, inputs, SCALE)],
        collisions: RACE_STEPS_PER_FRAME,
    },
};

const distance = (a: ArrayLike<number>, b: readonly number[]) =>
    Math.hypot(...b.map((x, k) => x - a[k]));

for (const [name, model] of Object.entries(models)) {
    test(`${name}: its rows hold the bodies, masses, joint colors and bounds Box3D builds`, async () => {
        const { rows, scene } = model;
        const oracle = await openStepOracle(BOX3D_SHA, scene, undefined, { lanes: 0 });
        try {
            const mass: Errors = {};
            compareMass(rows, oracle, mass);
            expect(mass["body mass"]).toBeLessThan(1e-5);
            const { initial } = oracle;
            expect(rows.bodyCount).toBe(initial.bodies.length);
            for (const [i, body] of initial.bodies.entries()) {
                const row = rows.bodies.subarray(i * BODY_FLOATS, (i + 1) * BODY_FLOATS);
                expect(distance(row, body.center), `body ${i} center`).toBeLessThan(1e-6);
                expect(distance(row.subarray(4), body.rotation)).toBeLessThan(1e-6);
                expect(distance(row.subarray(60), body.origin)).toBeLessThan(1e-6);
            }
            const ids = new Uint32Array(rows.joints.buffer);
            const colors = Array.from(
                { length: rows.jointCount },
                (_, i) => ids[i * JOINT_FLOATS + 3],
            );
            const filters = (rows.filterColors ?? []).map(([, , color]) => color);
            expect([...colors, ...filters]).toEqual(initial.joints.map((j) => j.color));
            if (!rows.dynamicContacts) return;
            const shapes = rows.shapes.length / SHAPE_FLOATS;
            const broad = new Float32Array(
                initialBroad(rows, broadStride(shapes, rows.contacts.length / CONTACT_FLOATS))
                    .buffer,
            );
            expect(shapes).toBe(initial.fatAabbs.length);
            // The bodies each color's joints hold, which contacts may not share.
            const occupied = new Array(23).fill(0);
            for (const [i, { bodyA, bodyB }] of scene.joints.entries())
                for (const body of [bodyA, bodyB])
                    if (scene.bodies[body].type === "dynamic")
                        occupied[initial.joints[i].color] |= 1 << body;
            expect([...new Uint32Array(broad.buffer, 16, 23)]).toEqual(
                occupied.map((bits) => bits >>> 0),
            );
            for (const [s, { lower, upper }] of initial.fatAabbs.entries()) {
                const o = BROAD_HEADER + 8 * s;
                for (const [k, x] of [...lower, ...upper].entries()) {
                    const actual = broad[o + (k < 3 ? k : k + 1)];
                    expect(Math.abs(actual - x), `shape ${s}`).toBeLessThan(
                        1e-6 * Math.max(1, Math.abs(x)),
                    );
                }
            }
        } finally {
            oracle.close();
        }
    });

    test(`${name}: spawned and driven, it moves as native Box3D does`, async () => {
        const {
            scene,
            plugin,
            spawn,
            inputs,
            drive,
            torques,
            forces,
            collisions = 1,
            frames = 6,
        } = model;
        let entities: number[] = [];
        const app = await createApp({
            defaults: false,
            plugins: [plugin],
            setup(world) {
                entities = spawn(world);
            },
        });
        const oracle = await openStepOracle(BOX3D_SHA, scene, undefined, { lanes: 0 });
        try {
            let native = oracle.initial;
            const { contactSpeed, gravity } = app.world.resource(PhysicsWorldDefinition);
            expect(contactSpeed ?? 3).toBe(scene.world.contactSpeed ?? 3);
            expect([gravity!.x, gravity!.y, gravity!.z]).toEqual(scene.world.gravity);
            const filter = app.world.storage(FilterJoint);
            expect(
                [...app.world.query([FilterJoint])].map((e) => [
                    entities.indexOf(filter.a.get(e)),
                    entities.indexOf(filter.b.get(e)),
                ]),
            ).toEqual(
                scene.joints.filter((j) => j.kind === "filter").map((j) => [j.bodyA, j.bodyB]),
            );
            const t = app.world.storage(Transform);
            for (let frame = 0; frame < frames; frame++) {
                // The solver holds the bodies from the first tick on, and an input lasts one frame.
                const driven = frame > 0 && frame < 4;
                if (driven) drive?.(app.world, entities, inputs);
                app.world.tick();
                for (let i = 0; i < collisions; i++) {
                    const rotations = native.bodies.map((b): Q4 => [...b.rotation]);
                    const torque = driven ? torques?.(rotations, inputs) : undefined;
                    const force = driven ? forces?.(inputs) : undefined;
                    native = await oracle.step(
                        nextState(
                            native,
                            native.bodies.map((_, b) => ({
                                torque: torque?.[b],
                                force: force?.[b],
                            })),
                        ),
                    );
                }
                // The same kernel arithmetic from the same inputs: near bit-equal.
                for (const [i, e] of entities.entries()) {
                    const body = native.bodies[i];
                    const at = [t.translation.x, t.translation.y, t.translation.z].map((v) =>
                        v.get(e),
                    );
                    const q = [t.rotation.x, t.rotation.y, t.rotation.z, t.rotation.w].map((v) =>
                        v.get(e),
                    );
                    const sign =
                        q.reduce((sum, x, k) => sum + x * body.rotation[k], 0) < 0 ? -1 : 1;
                    const where = `frame ${frame} body ${i}`;
                    expect(distance(at, body.origin), where).toBeLessThan(1e-6);
                    expect(
                        distance(
                            q.map((x) => sign * x),
                            body.rotation,
                        ),
                        where,
                    ).toBeLessThan(1e-6);
                }
            }
        } finally {
            oracle.close();
            app.dispose();
        }
    });
}
