import { expect, test } from "bun:test";
import { createApp, GlobalTransform, Shape, Transform, type World } from "@dylanebert/shallot";
import { getContactData } from "@dylanebert/shallot/standard/physics";
import type { StepResult } from "box3d-oracle/bin/step.ts";
import {
    applyBerkeleyHumanoidTargets,
    BERKELEY_HOME,
    BerkeleyHumanoidPlugin,
    berkeleyModel,
    spawnBerkeleyHumanoid,
} from "../src/berkeley";
import { CudaBerkeleyHumanoidBatch, CudaGo1Batch, CudaOp3Batch, cudaAvailable } from "../src/cuda";
import { applyGo1Targets, GO1_HOME, Go1Plugin, go1Model, spawnGo1 } from "../src/go1";
import { qmul, rotate } from "../src/humanoid-rows";
import { applyOp3Targets, OP3_HOME, Op3Plugin, op3Model, spawnOp3 } from "../src/op3";
import { OP3_CONTACT_EXCLUDES, op3Rows } from "../src/op3-rows";
import { BODY_FLOATS, readPose } from "../src/scene";
import { op3Scene } from "./op3-stage";
import { rolloutStep } from "./rollout-parity";
import { BOX3D_SHA, openStepOracle } from "./step-oracle";

const worlds = 3;
for (const scene of [
    {
        name: "Berkeley",
        steps: 220,
        plugin: BerkeleyHumanoidPlugin,
        model: berkeleyModel(),
        spawn: spawnBerkeleyHumanoid,
        drive: (w: World, ids: number[]) => applyBerkeleyHumanoidTargets(w, ids, BERKELEY_HOME),
        open: () => new CudaBerkeleyHumanoidBatch(worlds),
    },
    {
        name: "Go1",
        steps: 120,
        plugin: Go1Plugin,
        model: go1Model(),
        spawn: spawnGo1,
        drive: (w: World, ids: number[]) => applyGo1Targets(w, ids, GO1_HOME),
        open: () => new CudaGo1Batch(worlds),
        tip: { q: [1, 0, 0, 0], lift: 0.39 },
    },
    ...[1, 1.83].map((scale) => ({
        name: `OP3 ${scale}x`,
        scale,
        steps: 120,
        plugin: Op3Plugin,
        model: op3Model(scale),
        spawn: (w: World) => spawnOp3(w, scale),
        drive: (w: World, ids: number[]) => applyOp3Targets(w, ids, OP3_HOME, scale),
        open: () => new CudaOp3Batch(worlds, scale),
        tip: {
            // At 1×, tip past the symmetric side pose to avoid a sole clipping tie
            // before the rollout reaches the speculative-switch branch.
            q: scale === 1 ? [0, 0, 0.8, 0.6] : [0, 0, Math.SQRT1_2, Math.SQRT1_2],
            lift: 0.15 * scale,
        },
    })),
]) {
    test.skipIf(!cudaAvailable())(
        `CUDA ${scene.name}: tipped trunk lands on the deck like standard physics`,
        async () => {
            const tip = "tip" in scene ? scene.tip : undefined;
            const initial =
                tip &&
                scene.model.map((b) => {
                    const [x, y, z] = rotate(tip.q, b.position);
                    return [
                        x,
                        y + tip.lift,
                        z,
                        0,
                        ...qmul(tip.q, b.rotation),
                        0,
                        0,
                        0,
                        0,
                        0,
                        0,
                        0,
                        0,
                    ];
                });
            let ids: number[] = [];
            const app = await createApp({
                defaults: false,
                plugins: [scene.plugin],
                setup(world) {
                    ids = scene.spawn(world);
                    const t = world.storage(Transform);
                    initial?.forEach(([x, y, z, , qx, qy, qz, qw], i) => {
                        t.translation.set(ids[i + 1], x, y, z);
                        t.rotation.set(ids[i + 1], qx, qy, qz, qw);
                    });
                },
            });
            const batch = scene.open();
            const scale = "scale" in scene ? scene.scale : undefined;
            const oracle =
                scale === undefined
                    ? undefined
                    : await openStepOracle(BOX3D_SHA, op3Scene(scale), undefined, { lanes: 0 });
            const rows = scale && op3Rows(scale);
            let native: StepResult | undefined;
            let firstSwitch: string | undefined;
            try {
                if (initial)
                    batch.reset(
                        new Uint32Array(worlds).fill(1),
                        Float32Array.from(
                            Array.from({ length: worlds }, () => initial.flat()).flat(),
                        ),
                    );
                const { world } = app;
                const t = world.storage(GlobalTransform);
                const shape = world.storage(Shape);
                const trunkShapes = [...world.query([Shape])].filter(
                    (e) => shape.body.get(e) === ids[1],
                );
                let landed = 0;
                let first:
                    | { step: number; body: number; world: number; metres: number; radians: number }
                    | undefined;
                let maxMetres = 0,
                    maxRadians = 0;
                for (let step = 1; step <= scene.steps; step++) {
                    scene.drive(world, ids);
                    world.tick();
                    for (let collision = 0; collision < 4; collision++) {
                        if (oracle && rows && batch instanceof CudaOp3Batch && !firstSwitch) {
                            batch.applyTargets();
                            const physicsStep = 4 * (step - 1) + collision + 1;
                            const port = {
                                capture: () => batch.capture(),
                                restore: () => batch.restore(),
                                step: batch.stepPhysics.bind(batch),
                                rows: batch.rows.bind(batch),
                            };
                            if (scale === 1 && physicsStep === 1) {
                                let stepped = false;
                                const corruptWriteback = {
                                    ...port,
                                    step: () => {
                                        batch.stepPhysics();
                                        stepped = true;
                                    },
                                    rows: (count: number, first: number) => {
                                        const snapshot = batch.rows(count, first);
                                        if (!stepped) return snapshot;
                                        const bodies = snapshot.bodies.slice();
                                        // Corrupt the completed frame's trunk orientation, not its input.
                                        const floats = new Float32Array(bodies.buffer);
                                        const lane = BODY_FLOATS + 4;
                                        const q = Array.from(floats.subarray(lane, lane + 4));
                                        floats.set(qmul([0, 1, 0, 0], q), lane);
                                        return { ...snapshot, bodies };
                                    },
                                };
                                await expect(
                                    rolloutStep(
                                        corruptWriteback,
                                        rows,
                                        oracle,
                                        native,
                                        0,
                                        physicsStep,
                                        OP3_CONTACT_EXCLUDES.length,
                                        1e-3,
                                    ),
                                ).rejects.toThrow("shared-input writeback pose");
                            }
                            const match = await rolloutStep(
                                port,
                                rows,
                                oracle,
                                native,
                                0,
                                physicsStep,

                                OP3_CONTACT_EXCLUDES.length,
                                1e-3,
                            );
                            native = match.result;
                            firstSwitch = match.divergence;
                        }
                        batch.stepPhysics();
                    }
                    const cuda = new Float32Array(batch.bodyRows().buffer);
                    if (
                        !landed &&
                        trunkShapes.some((e) => {
                            const c = getContactData(world, ids[0], e);
                            return c?.manifolds
                                .slice(0, c.manifoldCount)
                                .some((m) =>
                                    m.points
                                        .slice(0, m.pointCount)
                                        .some((p) => p.totalNormalImpulse > 0),
                                );
                        })
                    )
                        landed = step;
                    for (let i = 1; i < ids.length; i++) {
                        const e = ids[i];
                        const p = [
                            t.translation.x.get(e),
                            t.translation.y.get(e),
                            t.translation.z.get(e),
                        ];
                        const q = [
                            t.rotation.x.get(e),
                            t.rotation.y.get(e),
                            t.rotation.z.get(e),
                            t.rotation.w.get(e),
                        ];
                        for (let w = 0; w < worlds; w++) {
                            const pose = readPose(cuda, (w * ids.length + i) * BODY_FLOATS);
                            if (oracle && !firstSwitch && w > 0)
                                expect(pose).toEqual(readPose(cuda, i * BODY_FLOATS));
                            const metres = Math.hypot(...p.map((v, j) => v - pose.position[j]));
                            const sign =
                                q.reduce((sum, v, j) => sum + v * pose.rotation[j], 0) < 0 ? -1 : 1;
                            const radians =
                                2 * Math.hypot(...q.map((v, j) => v - sign * pose.rotation[j]));
                            if (!first && !(metres <= 1e-3 && radians <= 1e-3))
                                first = { step, body: i, world: w, metres, radians };
                            maxMetres = Math.max(maxMetres, metres);
                            maxRadians = Math.max(maxRadians, radians);
                        }
                    }
                }
                console.log(
                    JSON.stringify({
                        scene: scene.name,
                        landed,
                        firstSwitch,
                        standardFirst: first,
                        maxMetres,
                        maxRadians,
                    }),
                );
                expect(landed).toBeGreaterThan(0);
                expect(scene.steps - landed).toBeGreaterThanOrEqual(60);
                expect(batch.validationError()).toBeUndefined();
                if (!oracle) expect(first).toBeUndefined();
            } finally {
                await oracle?.close();
                batch.dispose();
                await app.dispose();
            }
        },
        "scale" in scene ? 120_000 : undefined,
    );
}
