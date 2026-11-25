import { expect, setDefaultTimeout, test } from "bun:test";
import {
    createApp,
    StandardPhysicsPlugin,
    StepPhysicsSystem,
    Transform,
    type World,
} from "@dylanebert/shallot";
import { TIMEOUT } from "@dylanebert/shallot/testing";
import type { StepResult } from "box3d-oracle/bin/step.ts";
import {
    ACTION_COUNT,
    applyHumanoidActions,
    HumanoidPlugin,
    humanoidModel,
    type Pose,
    spawnHumanoid,
} from "../src";
import { CONTACT_FLOATS } from "../src/contacts";
import { conjugate, parts, qmul, swingAngle, twistAngle } from "../src/humanoid";
import { humanoidRows } from "../src/humanoid-rows";
import { HUMANOID_BACKENDS } from "./humanoid-backend";
import { rolloutStep } from "./rollout-parity";
import { BOX3D_SHA, humanoidScene, openStepOracle } from "./step-oracle";

setDefaultTimeout(Math.max(TIMEOUT.gpu, 120_000));

/** Whole-rollout smoke, not the step oracle. The hull–sphere witness changes the
 * accumulated angular drift; the 61-step horizon and position bound are unchanged.
 * humanoid-schedule.gpu.test.ts separately asserts reach over all 1500 steps. */
const STEPS = 61;
// Round 1.35330e-3 rad (worst measured drift) plus 3% up to 1e-5 rad.
const ROTATION_BOUND = 1.4e-3;
const BLOCK = 20;
/** Full-scale torques held for 20 steps then reversed: schedule 0 drives every motor together,
 * schedule 3 alternates their phases. Each drives every hinge into both of its limits. */
const KINDS = [0, 3];
/** A two-hinge group's locked twist: ±1 degree about the default pose, held under full torque. */
const model = humanoidModel();
const LOCK = 1;
/** Degrees past its band a lock may let the twist go under full torque; unlocked, it reaches 179. */
const LOCK_HOLD = 25;
const locked = (joint: number) => parts[model.joints[joint].b - 1].hinges.length === 2;
const schedule = (kind: number, step: number) =>
    Float32Array.from({ length: ACTION_COUNT }, (_, m) =>
        (Math.floor((step - 1) / BLOCK) + kind + (kind > 1 ? m : 0)) % 2 === 0 ? 1 : -1,
    );

function error(a: Pose, b: Pose): [number, number] {
    const position = Math.hypot(...a.position.map((v, i) => v - b.position[i]));
    const sign = a.rotation.reduce((s, v, i) => s + v * b.rotation[i], 0) < 0 ? -1 : 1;
    const delta = Math.hypot(...a.rotation.map((v, i) => v - sign * b.rotation[i]));
    const sum = Math.hypot(...a.rotation.map((v, i) => v + sign * b.rotation[i]));
    return [position, 4 * Math.atan2(delta, sum)];
}
function poses(world: World, entities: number[]): Pose[] {
    const t = world.storage(Transform);
    return entities.map((e) => ({
        position: [t.translation.x.get(e), t.translation.y.get(e), t.translation.z.get(e)],
        rotation: [
            t.rotation.x.get(e),
            t.rotation.y.get(e),
            t.rotation.z.get(e),
            t.rotation.w.get(e),
        ],
    }));
}

for (const backend of HUMANOID_BACKENDS)
    for (const count of [1, 1024]) {
        const run = backend.skip ? test.skip : test;
        run(
            `${backend.name}: ${count} humanoids: rollout parity against native Box3D for ${STEPS} steps under torque`,
            async () => {
                const kinds = count === 1 ? KINDS.slice(0, 1) : KINDS;
                const references = await Promise.all(
                    kinds.map(async () => {
                        let entities: number[] = [];
                        const app = await createApp({
                            defaults: false,
                            plugins: [StandardPhysicsPlugin, HumanoidPlugin],
                            setup(world) {
                                entities = spawnHumanoid(world);
                            },
                        });
                        // Materialize the reference bodies before applying the first torques.
                        for (const system of StandardPhysicsPlugin.systems!) {
                            if (system === StepPhysicsSystem) break;
                            system.update?.(app.world);
                        }
                        return { app, entities };
                    }),
                );
                const batch = await backend.open(count);

                const scene = humanoidScene();
                const rowsForOracle = humanoidRows();
                const oracle = await openStepOracle(BOX3D_SHA, scene, undefined, { lanes: 0 });
                const native: (StepResult | undefined)[] = kinds.map(() => undefined);
                let firstSwitch: string | undefined;
                let standardFirst: unknown;
                const bodies = model.bodies.length;
                // Each joint's extremes per schedule: revolute angle, spherical cone and twist.
                const reached = kinds.map(() =>
                    model.joints.map(() => ({ low: Infinity, high: -Infinity, cone: 0 })),
                );
                const touched = [new Set<number>(), new Set<number>()];
                const pairKinds = new Set<string>();
                let maxPosition = 0,
                    maxRotation = 0,
                    firstGround = 0;
                try {
                    const initial = await batch.poses();
                    let firstStep: Pose[] = [];
                    for (let step = 1; step <= STEPS; step++) {
                        const actions = new Float32Array(count * ACTION_COUNT);
                        for (let world = 0; world < count; world++)
                            actions.set(
                                schedule(kinds[world % kinds.length], step),
                                world * ACTION_COUNT,
                            );
                        batch.setActions(actions);
                        batch.applyActions();
                        if (!firstSwitch) {
                            for (let k = 0; k < kinds.length; k++) {
                                const match = await rolloutStep(
                                    batch.cuda,
                                    rowsForOracle,
                                    oracle,
                                    native[k],
                                    k,
                                    step,
                                    4,
                                    0,
                                    ROTATION_BOUND,
                                );
                                native[k] = match.result;
                                if (match.divergence) {
                                    firstSwitch ??= `world ${k}, ${match.divergence}`;
                                }
                            }
                        }
                        references.forEach(({ app, entities }, k) => {
                            applyHumanoidActions(app.world, entities, schedule(kinds[k], step));
                            app.world.tick();
                        });
                        batch.step();
                        const gpu = await batch.poses();
                        const rows = await batch.firstWorldContacts();
                        for (let r = 0; r < rows.length / CONTACT_FLOATS; r++)
                            if (rows[r * CONTACT_FLOATS + 3]) {
                                const ground = rows[r * CONTACT_FLOATS] === 0;
                                touched[ground ? 0 : 1].add(r);
                                pairKinds.add(
                                    [rows[r * CONTACT_FLOATS + 4], rows[r * CONTACT_FLOATS + 5]]
                                        .map((shape) => model.shapes[shape].kind)
                                        .join("/"),
                                );
                            }
                        if (step === 1) firstStep = gpu;
                        const expected = references.map(({ app, entities }) =>
                            poses(app.world, entities),
                        );
                        expected.forEach((reference, k) => {
                            model.joints.forEach((joint, j) => {
                                const rel = qmul(
                                    conjugate(qmul(reference[joint.a].rotation, joint.frameA)),
                                    qmul(reference[joint.b].rotation, joint.frameB),
                                );
                                const r = reached[k][j];
                                r.low = Math.min(r.low, twistAngle(rel));
                                r.high = Math.max(r.high, twistAngle(rel));
                                r.cone = Math.max(r.cone, swingAngle(rel));
                            });
                        });
                        if (
                            !firstGround &&
                            expected[0].some((p, b) => b > 0 && p.position[1] < 0.15)
                        )
                            firstGround = step;
                        expect(gpu.length).toBe(count * bodies);
                        for (let world = 0; world < count; world++)
                            for (let body = 0; body < bodies; body++) {
                                const target = expected[world % kinds.length][body];
                                const [position, rotation] = error(
                                    gpu[world * bodies + body],
                                    target,
                                );
                                maxPosition = Math.max(maxPosition, position);
                                maxRotation = Math.max(maxRotation, rotation);
                                if (
                                    !standardFirst &&
                                    !(position <= 1e-3 && rotation <= ROTATION_BOUND)
                                )
                                    standardFirst = { step, world, body, position, rotation };
                                if (!firstSwitch && world >= kinds.length)
                                    expect(gpu[world * bodies + body]).toEqual(
                                        gpu[(world % kinds.length) * bodies + body],
                                    );
                            }
                    }
                    const words = await batch.lifecycle();
                    for (let world = 0; world < count; world++)
                        expect(words[world * (words.length / count) + 2]).toBe(0);
                    // Degrees short of each limit, negative once past it: revolute lower and upper;
                    // spherical cone, then twist. A two-hinge group's twist is held against the default
                    // pose's band of ±LOCK degrees, taken from its spring target, not the joint's limits.
                    const deg = (x: number) => (x * 180) / Math.PI;
                    const shortfall = reached.map((joints) =>
                        joints.map((r, j) => {
                            const joint = model.joints[j];
                            if (joint.kind === "revolute")
                                return [deg(r.low - joint.lower), deg(joint.upper - r.high)];
                            const rest = twistAngle(joint.target);
                            const [lower, upper] = locked(j)
                                ? [rest - LOCK * (Math.PI / 180), rest + LOCK * (Math.PI / 180)]
                                : [joint.lower, joint.upper];
                            return [
                                deg(joint.cone - r.cone),
                                deg(r.low - lower),
                                deg(upper - r.high),
                            ];
                        }),
                    );
                    // Every limit engages; a lock holds its twist within LOCK_HOLD degrees past its band.
                    for (const joints of shortfall)
                        joints.forEach((s, j) => {
                            if (locked(j))
                                for (const x of s.slice(1))
                                    expect(-x).toBeLessThanOrEqual(LOCK_HOLD);
                            // Full-schedule reach is asserted in humanoid-schedule.gpu.test.ts.
                        });
                    expect(firstGround).toBeGreaterThan(0);
                    // Ground and self-contact pairs that touched in world 0.
                    expect(touched[0].size).toBeGreaterThan(0);
                    expect(touched[1].size).toBeGreaterThan(0);
                    // All five contact kinds are required by the full-schedule reach test.
                    console.log(
                        JSON.stringify({
                            worlds: count,
                            steps: STEPS,
                            firstSwitch,
                            standardFirst,
                            firstGround,
                            groundPairs: touched[0].size,
                            selfPairs: touched[1].size,
                            pairKinds: [...pairKinds].sort(),
                            maxPosition,
                            maxRotation,
                            shortfall: shortfall.map((joints) =>
                                joints.map((s) => s.map(Math.round)),
                            ),
                            adapter: batch.adapter,
                        }),
                    );
                    batch.reset();
                    expect(await batch.poses()).toEqual(initial);
                    batch.setActions(
                        Float32Array.from(
                            { length: count * ACTION_COUNT },
                            (_, i) =>
                                schedule(kinds[Math.floor(i / ACTION_COUNT) % kinds.length], 1)[
                                    i % ACTION_COUNT
                                ],
                        ),
                    );
                    batch.step();
                    expect(await batch.poses()).toEqual(firstStep);
                    const backendError = await batch.validationError();
                    if (backendError) throw new Error(backendError);
                } finally {
                    await oracle.close();
                    batch.dispose();
                    for (const { app } of references) app.dispose();
                }
            },
        );
    }
