// What a batch keeps between calls: held inputs, live contacts, the snapshot, the device's reset
// buffers, and nothing after disposal.
import { test as bunTest, expect } from "bun:test";
import type { BatchRows } from "../src/batch";
import { BROAD_HEADER } from "../src/broadphase";
import { CONTACT_FLOATS, SHAPE_FLOATS } from "../src/contacts";
import { cudaAvailable } from "../src/cuda";
import { BODY_FLOATS, readPose, rotate } from "../src/scene";
import { BATCHES, type BatchKind, draws, random, resetBody, resetStates } from "./batches";

const test = bunTest.skipIf(!cudaAvailable());
/** One more than a block of 64 per-world threads, and odd, since the solver takes worlds in pairs. */
const WORLDS = 65;
const KEYS = ["bodies", "joints", "contacts", "broad"] as const;

/** Every word of each world against the batch it must match. */
function expectWorlds(actual: BatchRows, reference: (world: number) => BatchRows, at: string) {
    for (const key of KEYS) {
        const stride = actual[key].length / WORLDS;
        for (let w = 0; w < WORLDS; w++) {
            const other = reference(w)[key];
            for (let i = w * stride; i < (w + 1) * stride; i++)
                if (actual[key][i] !== other[i])
                    throw new Error(`${at}: world ${w}, ${key} word ${i - w * stride}`);
        }
    }
}

function touching(rows: BatchRows) {
    const worlds = new Set<number>();
    const stride = rows.contacts.length / WORLDS;
    for (let i = 0; i < rows.contacts.length; i += CONTACT_FLOATS)
        if (rows.contacts[i + 6] & 2) worlds.add(Math.floor(i / stride));
    return worlds.size;
}

/** A reset world holds its state, and bounds that hold its shapes where they now are. */
function expectReset(kind: BatchKind, rows: BatchRows, states: Float32Array, world: number) {
    const { bodyCount, shapes } = kind.rows;
    const floats = new Float32Array(rows.bodies.buffer);
    const first = world * bodyCount * BODY_FLOATS;
    for (let b = 1; b < bodyCount; b++)
        for (const [lane, value] of resetBody(kind, states, world, b)) {
            const actual = floats[first + b * BODY_FLOATS + lane];
            if (!(Math.abs(actual - value) < 1e-6))
                throw new Error(`world ${world}, body ${b}, lane ${lane}: ${actual}, not ${value}`);
        }
    const ids = new Uint32Array(shapes.buffer);
    const fat = new Float32Array(rows.broad.buffer).subarray(
        (world * rows.broad.length) / WORLDS + BROAD_HEADER,
    );
    for (let s = 0; s < shapes.length / SHAPE_FLOATS; s++) {
        const { position, rotation } = readPose(
            floats,
            first + ids[s * SHAPE_FLOATS] * BODY_FLOATS,
        );
        const local = shapes.subarray(s * SHAPE_FLOATS + 4, s * SHAPE_FLOATS + 7);
        for (const [k, x] of rotate(rotation, local).entries()) {
            expect(fat[8 * s + k]).toBeLessThan(position[k] + x);
            expect(fat[8 * s + 4 + k]).toBeGreaterThan(position[k] + x);
        }
    }
}

for (const kind of BATCHES)
    test(`${kind.name}: resets, snapshots and held inputs stay in their worlds`, () => {
        const draw = random(7);
        const open = () => kind.open(WORLDS);
        const main = open(),
            unreset = open(),
            fresh = open();
        const all = [main, unreset, fresh];
        const write = (to: typeof all) => {
            const values = draws(kind, WORLDS, draw);
            for (const o of to) o.write(values);
        };
        const step = (of: typeof all, frames: number) => {
            for (let i = 0; i < frames; i++) for (const o of of) o.batch.step();
        };
        try {
            for (let i = 0; i < 5; i++) {
                write([main, unreset]);
                step([main, unreset], 10);
            }
            // A body written since the last step has left its bounds, which its next step moves, not a
            // reset of other worlds.
            for (const { batch } of [main, unreset])
                batch.writeBodies(61 + BODY_FLOATS, Float32Array.of(50));
            const dirty = main.batch.rows();
            if (kind.rows.contacts.length) expect(touching(dirty)).toBeGreaterThan(WORLDS / 2);

            write(all);
            const states = resetStates(kind, WORLDS, draw);
            const mask = Uint32Array.from({ length: WORLDS }, () => Number(draw() > 0));
            mask[0] = 0;
            const reference = (reset: BatchRows, kept: BatchRows) => (w: number) =>
                mask[w] ? reset : kept;
            main.batch.reset(mask, states);
            fresh.batch.reset(new Uint32Array(WORLDS).fill(1), states);
            const start = fresh.batch.rows();
            for (let w = 0; w < WORLDS; w++) expectReset(kind, start, states, w);
            expectWorlds(main.batch.rows(), reference(start, dirty), "reset");

            // The inputs written before the reset still hold.
            for (let i = 0; i < 3; i++) {
                step(all, 4);
                expectWorlds(
                    main.batch.rows(),
                    reference(fresh.batch.rows(), unreset.batch.rows()),
                    `frame ${4 * (i + 1)}`,
                );
            }

            // The device keeps the mask and states a reset was given.
            const before = main.batch.rows();
            for (const { batch } of [main, fresh]) batch.resetFromDevice();
            expectWorlds(main.batch.rows(), reference(start, before), "resetFromDevice");
            step(all, 4);
            expectWorlds(
                main.batch.rows(),
                reference(fresh.batch.rows(), unreset.batch.rows()),
                "frame after resetFromDevice",
            );

            // A snapshot holds rows, not inputs.
            main.batch.capture();
            const captured = main.batch.rows();
            step([main], 3);
            const ahead = main.batch.rows();
            write([main]);
            step([main], 3);
            main.batch.restore();
            expectWorlds(main.batch.rows(), () => captured, "restore");
            step([main], 3);
            if (kind.inputs)
                expect(() => expectWorlds(main.batch.rows(), () => ahead, "")).toThrow();
            else expectWorlds(main.batch.rows(), () => ahead, "replay");
            main.batch.restore();
            step([main], 3);
            const again = main.batch.rows();
            main.batch.restore();
            step([main], 3);
            expectWorlds(main.batch.rows(), () => again, "replay");
            expect(main.batch.rows(2, 3).contacts).toEqual(
                again.contacts.slice(
                    (3 * again.contacts.length) / WORLDS,
                    (5 * again.contacts.length) / WORLDS,
                ),
            );
            expect(main.batch.validationError()).toBeUndefined();
        } finally {
            for (const { batch } of all) batch.dispose();
        }
    });

for (const kind of BATCHES)
    test(`${kind.name}: a world steps alike in a batch of 1 and of ${kind.wide}`, () => {
        const draw = random(11);
        const one = kind.open(1),
            many = kind.open(kind.wide);
        try {
            for (let frame = 0; frame < 30; frame++) {
                if (frame % 10 === 0) {
                    const values = draws(kind, 1, draw);
                    one.write(values);
                    const every = new Float32Array(kind.wide * kind.inputs);
                    for (let w = 0; w < kind.wide; w++) every.set(values, w * kind.inputs);
                    many.write(every);
                }
                one.batch.step();
                many.batch.step();
                // shared() holds every world to the first.
                const a = many.batch.shared(frame, "step"),
                    b = one.batch.rows();
                for (const key of KEYS) expect(a[key], `frame ${frame} ${key}`).toEqual(b[key]);
            }
        } finally {
            one.batch.dispose();
            many.batch.dispose();
        }
    });

test("shared() names the rows in which one world differs", () => {
    const { batch } = BATCHES[0].open(WORLDS);
    const { bodyCount, jointCount, joints } = BATCHES[0].rows;
    try {
        batch.step();
        batch.capture();
        batch.shared(0, "step");
        const last = WORLDS - 1;
        batch.writeBodies((last * bodyCount + 3) * BODY_FLOATS + 9, Float32Array.of(9));
        expect(() => batch.shared(1, "write")).toThrow(
            new Error("step 1 write: worlds differ in row mask 0x1"),
        );
        batch.restore();
        batch.shared(2, "restore");
        const row = joints.length / jointCount;
        batch.writeJoints((last * jointCount + 2) * row + 57, Float32Array.of(9));
        expect(() => batch.shared(3, "write")).toThrow(
            new Error("step 3 write: worlds differ in row mask 0x2"),
        );
        // A different motion parts the contacts and their bounds too.
        batch.writeBodies((last * bodyCount + 1) * BODY_FLOATS + 9, Float32Array.of(90));
        batch.step();
        expect(() => batch.shared(4, "step")).toThrow(
            new Error("step 4 step: worlds differ in row mask 0xf"),
        );
    } finally {
        batch.dispose();
    }
});

test("a batch names its device buffers, and nothing works after disposal", () => {
    for (const kind of BATCHES) {
        const { batch, write } = kind.open(2);
        const pointers = (batch as unknown as { devicePointers?(): Record<string, bigint> })
            .devicePointers;
        if (pointers) {
            const found = pointers.call(batch);
            expect(Object.keys(found)).toEqual(kind.pointers);
            expect(new Set(Object.values(found)).size).toBe(kind.pointers.length);
            for (const address of Object.values(found)) expect(address).toBeGreaterThan(0n);
        }
        batch.dispose();
        const states = resetStates(kind, 2, random(1));
        const calls: Record<string, () => unknown> = {
            step: () => batch.step(),
            stepPhysics: () => batch.stepPhysics(),
            rows: () => batch.rows(),
            capture: () => batch.capture(),
            restore: () => batch.restore(),
            shared: () => batch.shared(0, ""),
            reset: () => batch.reset(new Uint32Array(2), states),
            resetFromDevice: () => batch.resetFromDevice(),
            writeBodies: () => batch.writeBodies(0, new Float32Array(1)),
            stepTiming: () => batch.stepTiming(),
            ...(kind.inputs ? { write: () => write(draws(kind, 2, random(1))) } : {}),
            ...(pointers ? { devicePointers: () => pointers.call(batch) } : {}),
        };
        for (const [name, call] of Object.entries(calls))
            expect(call, `${kind.name} ${name}`).toThrow(new Error("CUDA step is disposed"));
        expect(batch.validationError()).toBe("CUDA step is disposed");
    }
});

test("a stop counts its substeps across a frame's collision passes", () => {
    const { batch } = BATCHES.find(({ name }) => name === "Go1")!.open(1);
    try {
        batch.capture();
        for (let i = 0; i < 2; i++) batch.stepPhysics();
        batch.stepPhysics({ substep: 1, stage: "solve" });
        const passes = batch.rows();
        batch.restore();
        batch.step({ substep: 9, stage: "solve" });
        expect(batch.rows()).toEqual(passes);
        // A whole frame is its passes.
        batch.restore();
        for (let i = 0; i < 4; i++) batch.stepPhysics();
        const frame = batch.rows();
        batch.restore();
        batch.step();
        expect(batch.rows()).toEqual(frame);
    } finally {
        batch.dispose();
    }
});

test("a batch steps at Box3D's float32 interval and the rates it allows there", () => {
    const f = Math.fround;
    for (const kind of BATCHES) {
        const { stepsPerFrame = 1, subStepCount = 4, jointHertz = 60 } = kind.rows;
        const { batch } = kind.open(1);
        try {
            const dt = f(f(1 / 60) / stepsPerFrame);
            const invH = f(subStepCount * f(1 / dt));
            const rates = [Math.min(jointHertz, f(0.25 * invH)), Math.min(30, f(0.125 * invH))];
            const timing = batch.stepTiming();
            expect(timing.h, kind.name).toBe(f(dt / subStepCount));
            // At the default step the port compiles in 60 and 30 Hz, one float32 above Box3D's.
            const compiled = stepsPerFrame === 1 && subStepCount === 4;
            expect([timing.jointHertz, timing.contactHertz], kind.name).toEqual(
                compiled ? [60, 30] : rates,
            );
            if (compiled) expect(rates).toEqual([f(60 - 2 ** -18), f(30 - 2 ** -19)]);
        } finally {
            batch.dispose();
        }
    }
});
