import { test as bunTest, expect } from "bun:test";
import { TIMEOUT } from "@dylanebert/shallot/testing";
import { CONTACT_FLOATS, SHAPE_FLOATS, SHAPE_KIND } from "../src/contacts";
import { CudaRagdollBatch, cudaAvailable } from "../src/cuda";
import { BODY_FLOATS } from "../src/scene";

function boxPair(kind: number, position: number[], geometry: number[], contacts?: Uint32Array) {
    const shapes = new Float32Array(2 * SHAPE_FLOATS);
    const ids = new Uint32Array(shapes.buffer);
    ids.set([0, SHAPE_KIND.box]);
    ids.set([1, kind], SHAPE_FLOATS);
    shapes.set([1, 1, 1, 0.05], 8);
    shapes.set(geometry, SHAPE_FLOATS + 4);
    const bodies = new Float32Array(2 * BODY_FLOATS);
    bodies[7] = bodies[BODY_FLOATS + 7] = 1;
    bodies.set(position, BODY_FLOATS);
    bodies.set(position, BODY_FLOATS + 60);
    bodies[BODY_FLOATS + 23] = bodies[BODY_FLOATS + 24] = 1;
    if (!contacts) {
        contacts = new Uint32Array(CONTACT_FLOATS);
        contacts.set([0, 1, 0xffffffff, 0, 0, 1]);
    }
    return new CudaRagdollBatch(1, {
        gravity: [0, 0, 0],
        bodyCount: 2,
        jointCount: 0,
        colors: [0],
        bodies,
        joints: new Float32Array(),
        contacts,
        shapes,
        contactColors: [0],
        dynamicContacts: true,
    });
}

function manifold(batch: CudaRagdollBatch, count: number, normal: number[], separation: number) {
    batch.step({ substep: 0, stage: "velocities" });
    const row = batch.rows().contacts;
    const f = new Float32Array(row.buffer);
    expect(row[3]).toBe(count);
    for (const [axis, n] of normal.entries()) expect(Math.abs(f[12 + axis] - n)).toBeLessThan(2e-5);
    for (let i = 0; i < count; i++)
        expect(Math.abs(f[52 + 16 * i + 14] - separation)).toBeLessThan(2e-5);
    return {
        cache: f[11],
        cachedSeparation: f[15],
        features: Array.from({ length: count }, (_, i) => f[52 + 16 * i + 13]),
    };
}

const test = bunTest.skipIf(!cudaAvailable());

test(
    "cuda: box–box SAT clips four face contacts",
    () => {
        const position = 1.375;
        const geometry = [0, 0, 0, 0, 0.5, 0.5, 0.5, 0.05];
        const batch = boxPair(SHAPE_KIND.box, [0, position, 0], geometry);
        try {
            const cold = manifold(batch, 4, [0, 1, 0], -0.125);
            expect(cold.cache).not.toBe(0);
            expect(cold.cachedSeparation).toBe(-0.125);
            // Move less than the SAT cache's 0.005 m slop. The manifold follows
            // the new pose, but a hit preserves the previous cached separation.
            const shift = 1 / 256;
            const y = Float32Array.of(position + shift);
            batch.writeBodies(BODY_FLOATS + 1, y);
            batch.writeBodies(BODY_FLOATS + 61, y);
            const warm = manifold(batch, 4, [0, 1, 0], -0.125 + shift);
            expect(warm.cachedSeparation).toBe(cold.cachedSeparation);
            expect(warm.features).toEqual(cold.features);
        } finally {
            batch.dispose();
        }
    },
    TIMEOUT.gpu,
);

const capsule = [0, -1.5, 0, 0.25, 0, 1.5, 0, 0.05];

test(
    "cuda: box–capsule clips two shallow face contacts",
    () => {
        // Pinned Box3D's +x shallow-face fixture from box-capsule.cuda.cu.
        const batch = boxPair(SHAPE_KIND.capsule, [1.125, 0, 0], capsule);
        try {
            const cold = manifold(batch, 2, [1, 0, 0], -0.125);
            // Ignore the row's encoding tag; require a nonempty simplex.
            expect(cold.cache & 7).not.toBe(0);
            expect(manifold(batch, 2, [1, 0, 0], -0.125)).toEqual(cold);
        } finally {
            batch.dispose();
        }
    },
    TIMEOUT.gpu,
);

test(
    "cuda: a separated box–capsule pair clears stored impulses",
    () => {
        const storedImpulse = 44; // storedF then storedR in the contact row
        const contacts = new Uint32Array(CONTACT_FLOATS);
        contacts.set([0, 1, 0, 1, 0, 1, 3]); // active and previously touching
        new Float32Array(contacts.buffer).set([0.2, 0.3, 0, 0.4, 0.1], storedImpulse);
        // Gap 0.035 m: outside the 0.02 m speculative margin but inside the fat AABBs.
        const batch = boxPair(SHAPE_KIND.capsule, [1.285, 0, 0], capsule, contacts);
        try {
            batch.step({ substep: 0, stage: "velocities" });
            const row = batch.rows().contacts;
            expect(row[3]).toBe(0);
            expect(row[6] & (4 | 16)).toBe(16); // separated without deleting the pair
            expect(row.slice(storedImpulse, storedImpulse + 8)).toEqual(new Uint32Array(8));
        } finally {
            batch.dispose();
        }
    },
    TIMEOUT.gpu,
);
