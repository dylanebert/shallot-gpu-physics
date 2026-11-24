import { BROAD_HEADER, NO_ID } from "./broadphase";
import { CONTACT_FLOATS, SHAPE_FLOATS, SHAPE_KIND } from "./contacts";
import { BODY_FLOATS, JOINT_FLOATS, rotate, type SceneRows } from "./scene";

/** World-major rows as raw 32-bit words. */
export interface BatchRows {
    bodies: Uint32Array;
    joints: Uint32Array;
    contacts: Uint32Array;
    broad: Uint32Array;
}

/** Stop after the specified stage of a zero-based substep. */
export interface StageStop {
    substep: number;
    stage: "velocities" | "warm" | "solve" | "positions" | "relax";
    /** CUDA does not support stopping at an individual graph color. */
    color?: number;
}

export interface Pose {
    position: [number, number, number];
    rotation: [number, number, number, number];
}

/** One world's contact lifecycle state before its first step: fat AABBs at shape
 * creation, joint colors' bodies, no contacts. */
export function initialBroad(scene: SceneRows, words: number): Uint32Array {
    const state = new Uint32Array(words);
    const floats = new Float32Array(state.buffer);
    const shapeCount = scene.shapes.length / SHAPE_FLOATS;
    const contactCount = scene.contacts.length / CONTACT_FLOATS;
    const shapeIds = new Uint32Array(scene.shapes.buffer, scene.shapes.byteOffset);
    const jointIds = new Uint32Array(scene.joints.buffer, scene.joints.byteOffset);
    const dynamic = (body: number) => scene.bodies[body * BODY_FLOATS + 24] > 0;
    for (let j = 0; j < scene.jointCount; j++) {
        const [a, b, , color] = jointIds.subarray(j * JOINT_FLOATS, j * JOINT_FLOATS + 4);
        for (const body of [a, b]) if (dynamic(body)) state[4 + color] |= 1 << body;
    }
    for (const [a, b, color] of scene.filterColors ?? []) {
        for (const body of [a, b]) if (dynamic(body)) state[4 + color] |= 1 << body;
    }
    const speculative = 0.02;
    for (let s = 0; s < shapeCount; s++) {
        const o = s * SHAPE_FLOATS;
        const body = shapeIds[o] * BODY_FLOATS;
        const p = scene.bodies.subarray(body, body + 3);
        const q = Array.from(scene.bodies.subarray(body + 4, body + 8));
        const center = rotate(q, scene.bodies.subarray(body + 52, body + 55));
        const origin = [0, 1, 2].map((k) => p[k] - center[k]);
        let lower: number[], upper: number[];
        if (shapeIds[o + 1] >= SHAPE_KIND.box) {
            // A hull uses its local AABB's center and half-extents.
            const ext = scene.shapes.subarray(o + 8, o + 11);
            const axes = [rotate(q, [1, 0, 0]), rotate(q, [0, 1, 0]), rotate(q, [0, 0, 1])];
            const half = [0, 1, 2].map((k) =>
                axes.reduce((sum, axis, i) => sum + Math.abs(axis[k]) * ext[i], 0),
            );
            const offset = rotate(q, scene.shapes.subarray(o + 4, o + 7));
            const padding =
                speculative + (dynamic(shapeIds[o]) ? scene.shapes[o + 11] : speculative);
            lower = origin.map((v, k) => v + offset[k] - half[k] - padding);
            upper = origin.map((v, k) => v + offset[k] + half[k] + padding);
        } else {
            const r = scene.shapes[o + 7],
                margin = scene.shapes[o + 11];
            const p1 = rotate(q, scene.shapes.subarray(o + 4, o + 7)).map((v, k) => v + origin[k]);
            const p2 = rotate(q, scene.shapes.subarray(o + 8, o + 11)).map((v, k) => v + origin[k]);
            lower = p1.map((v, k) => Math.min(v, p2[k]) - r - speculative - margin);
            upper = p1.map((v, k) => Math.max(v, p2[k]) + r + speculative + margin);
        }
        floats.set(lower, BROAD_HEADER + 8 * s);
        floats.set(upper, BROAD_HEADER + 8 * s + 4);
    }
    const rows = BROAD_HEADER + 8 * shapeCount + contactCount;
    state.fill(NO_ID, rows, rows + contactCount);
    return state;
}
