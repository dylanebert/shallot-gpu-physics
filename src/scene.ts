import type { Pose } from "./batch";

export const BODY_FLOATS = 68;
/** Stable float offsets in a body row; vectors use xyz, rotation uses xyzw. */
export const BODY_LAYOUT = Object.freeze({
    stride: BODY_FLOATS,
    position: 0,
    rotation: 4,
    linearVelocity: 8,
    angularVelocity: 12,
});
// Keep BODY_LAYOUT and the row stride fixed. The diagonal uses inverse-inertia
// column padding; the off-diagonal uses the tail padding. Zero xx means absent.
export function writeLocalInertia(
    rows: Float32Array,
    offset: number,
    [xx, xy, xz, yy, yz, zz]: readonly number[],
): void {
    rows[offset + 43] = xx;
    rows[offset + 47] = yy;
    rows[offset + 51] = zz;
    rows.set([xy, xz, yz], offset + 64);
}

export function writeLocalInertiaMatrix(
    rows: Float32Array,
    offset: number,
    [x, y, z]: readonly (readonly number[])[],
): void {
    writeLocalInertia(rows, offset, [x[0], x[1], x[2], y[1], y[2], z[2]]);
}

export const JOINT_FLOATS = 92;
export interface SceneRows {
    /** Collision passes per 60 Hz frame (default 1). */
    stepsPerFrame?: number;
    /** Solver substeps per collision pass (default 4). */
    subStepCount?: number;
    jointHertz?: number;
    /** Maximum contact push-out speed in m/s (default 3). */
    contactSpeed?: number;
    gravity: readonly [number, number, number];
    bodyCount: number;
    jointCount: number;
    colors: number[];
    bodies: Float32Array;
    joints: Float32Array;
    /** Contact rows, one per candidate shape pair; material lanes are float32. */
    contacts: Uint32Array;
    /** Scene-local shape rows shared by every world. */
    shapes: Float32Array;
    /** Packed convex hull geometry for CUDA shape rows of kind hull. */
    hulls?: Uint32Array;
    contactColors: number[];
    /** Filter joints occupy graph colors but do not enter CUDA's joint solver. */
    filterColors?: readonly (readonly [bodyA: number, bodyB: number, color: number])[];
    /** Contacts enter colors as they touch, as Box3D's constraint graph adds them;
     * otherwise each row keeps the color it was built with. */
    dynamicContacts?: boolean;
}
/** Greedy coloring: static endpoints do not occupy a color. */
export function colorJoints(
    endpoints: readonly (readonly [number, number])[],
    dynamic: ReadonlySet<number>,
): number[] {
    const occupied: Set<number>[] = [];
    return endpoints.map(([a, b]) => {
        let color = occupied.findIndex((used) => !used.has(a) && !used.has(b));
        if (color === -1) {
            color = occupied.length;
            occupied.push(new Set());
        }
        if (dynamic.has(a)) occupied[color].add(a);
        if (dynamic.has(b)) occupied[color].add(b);
        return color;
    });
}

export function rotate(
    q: readonly number[],
    v: readonly number[] | Float32Array,
): [number, number, number] {
    const [x, y, z, w] = q;
    const [a, b, c] = v;
    const tx = 2 * (y * c - z * b),
        ty = 2 * (z * a - x * c),
        tz = 2 * (x * b - y * a);
    return [
        a + w * tx + y * tz - z * ty,
        b + w * ty + z * tx - x * tz,
        c + w * tz + x * ty - y * tx,
    ];
}
export function readPose(rows: Float32Array, offset: number): Pose {
    const rotation: Pose["rotation"] = [
        rows[offset + 4],
        rows[offset + 5],
        rows[offset + 6],
        rows[offset + 7],
    ];
    const center = rotate(rotation, rows.subarray(offset + 52, offset + 55));
    return {
        position: [
            rows[offset] - center[0],
            rows[offset + 1] - center[1],
            rows[offset + 2] - center[2],
        ],
        rotation,
    };
}
