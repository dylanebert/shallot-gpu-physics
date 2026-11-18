// Translated from MuJoCo Playground's dm_control_suite/xmls/humanoid.xml at d59156e0
// (Apache-2.0, after DeepMind's dm_control) onto Box3D's bodies, joints and contacts.
// Box3D-derived rows: Copyright (c) 2026 Erin Catto. MIT license: ../LICENSE-BOX3D.
import {
    applyTorque,
    Body,
    BodyType,
    Hulls,
    type Plugin,
    RevoluteJoint,
    recoverResource,
    Shape,
    ShapeKind,
    SphericalJoint,
    Transform,
    type World,
} from "@dylanebert/shallot";
import {
    PhysicsWorldDefinition,
    StandardPhysicsPlugin,
    SyncPhysicsConstraintsSystem,
    SyncPhysicsSystem,
    setMassData,
} from "@dylanebert/shallot/standard/physics";
import { NO_ID } from "./broadphase";
import { CONTACT_FLOATS, SHAPE_FLOATS, SHAPE_KIND } from "./contacts";
import { BODY_FLOATS, colorJoints, JOINT_FLOATS, type SceneRows } from "./scene";

type V3 = [number, number, number];
type Q4 = [number, number, number, number];
interface Hinge {
    axis: V3;
    pos: V3;
    range: [number, number];
    stiffness: number;
    damping: number;
    armature: number;
}
/** A capsule from `from` to `to`, or a sphere at `from`. */
interface Geom {
    from: V3;
    to?: V3;
    radius: number;
}
interface Part {
    name: string;
    parent: number;
    pos: V3;
    /** MJCF order: w, x, y, z. */
    quat?: Q4;
    geoms: Geom[];
    hinges: Hinge[];
    /** Cone of a hinge group, in degrees, fitted by tests/humanoid-fit.test.ts. */
    cone?: number;
}

const big = (axis: V3, pos: V3, range: [number, number], stiffness = 10): Hinge => ({
    axis,
    pos,
    range,
    stiffness,
    damping: 5,
    armature: 0.01, // Inherited from humanoid.xml's body-class joint default.
});
const small = (axis: V3, pos: V3, range: [number, number], stiffness = 1): Hinge => ({
    axis,
    pos,
    range,
    stiffness,
    damping: 0.2,
    armature: 0.01, // Inherited from humanoid.xml's body-class joint default.
});
const O: V3 = [0, 0, 0];
/** humanoid.xml's bodies in MuJoCo's z-up body frames. Jointless head and hands are
 * welded to torso and lower arms, so their geoms join those bodies. */
export const parts: readonly Part[] = [
    {
        name: "torso",
        parent: -1,
        pos: [0, 0, 1.5],
        geoms: [
            { from: [0, -0.07, 0], to: [0, 0.07, 0], radius: 0.07 },
            { from: [-0.01, -0.06, -0.12], to: [-0.01, 0.06, -0.12], radius: 0.06 },
            { from: [0, 0, 0.19], radius: 0.09 },
        ],
        hinges: [],
    },
    {
        name: "lower_waist",
        parent: 0,
        pos: [-0.01, 0, -0.26],
        quat: [1, 0, -0.002, 0],
        geoms: [{ from: [0, -0.06, 0], to: [0, 0.06, 0], radius: 0.06 }],
        hinges: [
            big([0, 0, 1], [0, 0, 0.065], [-45, 45], 20),
            big([0, 1, 0], [0, 0, 0.065], [-75, 30]),
        ],
        cone: 52,
    },
    {
        name: "pelvis",
        parent: 1,
        pos: [0, 0, -0.165],
        quat: [1, 0, -0.002, 0],
        geoms: [{ from: [-0.02, -0.07, 0], to: [-0.02, 0.07, 0], radius: 0.09 }],
        hinges: [big([1, 0, 0], [0, 0, 0.1], [-35, 35])],
    },
    {
        name: "right_thigh",
        parent: 2,
        pos: [0, -0.1, -0.04],
        geoms: [{ from: [0, 0, 0], to: [0, 0.01, -0.34], radius: 0.06 }],
        hinges: [
            big([1, 0, 0], O, [-25, 5]),
            big([0, 0, 1], O, [-60, 35]),
            big([0, 1, 0], O, [-110, 20], 20),
        ],
        cone: 30,
    },
    {
        name: "right_shin",
        parent: 3,
        pos: [0, 0.01, -0.403],
        geoms: [{ from: [0, 0, 0], to: [0, 0, -0.3], radius: 0.049 }],
        hinges: [small([0, -1, 0], [0, 0, 0.02], [-160, 2])],
    },
    {
        name: "right_foot",
        parent: 4,
        pos: [0, 0, -0.39],
        geoms: [
            { from: [-0.07, -0.02, 0], to: [0.14, -0.04, 0], radius: 0.027 },
            { from: [-0.07, 0, 0], to: [0.14, 0.02, 0], radius: 0.027 },
        ],
        hinges: [
            small([0, 1, 0], [0, 0, 0.08], [-50, 50], 6),
            small([1, 0, 0.5], [0, 0, 0.04], [-50, 50], 3),
        ],
        cone: 54,
    },
    {
        name: "left_thigh",
        parent: 2,
        pos: [0, 0.1, -0.04],
        geoms: [{ from: [0, 0, 0], to: [0, -0.01, -0.34], radius: 0.06 }],
        hinges: [
            big([-1, 0, 0], O, [-25, 5]),
            big([0, 0, -1], O, [-60, 35]),
            big([0, 1, 0], O, [-120, 20], 20),
        ],
        cone: 30,
    },
    {
        name: "left_shin",
        parent: 6,
        pos: [0, -0.01, -0.403],
        geoms: [{ from: [0, 0, 0], to: [0, 0, -0.3], radius: 0.049 }],
        hinges: [small([0, -1, 0], [0, 0, 0.02], [-160, 2])],
    },
    {
        name: "left_foot",
        parent: 7,
        pos: [0, 0, -0.39],
        geoms: [
            { from: [-0.07, 0.02, 0], to: [0.14, 0.04, 0], radius: 0.027 },
            { from: [-0.07, 0, 0], to: [0.14, -0.02, 0], radius: 0.027 },
        ],
        hinges: [
            small([0, 1, 0], [0, 0, 0.08], [-50, 50], 6),
            small([1, 0, 0.5], [0, 0, 0.04], [-50, 50], 3),
        ],
        cone: 54,
    },
    {
        name: "right_upper_arm",
        parent: 0,
        pos: [0, -0.17, 0.06],
        geoms: [{ from: [0, 0, 0], to: [0.16, -0.16, -0.16], radius: 0.04 }],
        hinges: [small([2, 1, 1], O, [-85, 60]), small([0, -1, 1], O, [-85, 60])],
        cone: 74,
    },
    {
        name: "right_lower_arm",
        parent: 9,
        pos: [0.18, -0.18, -0.18],
        geoms: [
            { from: [0.01, 0.01, 0.01], to: [0.17, 0.17, 0.17], radius: 0.031 },
            { from: [0.18, 0.18, 0.18], radius: 0.04 },
        ],
        hinges: [small([0, -1, 1], O, [-90, 50], 0)],
    },
    {
        name: "left_upper_arm",
        parent: 0,
        pos: [0, 0.17, 0.06],
        geoms: [{ from: [0, 0, 0], to: [0.16, 0.16, -0.16], radius: 0.04 }],
        hinges: [small([2, -1, 1], O, [-60, 85]), small([0, 1, 1], O, [-60, 85])],
        cone: 74,
    },
    {
        name: "left_lower_arm",
        parent: 11,
        pos: [0.18, 0.18, -0.18],
        geoms: [
            { from: [0.01, -0.01, 0.01], to: [0.17, -0.17, 0.17], radius: 0.031 },
            { from: [0.18, -0.18, 0.18], radius: 0.04 },
        ],
        hinges: [small([0, -1, -1], O, [-90, 50], 0)],
    },
];
/** humanoid.xml's actuators in order: part, hinge within the part, gear. Controls clamp to ±1. */
export const motors: readonly (readonly [number, number, number])[] = [
    [1, 1, 40], // abdomen_y
    [1, 0, 40], // abdomen_z
    [2, 0, 40], // abdomen_x
    [3, 0, 40], // right_hip_x
    [3, 1, 40], // right_hip_z
    [3, 2, 120], // right_hip_y
    [4, 0, 80], // right_knee
    [5, 1, 20], // right_ankle_x
    [5, 0, 20], // right_ankle_y
    [6, 0, 40], // left_hip_x
    [6, 1, 40], // left_hip_z
    [6, 2, 120], // left_hip_y
    [7, 0, 80], // left_knee
    [8, 1, 20], // left_ankle_x
    [8, 0, 20], // left_ankle_y
    [9, 0, 20], // right_shoulder1
    [9, 1, 20], // right_shoulder2
    [10, 0, 40], // right_elbow
    [11, 0, 20], // left_shoulder1
    [11, 1, 20], // left_shoulder2
    [12, 0, 40], // left_elbow
];
export const ACTION_COUNT = motors.length;

const DENSITY = 1000;
const GRAVITY = 9.81;
/** humanoid.xml's body geoms: friction 0.7 at condim 1; the floor: friction 1 at condim 3.
 * MuJoCo mixes by maximum friction and condim, so only floor contacts have friction. */
const BODY_FRICTION = 0.7;
const FLOOR_FRICTION = 1;
const FLOOR_MATERIAL = 1n;
/** Stiffness-free hinges keep their damping on a spring this soft. */
const DAMPING_HERTZ = 0.01;
/** Degrees of roll a two-hinge group's locked twist allows either side of the default pose. */
const LOCK_SLACK = 1;
/** The floor plane becomes a box this far from the origin, top face at y = 0. */
const GROUND_HALF_EXTENT = 100;

const deg = Math.PI / 180;
const f = Math.fround;
const add = (a: readonly number[], b: readonly number[]): V3 => [
    a[0] + b[0],
    a[1] + b[1],
    a[2] + b[2],
];
const sub = (a: readonly number[], b: readonly number[]): V3 => [
    a[0] - b[0],
    a[1] - b[1],
    a[2] - b[2],
];
const scale = (a: readonly number[], s: number): V3 => [a[0] * s, a[1] * s, a[2] * s];
const dot = (a: readonly number[], b: readonly number[]) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const cross = (a: readonly number[], b: readonly number[]): V3 => [
    a[1] * b[2] - a[2] * b[1],
    a[2] * b[0] - a[0] * b[2],
    a[0] * b[1] - a[1] * b[0],
];
const unit = (a: readonly number[]): V3 => scale(a, 1 / Math.hypot(a[0], a[1], a[2]));
export const qmul = (a: readonly number[], b: readonly number[]): Q4 => [
    a[3] * b[0] + b[3] * a[0] + a[1] * b[2] - a[2] * b[1],
    a[3] * b[1] + b[3] * a[1] + a[2] * b[0] - a[0] * b[2],
    a[3] * b[2] + b[3] * a[2] + a[0] * b[1] - a[1] * b[0],
    a[3] * b[3] - a[0] * b[0] - a[1] * b[1] - a[2] * b[2],
];
export const conjugate = (q: readonly number[]): Q4 => [-q[0], -q[1], -q[2], q[3]];
export const rotate = (q: readonly number[], v: readonly number[]): V3 => {
    const p = qmul(qmul(q, [v[0], v[1], v[2], 0]), conjugate(q));
    return [p[0], p[1], p[2]];
};
export const axisAngle = (axis: readonly number[], angle: number): Q4 => {
    const a = unit(axis),
        s = Math.sin(angle / 2);
    return [a[0] * s, a[1] * s, a[2] * s, Math.cos(angle / 2)];
};
/** Rotation whose columns are the orthonormal x, y and z. */
export function basis(x: V3, y: V3, z: V3): Q4 {
    const m = [
        [x[0], y[0], z[0]],
        [x[1], y[1], z[1]],
        [x[2], y[2], z[2]],
    ];
    const trace = m[0][0] + m[1][1] + m[2][2];
    let q: Q4;
    if (trace > 0) {
        const s = Math.sqrt(trace + 1) * 2;
        q = [(m[2][1] - m[1][2]) / s, (m[0][2] - m[2][0]) / s, (m[1][0] - m[0][1]) / s, s / 4];
    } else if (m[0][0] > m[1][1] && m[0][0] > m[2][2]) {
        const s = Math.sqrt(1 + m[0][0] - m[1][1] - m[2][2]) * 2;
        q = [s / 4, (m[0][1] + m[1][0]) / s, (m[0][2] + m[2][0]) / s, (m[2][1] - m[1][2]) / s];
    } else if (m[1][1] > m[2][2]) {
        const s = Math.sqrt(1 + m[1][1] - m[0][0] - m[2][2]) * 2;
        q = [(m[0][1] + m[1][0]) / s, s / 4, (m[1][2] + m[2][1]) / s, (m[0][2] - m[2][0]) / s];
    } else {
        const s = Math.sqrt(1 + m[2][2] - m[0][0] - m[1][1]) * 2;
        q = [(m[0][2] + m[2][0]) / s, (m[1][2] + m[2][1]) / s, s / 4, (m[1][0] - m[0][1]) / s];
    }
    const length = Math.hypot(...q);
    return q.map((v) => v / length) as Q4;
}
/** Box3D b3GetTwistAngle and b3GetSwingAngle about frame z. */
export const twistAngle = (q: readonly number[]) =>
    2 * (q[3] < 0 ? Math.atan2(-q[2], -q[3]) : Math.atan2(q[2], q[3]));
export const swingAngle = (q: readonly number[]) =>
    2 * Math.atan2(Math.hypot(q[0], q[1]), Math.hypot(q[2], q[3]));

type M3 = number[][];
const madd = (a: M3, b: M3, s = 1): M3 => a.map((row, i) => row.map((x, j) => x + s * b[i][j]));
const eye = (s: number): M3 => [0, 1, 2].map((i) => [0, 1, 2].map((j) => (i === j ? s : 0)));
export function invert(m: M3): M3 {
    const c = [
        cross(m[1] as V3, m[2] as V3),
        cross(m[2] as V3, m[0] as V3),
        cross(m[0] as V3, m[1] as V3),
    ];
    const d = dot(m[0], c[0]);
    return [0, 1, 2].map((i) => [0, 1, 2].map((j) => c[j][i] / d));
}
const mulMV = (m: M3, v: readonly number[]): V3 => [dot(m[0], v), dot(m[1], v), dot(m[2], v)];
/** R m Rᵀ for rotation q. */
function rotateMatrix(q: Q4, m: M3): M3 {
    const r = [rotate(q, [1, 0, 0]), rotate(q, [0, 1, 0]), rotate(q, [0, 0, 1])];
    // Columns of R are r[k]; (R m Rᵀ)_ij = Σ r[a]_i m_ab r[b]_j.
    return [0, 1, 2].map((i) =>
        [0, 1, 2].map((j) => {
            let s = 0;
            for (let a = 0; a < 3; a++)
                for (let b = 0; b < 3; b++) s += r[a][i] * m[a][b] * r[b][j];
            return s;
        }),
    );
}

/** MuJoCo's z-up world mapped to y-up: (x, y, z) becomes (x, z, -y). */
export const UP: Q4 = [-Math.SQRT1_2, 0, 0, Math.SQRT1_2];
const mjQuat = (q?: Q4): Q4 => {
    if (!q) return [0, 0, 0, 1];
    const length = Math.hypot(...q);
    return [q[1] / length, q[2] / length, q[3] / length, q[0] / length];
};

const r32 = Math.fround;
type F3 = [number, number, number];
/** Column-major 3x3, as b3Matrix3. */
type C3 = [F3, F3, F3];
const add32 = (a: F3, b: F3): F3 => [r32(a[0] + b[0]), r32(a[1] + b[1]), r32(a[2] + b[2])];
const mulSV32 = (s: number, a: F3): F3 => [r32(s * a[0]), r32(s * a[1]), r32(s * a[2])];
const mulAdd32 = (a: F3, s: number, b: F3): F3 => [
    r32(a[0] + r32(s * b[0])),
    r32(a[1] + r32(s * b[1])),
    r32(a[2] + r32(s * b[2])),
];
const dot32 = (a: F3, b: F3) => r32(r32(r32(a[0] * b[0]) + r32(a[1] * b[1])) + r32(a[2] * b[2]));
const cross32 = (a: F3, b: F3): F3 => [
    r32(r32(a[1] * b[2]) - r32(a[2] * b[1])),
    r32(r32(a[2] * b[0]) - r32(a[0] * b[2])),
    r32(r32(a[0] * b[1]) - r32(a[1] * b[0])),
];
const diag32 = (x: number, y: number, z: number): C3 => [
    [x, 0, 0],
    [0, y, 0],
    [0, 0, z],
];
const addMM32 = (a: C3, b: C3): C3 => [add32(a[0], b[0]), add32(a[1], b[1]), add32(a[2], b[2])];
const mulMV32 = (m: C3, a: F3): F3 =>
    [0, 1, 2].map((k) =>
        r32(r32(r32(m[0][k] * a[0]) + r32(m[1][k] * a[1])) + r32(m[2][k] * a[2])),
    ) as F3;
const mulMM32 = (a: C3, b: C3): C3 => [mulMV32(a, b[0]), mulMV32(a, b[1]), mulMV32(a, b[2])];
const transpose32 = (m: C3): C3 => [
    [m[0][0], m[1][0], m[2][0]],
    [m[0][1], m[1][1], m[2][1]],
    [m[0][2], m[1][2], m[2][2]],
];
/** b3RotateVector in float32. */
function rotate32(q: readonly number[], v: F3): F3 {
    const qv: F3 = [q[0], q[1], q[2]];
    const t2 = mulAdd32(cross32(qv, v), q[3], v);
    return mulAdd32(v, 2, cross32(qv, t2));
}
/** b3MakeMatrixFromQuat. */
function matrix32(q: readonly number[]): C3 {
    const [x, y, z, w] = q;
    const [xx, yy, zz] = [r32(x * x), r32(y * y), r32(z * z)];
    const [xy, xz, xw] = [r32(x * y), r32(x * z), r32(x * w)];
    const [yz, yw, zw] = [r32(y * z), r32(y * w), r32(z * w)];
    return [
        [r32(1 - r32(2 * r32(yy + zz))), r32(2 * r32(xy + zw)), r32(2 * r32(xz - yw))],
        [r32(2 * r32(xy - zw)), r32(1 - r32(2 * r32(xx + zz))), r32(2 * r32(yz + xw))],
        [r32(2 * r32(xz + yw)), r32(2 * r32(yz - xw)), r32(1 - r32(2 * r32(xx + yy)))],
    ];
}
/** B3_PI as Box3D's float literal rounds it. */
const PI32 = r32(Math.PI);
/** b3ComputeCapsuleMass and b3ComputeSphereMass in float32, in Box3D's operation order. */
function geomMass32(g: Geom): { mass: number; center: F3; inertia: C3 } {
    const r = r32(g.radius);
    const c1 = g.from.map(r32) as F3;
    const sphereMass = r32(r32(r32(r32(r32(r32(4 / 3) * PI32) * r) * r) * r) * DENSITY);
    if (!g.to) {
        const i = r32(r32(r32(0.4 * sphereMass) * r) * r);
        return { mass: sphereMass, center: c1, inertia: diag32(i, i, i) };
    }
    const c2 = g.to.map(r32) as F3;
    const d: F3 = [r32(c2[0] - c1[0]), r32(c2[1] - c1[1]), r32(c2[2] - c1[2])];
    const h = r32(Math.sqrt(dot32(d, d)));
    const cylinderMass = r32(r32(r32(r32(PI32 * r) * r) * h) * DENSITY);
    const ixx = r32(r32(cylinderMass * r32(r32(r32(3 * r) * r) + r32(h * h))) / 12);
    const iyy = r32(r32(r32(0.5 * cylinderMass) * r) * r);
    const is = r32(r32(r32(0.4 * sphereMass) * r) * r);
    const inertia = addMM32(diag32(ixx, iyy, ixx), diag32(is, is, is));
    const steiner = r32(r32(r32(0.125 * sphereMass) * r32(r32(3 * r) + r32(2 * h))) * h);
    inertia[0][0] = r32(inertia[0][0] + steiner);
    inertia[2][2] = r32(inertia[2][2] + steiner);
    let rotation: C3 = diag32(1, 1, 1);
    if (r32(h * h) > 1000 * 1.17549435e-38) {
        const ls = dot32(d, d);
        const s = ls > 1000 * 1.17549435e-38 ? r32(1 / r32(Math.sqrt(ls))) : 0;
        const direction = mulSV32(s, d);
        // b3ComputeQuatBetweenUnitVectors(y, direction), normalized at the end.
        const y: F3 = [0, 1, 0];
        const m: F3 = [0, 1, 2].map((k) => r32(r32(0.5 * y[k]) + r32(0.5 * direction[k]))) as F3;
        const tolerance = r32(100 * 1.1920929e-7);
        let q: number[];
        if (dot32(m, m) > r32(tolerance * tolerance)) q = [...cross32(y, m), dot32(y, m)];
        else q = [0, y[2], -y[1], 0];
        const lq = r32(
            r32(r32(r32(q[0] * q[0]) + r32(q[1] * q[1])) + r32(q[2] * q[2])) + r32(q[3] * q[3]),
        );
        const sq = lq > 1000 * 1.17549435e-38 ? r32(1 / r32(Math.sqrt(lq))) : 0;
        rotation = matrix32(q.map((x) => r32(sq * x)));
    }
    return {
        mass: r32(sphereMass + cylinderMass),
        center: mulSV32(0.5, add32(c1, c2)),
        inertia: mulMM32(rotation, mulMM32(inertia, transpose32(rotation))),
    };
}
/** b3UpdateBodyMassData in float32: shapes in Box3D's body list order, newest first. */
function box3dMass(geoms: readonly Geom[], hinges: readonly Hinge[]) {
    const masses = geoms.map(geomMass32).reverse();
    let mass = 0;
    let center: F3 = [0, 0, 0];
    for (const m of masses) {
        mass = r32(mass + m.mass);
        center = mulAdd32(center, m.mass, m.center);
    }
    const invMass = r32(1 / mass);
    center = mulSV32(invMass, center);
    let inertia = diag32(0, 0, 0);
    for (const m of masses) {
        const [x, y, z] = [0, 1, 2].map((k) => r32(center[k] - m.center[k]));
        const ixy = r32(r32(-m.mass * x) * y),
            ixz = r32(r32(-m.mass * x) * z),
            iyz = r32(r32(-m.mass * y) * z);
        const steiner: C3 = [
            [r32(m.mass * r32(r32(y * y) + r32(z * z))), ixy, ixz],
            [ixy, r32(m.mass * r32(r32(x * x) + r32(z * z))), iyz],
            [ixz, iyz, r32(m.mass * r32(r32(x * x) + r32(y * y)))],
        ];
        inertia = addMM32(inertia, addMM32(m.inertia, steiner));
    }
    // Box3D has no joint-space armature: carry each rotor on its child body.
    // Unlike MuJoCo, this also resists absolute, not just relative, rotation.
    for (const hinge of hinges) {
        const axis = unit(hinge.axis);
        for (let row = 0; row < 3; row++) {
            for (let col = 0; col < 3; col++) {
                inertia[row][col] = r32(inertia[row][col] + hinge.armature * axis[row] * axis[col]);
            }
        }
    }
    // b3InvertT: columns are the cofactor rows over the determinant.
    const det = dot32(inertia[0], cross32(inertia[1], inertia[2]));
    const invDet = r32(1 / det);
    const columns: C3 = [
        mulSV32(invDet, cross32(inertia[1], inertia[2])),
        mulSV32(invDet, cross32(inertia[2], inertia[0])),
        mulSV32(invDet, cross32(inertia[0], inertia[1])),
    ];
    return {
        mass,
        center,
        // Box3D's stored local inertia, i00, i01, i02, i11, i12, i22.
        inertia: [
            inertia[0][0],
            inertia[1][0],
            inertia[2][0],
            inertia[1][1],
            inertia[2][1],
            inertia[2][2],
        ],
        // Row-major, as the model's matrices: entry [row][col] is column col's row.
        inverseInertia: [0, 1, 2].map((row) => [0, 1, 2].map((col) => columns[col][row])),
    };
}

export interface HumanoidBody {
    position: V3;
    rotation: Q4;
    mass: number;
    center: V3;
    /** Inverse inertia about the center, body frame. */
    inverseInertia: M3;
    /** Box3D's stored local inertia: i00, i01, i02, i11, i12, i22. */
    inertia: number[];
}
export interface HumanoidJoint {
    kind: "revolute" | "spherical";
    /** Body indices, ground at zero. */
    a: number;
    b: number;
    anchorA: V3;
    anchorB: V3;
    frameA: Q4;
    frameB: Q4;
    hertz: number;
    dampingRatio: number;
    lower: number;
    upper: number;
    cone: number;
    target: Q4;
}
export interface HumanoidMotor {
    a: number;
    b: number;
    gear: number;
    /** The hinge axis is fixed in body a's frame, in body b's, or follows hinges first and last. */
    frame: "a" | "b" | "between";
    axis: V3;
    /** For "between": motors whose axes it is perpendicular to, and its sign. */
    first: number;
    last: number;
    sign: number;
}
export interface HumanoidShape {
    body: number;
    kind: (typeof SHAPE_KIND)[keyof typeof SHAPE_KIND];
    a: V3;
    b: V3;
    radius: number;
    /** Box3D b3ComputeShapeMargin's fat-AABB margin. */
    margin: number;
    /** Shallot spawn order, which is the kernel's shape id order. */
    entity: number;
}

/** The translated model in y-up Box3D terms. Body zero is the ground; bodies follow `parts`. */
export function humanoidModel() {
    const worldPoses: { position: V3; rotation: Q4 }[] = [];
    for (const part of parts) {
        const parent = worldPoses[part.parent] ?? {
            position: [0, 0, 0] as V3,
            rotation: [0, 0, 0, 1] as Q4,
        };
        worldPoses.push({
            position: add(parent.position, rotate(parent.rotation, part.pos)),
            rotation: qmul(parent.rotation, mjQuat(part.quat)),
        });
    }
    const bodies: HumanoidBody[] = [
        {
            position: [0, -1, 0],
            rotation: [0, 0, 0, 1],
            mass: 0,
            center: [0, 0, 0],
            inverseInertia: eye(0),
            inertia: [],
        },
    ];
    parts.forEach((part, i) => {
        const { mass, center, inverseInertia, inertia } = box3dMass(part.geoms, part.hinges);
        bodies.push({
            position: rotate(UP, worldPoses[i].position),
            rotation: qmul(UP, worldPoses[i].rotation),
            mass,
            center,
            inverseInertia,
            inertia,
        });
    });
    const worldInverseInertia = (body: number) =>
        rotateMatrix(bodies[body].rotation, bodies[body].inverseInertia);

    const joints: HumanoidJoint[] = [];
    const jointMotors = new Map<string, HumanoidMotor>();
    parts.forEach((part, i) => {
        if (!part.hinges.length) return;
        const a = part.parent + 1,
            b = i + 1;
        const parentFromChild = mjQuat(part.quat);
        const hinges = part.hinges;
        const axes = hinges.map((h) => unit(h.axis));
        const anchorB = scale(
            hinges.reduce((s, h) => add(s, h.pos), [0, 0, 0] as V3),
            1 / hinges.length,
        );
        const sum = madd(worldInverseInertia(a), worldInverseInertia(b));
        const worldAxes = axes.map((axis) => rotate(bodies[b].rotation, axis));
        // Spring hertz and damping ratio from the group's summed stiffness and damping over
        // Box3D's effective mass along its free hinge axes at the default pose.
        const mass =
            hinges.length === 1
                ? 1 / dot(worldAxes[0], mulMV(sum, worldAxes[0]))
                : worldAxes.reduce((s, w) => s + dot(w, mulMV(invert(sum), w)), 0);
        const stiffness = hinges.reduce((s, h) => s + h.stiffness, 0);
        const damping = hinges.reduce((s, h) => s + h.damping, 0);
        const omega = stiffness > 0 ? Math.sqrt(stiffness / mass) : 2 * Math.PI * DAMPING_HERTZ;
        const centers = hinges.map((h) => ((h.range[0] + h.range[1]) / 2) * deg);
        let frameB: Q4,
            center: Q4 = [0, 0, 0, 1],
            lower: number,
            upper: number;
        if (hinges.length === 1) {
            const z = axes[0];
            const x = unit(Math.abs(z[0]) < 0.9 ? cross([1, 0, 0], z) : cross([0, 1, 0], z));
            frameB = basis(x, cross(z, x), z);
            [lower, upper] = hinges[0].range.map((r) => r * deg);
        } else {
            // Two hinges keep their plane: twist about their common normal is locked.
            // Three keep the innermost hinge as Box3D's twist, which fits MuJoCo's ranges best.
            const z = hinges.length === 2 ? unit(cross(axes[0], axes[1])) : axes[2];
            let y = axes[1];
            if (dot(cross(axes[0], y), z) < 0) y = scale(y, -1);
            if (Math.abs(dot(axes[0], y)) > 1e-12 || Math.abs(dot(axes[0], z)) > 1e-12)
                throw new Error(`${part.name} hinges are not orthogonal`);
            frameB = basis(axes[0], y, z);
            // Box3D centers its cone on frame A; MuJoCo's pose at each range's middle centers it.
            center = axes.reduce((q, axis, k) => qmul(q, axisAngle(axis, centers[k])), [
                0, 0, 0, 1,
            ] as Q4);
            if (hinges.length === 2) {
                // The lock leaves the default pose strictly inside it, so no limit starts at its edge.
                const rest = twistAngle(qmul(conjugate(frameB), qmul(conjugate(center), frameB)));
                [lower, upper] = [rest - LOCK_SLACK * deg, rest + LOCK_SLACK * deg];
            } else {
                [lower, upper] = hinges[2].range.map((r) => r * deg - centers[2]);
            }
        }
        const target = qmul(conjugate(frameB), qmul(conjugate(center), frameB));
        joints.push({
            kind: hinges.length === 1 ? "revolute" : "spherical",
            a,
            b,
            anchorA: add(part.pos, rotate(parentFromChild, anchorB)),
            anchorB,
            frameA: qmul(parentFromChild, qmul(center, frameB)),
            frameB,
            hertz: omega / (2 * Math.PI),
            dampingRatio: damping / (2 * mass * omega),
            lower,
            upper,
            cone: (part.cone ?? 0) * deg,
            target: hinges.length === 1 ? [0, 0, 0, 1] : target,
        });
        // MuJoCo applies each hinge's torque about its axis as the preceding hinges carry it:
        // the first is fixed in the parent, the last in the child, a middle one is normal to both.
        const last = hinges.length - 1;
        axes.forEach((axis, k) => {
            jointMotors.set(`${i}/${k}`, {
                a,
                b,
                gear: 0,
                frame: k === last ? "b" : k === 0 ? "a" : "between",
                axis: k === last ? axis : k === 0 ? rotate(parentFromChild, axis) : axis,
                first: -1,
                last: -1,
                sign: k === 0 || k === last ? 1 : Math.sign(dot(cross(axes[0], axes[last]), axis)),
            });
        });
    });
    const motorList: HumanoidMotor[] = motors.map(([part, hinge, gear]) => ({
        ...jointMotors.get(`${part}/${hinge}`)!,
        gear,
    }));
    motorList.forEach((motor, m) => {
        if (motor.frame !== "between") return;
        const [part] = motors[m];
        motor.first = motors.findIndex(([p, h]) => p === part && h === 0);
        motor.last = motors.findIndex(
            ([p, h]) => p === part && h === parts[part].hinges.length - 1,
        );
    });

    const created: HumanoidShape[] = [
        {
            body: 0,
            kind: SHAPE_KIND.box,
            a: [0, 0, 0],
            b: [GROUND_HALF_EXTENT, 1, GROUND_HALF_EXTENT],
            radius: 0,
            margin: 0,
            entity: 0,
        },
    ];
    parts.forEach((part, i) => {
        for (const g of part.geoms)
            created.push({
                body: i + 1,
                kind: g.to ? SHAPE_KIND.capsule : SHAPE_KIND.sphere,
                a: g.from,
                b: g.to ?? g.from,
                radius: g.radius,
                margin: Math.min(
                    0.05,
                    0.125 * (g.to ? 0.5 * Math.hypot(...sub(g.to, g.from)) + g.radius : g.radius),
                ),
                entity: created.length,
            });
    });
    return { bodies, joints, motors: motorList, shapes: created };
}

/** Playground's HumanoidWalk scene: a box ground whose top face is y = 0, then the 13 bodies of
 * `parts` in their default pose. Returns the ground and body entities in that order.
 * Requires HumanoidPlugin and StandardPhysicsPlugin in the app composition; callable in setup.
 * Sets gravity, MuJoCo's friction mixing, and turns off continuous collision and contact
 * recycling, which the port does not have. */
export function spawnHumanoid(world: World): number[] {
    const armature = world.resource(HumanoidArmature);
    if (!armature.composed)
        throw new Error("spawnHumanoid requires HumanoidPlugin in the app's plugins");
    const definition = world.resource(PhysicsWorldDefinition);
    definition.gravity = { x: 0, y: -GRAVITY, z: 0 };
    definition.enableContinuous = false;
    definition.contactRecycleDistance = 0;
    definition.frictionCallback = (_world, a, idA, b, idB) =>
        idA === FLOOR_MATERIAL || idB === FLOOR_MATERIAL ? Math.max(a, b) : 0;
    const model = humanoidModel();
    const entities: number[] = [];
    const shapeDefaults = {
        density: DENSITY,
        friction: BODY_FRICTION,
    };
    const ground = world.create();
    world.add(ground, Transform, { translation: model.bodies[0].position });
    world.add(ground, Body);
    world.add(ground, Shape, {
        geometry: world.resource(Hulls).add({
            name: "humanoid ground",
            halfExtents: [GROUND_HALF_EXTENT, 1, GROUND_HALF_EXTENT],
        }),
        friction: FLOOR_FRICTION,
        userMaterialIdLow: Number(FLOOR_MATERIAL),
    });
    entities.push(ground);
    parts.forEach((part, i) => {
        const body = model.bodies[i + 1];
        const entity = world.create();
        world.add(entity, Transform, { translation: body.position, rotation: body.rotation });
        world.add(entity, Body, { type: BodyType.Dynamic, enableSleep: 0 });
        part.geoms.forEach((g, k) => {
            const shape = k === 0 ? entity : world.create();
            world.add(
                shape,
                Shape,
                g.to
                    ? {
                          ...shapeDefaults,
                          body: k === 0 ? 0 : entity,
                          kind: ShapeKind.Capsule,
                          capsuleCenter1: g.from,
                          capsuleCenter2: g.to,
                          radius: g.radius,
                      }
                    : {
                          ...shapeDefaults,
                          body: k === 0 ? 0 : entity,
                          kind: ShapeKind.Sphere,
                          sphereCenter: g.from,
                          radius: g.radius,
                      },
            );
        });
        entities.push(entity);
    });
    for (const joint of model.joints) {
        const base = {
            a: entities[joint.a],
            b: entities[joint.b],
            localAnchorA: joint.anchorA,
            localAnchorB: joint.anchorB,
            localRotationA: joint.frameA,
            localRotationB: joint.frameB,
            enableSpring: 1,
            hertz: joint.hertz,
            dampingRatio: joint.dampingRatio,
        };
        if (joint.kind === "revolute")
            world.add(world.create(), RevoluteJoint, {
                ...base,
                enableLimit: 1,
                lowerAngle: joint.lower,
                upperAngle: joint.upper,
            });
        else
            world.add(world.create(), SphericalJoint, {
                ...base,
                targetRotation: joint.target,
                enableConeLimit: 1,
                coneAngle: joint.cone,
                enableTwistLimit: 1,
                lowerTwistAngle: joint.lower,
                upperTwistAngle: joint.upper,
            });
    }
    armature.pending.push({ entities, bodies: model.bodies });
    return entities;
}

const HumanoidArmature = {
    create: () => ({
        composed: false,
        pending: [] as { entities: number[]; bodies: ReturnType<typeof humanoidModel>["bodies"] }[],
    }),
};

/** Compose with StandardPhysicsPlugin for setup-time spawning and recoverable armature installation. */
export const HumanoidPlugin: Plugin = {
    name: "Humanoid",
    dependencies: [StandardPhysicsPlugin],
    recovery(world) {
        world.resource(HumanoidArmature).composed = true;
        return recoverResource(HumanoidArmature)(world);
    },
    systems: [
        {
            name: "humanoid-armature",
            group: "fixed",
            after: [SyncPhysicsSystem],
            before: [SyncPhysicsConstraintsSystem],
            update(world) {
                const state = world.resource(HumanoidArmature);
                // The override requires bound bodies. Shape mass edits, not ordinary ticks,
                // replace it; StandardPhysicsPlugin recovers installed solver mass data.
                for (const { entities, bodies } of state.pending) {
                    for (let i = 1; i < entities.length; i++) {
                        const body = bodies[i];
                        const [xx, xy, xz, yy, yz, zz] = body.inertia;
                        setMassData(world, entities[i], {
                            mass: body.mass,
                            center: { x: body.center[0], y: body.center[1], z: body.center[2] },
                            inertia: {
                                cx: { x: xx, y: xy, z: xz },
                                cy: { x: xy, y: yy, z: yz },
                                cz: { x: xz, y: yz, z: zz },
                            },
                        });
                    }
                }
                state.pending.length = 0;
            },
        },
    ],
};

/** World-space motor axes for body rotations indexed as `humanoidModel().bodies`. */
export function motorAxes(model: ReturnType<typeof humanoidModel>, rotations: readonly Q4[]): V3[] {
    const axes: V3[] = model.motors.map((m) =>
        m.frame === "a" ? rotate(rotations[m.a], m.axis) : rotate(rotations[m.b], m.axis),
    );
    model.motors.forEach((m, k) => {
        if (m.frame === "between")
            axes[k] = scale(unit(cross(axes[m.first], axes[m.last])), m.sign);
    });
    return axes;
}

/** The port's motors through Shallot's public API: each action clamps to ±1, and its gear times
 * it is MuJoCo's generalized force on its own hinge; see `humanoidTorques`. */
export function applyHumanoidActions(
    world: World,
    entities: readonly number[],
    actions: ArrayLike<number>,
): void {
    const model = humanoidModel();
    const t = world.storage(Transform);
    const rotations = entities.map(
        (e) =>
            [
                t.rotation.x.get(e),
                t.rotation.y.get(e),
                t.rotation.z.get(e),
                t.rotation.w.get(e),
            ] as Q4,
    );
    const torques = humanoidTorques(model, rotations, actions);
    for (let body = 1; body < entities.length; body++)
        applyTorque(world, entities[body], {
            x: torques[body][0],
            y: torques[body][1],
            z: torques[body][2],
        });
}

/** Each hinge group's motors as one equal and opposite torque on its two bodies. MuJoCo applies a
 * motor to its hinge's coordinate only; the torque that does work on hinge k at rate q_k alone is
 * Σ τ_k d_k over the dual basis of the group's world hinge axes (d_k · w_j = δ_kj). A two-hinge
 * group's third axis is their normal, which no motor drives. */
export function humanoidTorques(
    model: ReturnType<typeof humanoidModel>,
    rotations: readonly Q4[],
    actions: ArrayLike<number>,
): V3[] {
    const axes = motorAxes(model, rotations);
    const torques: V3[] = rotations.map(() => [0, 0, 0]);
    for (const group of motorGroups()) {
        const w = group.map((m) => axes[m]);
        const tau = group.map((m) => model.motors[m].gear * Math.min(1, Math.max(-1, actions[m])));
        let torque: V3;
        if (group.length === 1) torque = scale(w[0], tau[0]);
        else {
            const c = [w[0], w[1], w[2] ?? unit(cross(w[0], w[1]))];
            const det = dot(c[0], cross(c[1], c[2]));
            const dual = [cross(c[1], c[2]), cross(c[2], c[0]), cross(c[0], c[1])];
            torque = tau.reduce((t, x, k) => add(t, scale(dual[k], x / det)), [0, 0, 0] as V3);
        }
        const { a, b } = model.motors[group[0]];
        torques[b] = add(torques[b], torque);
        torques[a] = sub(torques[a], torque);
    }
    return torques;
}
/** Motor indices per hinge group, in part order and each part's hinge order. */
export function motorGroups(): number[][] {
    return parts.flatMap((part, i) =>
        part.hinges.length
            ? [part.hinges.map((_, k) => motors.findIndex(([p, h]) => p === i && h === k))]
            : [],
    );
}

/** WGSL that writes each world's motor torques into its body rows from its actions. */
export function humanoidActionShader(): string {
    const model = humanoidModel();
    const bodyCount = model.bodies.length;
    const v = (a: readonly number[]) => `vec3f(${a.map((x) => f(x).toPrecision(9)).join(",")})`;
    // Fixed axes first; an axis between two hinges is normal to both.
    const lines = model.motors
        .map((m, k) => [m, k] as const)
        .sort(([a], [b]) => Number(a.frame === "between") - Number(b.frame === "between"))
        .map(([m, k]) => {
            const axis =
                m.frame === "between"
                    ? `${m.sign.toFixed(1)}*normalize(cross(axis${m.first},axis${m.last}))`
                    : `rotate(q${m.frame === "a" ? m.a : m.b},${v(m.axis)})`;
            return `    let axis${k} = ${axis};`;
        });
    // Per hinge group in part order, as humanoidTorques sums them: Σ τ_k d_k over the dual basis.
    const tau = (m: number) =>
        `${f(model.motors[m].gear).toFixed(1)}*clamp(actions[w*${ACTION_COUNT}u+${m}u],-1.0,1.0)`;
    const sums = motorGroups().map((group, g) => {
        const { a, b } = model.motors[group[0]];
        const lines =
            group.length === 1
                ? [`    let t${g} = ${tau(group[0])}*axis${group[0]};`]
                : [
                      `    let c${g} = array<vec3f,3>(axis${group[0]},axis${group[1]},${group.length === 3 ? `axis${group[2]}` : `normalize(cross(axis${group[0]},axis${group[1]}))`});`,
                      `    let d${g} = dot(c${g}[0],cross(c${g}[1],c${g}[2]));`,
                      `    let t${g} = (${group
                          .map(
                              (m, k) =>
                                  `${tau(m)}*cross(c${g}[${(k + 1) % 3}],c${g}[${(k + 2) % 3}])`,
                          )
                          .join("+")})/d${g};`,
                  ];
        return [...lines, `    t[${b}] += t${g}; t[${a}] -= t${g};`].join("\n");
    });
    const stride = BODY_FLOATS / 4;
    return /* wgsl */ `
@group(0) @binding(0) var<storage, read_write> bodies: array<vec4f>;
@group(0) @binding(1) var<storage, read> actions: array<f32>;
fn quat(a: vec4f, b: vec4f) -> vec4f {
    return vec4f(a.w*b.xyz + b.w*a.xyz + cross(a.xyz,b.xyz), a.w*b.w-dot(a.xyz,b.xyz));
}
fn rotate(q: vec4f, v: vec3f) -> vec3f { return v + 2.0*cross(q.xyz,cross(q.xyz,v)+q.w*v); }
@compute @workgroup_size(64) fn applyActions(@builtin(global_invocation_id) id: vec3u) {
    let w = id.x; if w >= arrayLength(&actions) / ${ACTION_COUNT}u { return; }
    let base = w*${bodyCount}u;
${Array.from({ length: bodyCount }, (_, b) => `    let q${b} = bodies[(base+${b}u)*${stride}u+1u];`).join("\n")}
    var t: array<vec3f, ${bodyCount}>;
${lines.join("\n")}
${sums.join("\n")}
    for (var b = 1u; b < ${bodyCount}u; b++) { bodies[(base+b)*${stride}u+14u] = vec4f(t[b], 0); }
}`;
}

/** Fixed rows for the port. Contacts are one row per candidate shape pair, in the kernel's
 * pair-key order, and enter Box3D's constraint graph as they begin touching. */
export function humanoidRows(): SceneRows {
    const model = humanoidModel();
    const bodyCount = model.bodies.length,
        jointCount = model.joints.length;
    const bodies = new Float32Array(bodyCount * BODY_FLOATS);
    model.bodies.forEach((body, i) => {
        const o = i * BODY_FLOATS;
        // b3TransformWorldPoint of the center from the authored float32 pose, as Box3D places it.
        const r = rotate32(body.rotation.map(r32), body.center as F3);
        bodies.set([...body.position.map((p, k) => r32(r32(p) + r[k])), 0, ...body.rotation], o);
        // The origin Box3D stores: the authored position.
        bodies.set(body.position.map(r32), o + 60);
        bodies[o + 23] = 1;
        bodies[o + 24] = body.mass > 0 ? 1 / body.mass : 0;
        for (let col = 0; col < 3; col++)
            for (let row = 0; row < 3; row++)
                bodies[o + 40 + 4 * col + row] = body.inverseInertia[row][col];
        bodies.set(body.center, o + 52);
    });
    // Box3D colors joints as they are created, which public ECS authoring does in spawn order.
    const colors = colorJoints(
        model.joints.map((j) => [j.a, j.b] as const),
        new Set(model.bodies.flatMap((b, i) => (b.mass > 0 ? [i] : []))),
    );
    const joints = new Float32Array(jointCount * JOINT_FLOATS);
    const jointIds = new Uint32Array(joints.buffer);
    model.joints.forEach((joint, i) => {
        const o = i * JOINT_FLOATS;
        jointIds.set([joint.a, joint.b, joint.kind === "revolute" ? 1 : 2, colors[i]], o);
        joints.set(joint.anchorA, o + 4);
        joints.set(joint.anchorB, o + 8);
        joints.set(joint.frameA, o + 12);
        joints.set(joint.frameB, o + 16);
        joints.set([joint.hertz, joint.dampingRatio, 0, 1], o + 56);
        joints.set([joint.lower, joint.upper, joint.cone, 0], o + 60);
        joints.set(joint.target, o + 88);
    });
    const shapes = new Float32Array(model.shapes.length * SHAPE_FLOATS);
    const shapeIds = new Uint32Array(shapes.buffer);
    model.shapes.forEach((shape, i) => {
        const o = i * SHAPE_FLOATS;
        shapeIds.set([shape.body, shape.kind], o);
        shapes.set([...shape.a, shape.radius, ...shape.b, shape.margin], o + 4);
    });
    const jointed = new Set(model.joints.map((j) => `${Math.min(j.a, j.b)}/${Math.max(j.a, j.b)}`));
    const pairs: [number, number][] = [];
    model.shapes.forEach((s1, i) => {
        model.shapes.forEach((s2, j) => {
            if (j <= i || s1.body === s2.body) return;
            if (jointed.has(`${Math.min(s1.body, s2.body)}/${Math.max(s1.body, s2.body)}`)) return;
            // Box3D's primary order: a hull, then a capsule against a sphere, else the pair key's.
            const flip =
                s2.kind === SHAPE_KIND.box ||
                (s2.kind === SHAPE_KIND.capsule && s1.kind === SHAPE_KIND.sphere);
            pairs.push(flip ? [j, i] : [i, j]);
        });
    });
    const contacts = new Uint32Array(pairs.length * CONTACT_FLOATS);
    const materials = new Float32Array(contacts.buffer);
    pairs.forEach(([i, j], k) => {
        const o = k * CONTACT_FLOATS;
        const floor = model.shapes[i].body === 0 || model.shapes[j].body === 0;
        contacts.set([model.shapes[i].body, model.shapes[j].body, NO_ID, 0, i, j, 0, 0], o);
        materials[o + 8] = floor ? Math.max(BODY_FRICTION, FLOOR_FRICTION) : 0;
    });
    const contactColors = Array.from({ length: 23 }, (_, i) => i);
    return {
        gravity: [0, -GRAVITY, 0],
        bodyCount,
        jointCount,
        bodies,
        joints,
        colors: [...new Set([...colors, ...contactColors])].sort((a, b) => a - b),
        contacts,
        shapes,
        contactColors,
        dynamicContacts: true,
    };
}
