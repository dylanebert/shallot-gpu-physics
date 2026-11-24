import collisionGeometry from "./berkeley-collision-meshes.json";
import { NO_ID } from "./broadphase";
import { CONTACT_FLOATS, SHAPE_FLOATS, SHAPE_KIND } from "./contacts";
import {
    axisAngle,
    conjugate,
    invert,
    principalInertia,
    qmul,
    rotate,
    twistAngle,
    UP,
} from "./humanoid-rows";
import { menagerieGeometry } from "./menagerie-geometry";
import { BODY_FLOATS, colorJoints, JOINT_FLOATS, type SceneRows } from "./scene";

type V3 = [number, number, number];
type Q4 = [number, number, number, number];
// Explicit body inertials and rest frames from Playground d59156e (Apache-2.0).
type HingeClass = "hxx" | "hfe" | "kfe" | "ffe" | "faa";
type BodyData = [string, number, V3, Q4, V3, Q4, V3, number, HingeClass | null];
const data: BodyData[] = [
    [
        "torso",
        -1,
        [0.0, 0.0, 0.6],
        [1.0, 0.0, 0.0, 0.0],
        [0.0123294, -0.0023557, 0.114047],
        [0.997324, 0.0100377, 0.00560983, -0.0721951],
        [0.0900564, 0.0815619, 0.0530251],
        5.37812,
        null,
    ],
    [
        "ll_hr",
        0,
        [0.0, 0.07, 0.0],
        [0.92388, 0.0, 0.382683, 0.0],
        [-0.00717501, 0.000638, -0.0603296],
        [0.997785, 0.00699266, 0.066053, 0.00374607],
        [0.00165598, 0.00124847, 0.000774206],
        0.797,
        "hxx",
    ],
    [
        "ll_haa",
        1,
        [0.0158, 0.0, -0.065],
        [1.0, 0.0, -1.0, 0.0],
        [0.000606614, -0.009735, -0.0611092],
        [0.702991, -0.06137, 0.0554512, 0.706373],
        [0.0018904, 0.0014613, 0.000923049],
        0.897,
        "hxx",
    ],
    [
        "ll_hfe",
        2,
        [0.0, 0.0158, -0.065],
        [0.653281, -0.653281, -0.270598, -0.270598],
        [-0.0596998, -0.000999287, 0.045473],
        [-0.00572221, 0.744789, -0.0182535, 0.667026],
        [0.0191406, 0.0181903, 0.00583016],
        2.689,
        "hfe",
    ],
    [
        "ll_kfe",
        3,
        [-0.22, 0.0, 0.0742],
        [1.0, 0.0, 0.0, 0.0],
        [-0.0856948, -0.00928029, -0.002232],
        [-0.11773, 0.702823, -0.0559586, 0.69932],
        [0.00161117, 0.00159463, 9.70556e-5],
        0.35,
        "kfe",
    ],
    [
        "ll_ffe",
        4,
        [-0.18, 0.0, 0.0],
        [1.0, 0.0, 0.0, 0.0],
        [-0.00107817, 0.0237707, 6.8e-5],
        [0.553259, 0.458091, -0.532546, 0.447717],
        [8.20308e-5, 7.84322e-5, 9.34827e-6],
        0.0993228,
        "ffe",
    ],
    [
        "ll_faa",
        5,
        [0.0, 0.0175, 0.0],
        [0.5, -0.5, -0.5, -0.5],
        [-2.9e-5, -0.0163978, 0.0153387],
        [0.985258, -0.171058, -0.00255986, 0.000455342],
        [0.00109422, 0.000978734, 0.000375399],
        0.507,
        "faa",
    ],
    [
        "lr_hr",
        0,
        [0.0, -0.07, 0.0],
        [0.92388, 0.0, 0.382683, 0.0],
        [-0.00717501, -0.000638, -0.0603296],
        [0.997804, -0.00433689, 0.066057, 0.0019766],
        [0.00165632, 0.00124845, 0.000774613],
        0.797,
        "hxx",
    ],
    [
        "lr_haa",
        7,
        [0.0158, 0.0, -0.065],
        [1.0, 0.0, -1.0, 0.0],
        [0.000606614, 0.009735, -0.0611092],
        [0.704792, 0.0582267, -0.0597566, 0.704491],
        [0.00189204, 0.00146613, 0.000918492],
        0.897,
        "hxx",
    ],
    [
        "lr_hfe",
        8,
        [0.0, -0.0158, -0.065],
        [0.653281, -0.653281, -0.270598, -0.270598],
        [-0.0596998, -0.000999287, -0.045473],
        [0.018407, 0.667006, 0.00579507, 0.744802],
        [0.0191386, 0.0181883, 0.00582996],
        2.689,
        "hfe",
    ],
    [
        "lr_kfe",
        9,
        [-0.22, 0.0, -0.0742],
        [1.0, 0.0, 0.0, 0.0],
        [-0.0856948, -0.00928029, 0.002232],
        [0.055958, 0.69932, 0.11773, 0.702823],
        [0.00161117, 0.00159463, 9.70556e-5],
        0.35,
        "kfe",
    ],
    [
        "lr_ffe",
        10,
        [-0.18, 0.0, 0.0],
        [1.0, 0.0, 0.0, 0.0],
        [-0.00107817, 0.0237707, -6.8e-5],
        [0.532548, 0.447721, -0.553256, 0.45809],
        [8.20306e-5, 7.84321e-5, 9.34825e-6],
        0.0993223,
        "ffe",
    ],
    [
        "lr_faa",
        11,
        [0.0, 0.0175, 0.0],
        [0.5, -0.5, -0.5, -0.5],
        [2.9e-5, -0.0163368, 0.0153387],
        [0.985231, -0.171209, 0.00251902, -0.000808065],
        [0.00109488, 0.000978788, 0.000376011],
        0.507,
        "faa",
    ],
];
const hinges = {
    hxx: {
        range: [-0.610865, 0.610865],
        armature: 0.0056,
        damping: 1.5,
        frictionLoss: 0.3,
        maxForce: 20,
        kp: 35,
    },
    hfe: {
        range: [-1.74533, 0.523599],
        armature: 0.007614,
        damping: 1.5,
        frictionLoss: 0.3,
        maxForce: 30,
        kp: 35,
    },
    kfe: {
        range: [0, 2.0944],
        armature: 0.0056,
        damping: 1.5,
        frictionLoss: 0.8,
        maxForce: 30,
        kp: 35,
    },
    ffe: {
        range: [-0.523599, 0.698132],
        armature: 0.0056,
        damping: 1.5,
        frictionLoss: 1,
        maxForce: 20,
        kp: 35,
    },
    faa: {
        range: [-0.523599, 0.523599],
        armature: 0.0004941,
        damping: 0.1,
        frictionLoss: 0.1,
        maxForce: 5,
        kp: 1,
    },
} as const;

export const BERKELEY_HOME = [
    -0.071, 0.103, -0.463, 0.983, -0.35, 0.126, 0.071, -0.103, -0.463, 0.983, -0.35, -0.126,
] as const;
export const BERKELEY_GROUND_HALF_EXTENT = 50;
export const BERKELEY_FRICTION = 0.6;
export const BERKELEY_SUB_STEP_COUNT = 16;
export const BERKELEY_JOINT_HERTZ = 240;
export const BERKELEY_FLOOR_MATERIAL = 1n;
export const berkeleyFootHalfExtents: V3 = [0.08, 0.0275, 0.006];
const mjcfQuaternion = ([w, x, y, z]: Q4): Q4 => {
    const n = Math.hypot(w, x, y, z);
    return [x / n, y / n, z / n, w / n];
};
const footFrame = mjcfQuaternion([0.45452, -0.541675, -0.541675, -0.45452]);
const invFootFrame = conjugate(footFrame);
const berkeleyFootCenter = rotate(invFootFrame, [0, -0.043, 0.0133277]);
const footAnchor = berkeleyFootCenter.map((x) => -x) as V3;
const linkGeometries = data.map(([name, , , , , , , , kind]) =>
    kind === "faa"
        ? menagerieGeometry(collisionGeometry, name, 1, invFootFrame, footAnchor)
        : menagerieGeometry(collisionGeometry, name),
);
const Z: V3 = [0, 0, 1];

/** Feet use their collision box axes; other frames stay MJCF-local. */
export function berkeleyModel(
    angles: ArrayLike<number> = BERKELEY_HOME,
    root: Q4 = UP,
    origin: V3 = [0, 0.515, 0],
    includeArmature = true,
) {
    const poses: { position: V3; rotation: Q4 }[] = [];
    return data.map(
        ([name, parent, offset, restFrame, com, principalFrame, moments, mass, kind], i) => {
            const hinge = kind ? hinges[kind] : null;
            const foot = kind === "faa";
            // MJCF supplies aggregate inertial data, including the collision-free cylinder.
            const localFrame = foot ? footFrame : identity;
            const invFrame = foot ? invFootFrame : identity;
            const rest = mjcfQuaternion(restFrame);
            const p = poses[parent];
            const displacement = p ? rotate(p.rotation, offset) : origin;
            const jointOrigin = p ? (p.position.map((x, k) => x + displacement[k]) as V3) : origin;
            const rotation = p
                ? qmul(qmul(qmul(p.rotation, rest), axisAngle(Z, angles[i - 1])), localFrame)
                : root;
            const shift = foot ? berkeleyFootCenter : [0, 0, 0];
            const anchor: V3 = foot ? footAnchor : [0, 0, 0];
            const worldShift = rotate(rotation, shift);
            const position = jointOrigin.map((x, k) => x + worldShift[k]) as V3;
            poses.push({ position, rotation });
            const principal = qmul(invFrame, mjcfQuaternion(principalFrame));
            const axis = rotate(invFrame, Z);
            const inertia = principalInertia(principal, moments).map((entries, row) =>
                entries.map(
                    (value, col) =>
                        value +
                        (includeArmature ? (hinge?.armature ?? 0) : 0) * axis[row] * axis[col],
                ),
            );
            return {
                name,
                geometries: linkGeometries[i],
                parent,
                offset,
                rest,
                localFrame,
                center: rotate(invFrame, com).map((x, k) => x - shift[k]) as V3,
                anchor,
                mass,
                inertia,
                position,
                rotation,
                hinge,
                foot,
                midpoint: hinge ? (hinge.range[0] + hinge.range[1]) / 2 : 0,
            };
        },
    );
}

const dot = (a: readonly number[], b: readonly number[]) => a.reduce((s, x, i) => s + x * b[i], 0);
const clamp = (x: number, limit: number) => Math.min(limit, Math.max(-limit, x));

/** Frame-sampled position drive, held across all substeps. The joints solve damping and friction loss. */
export function berkeleyTorques(rotations: readonly Q4[], targets: ArrayLike<number>): V3[] {
    const model = berkeleyModel();
    const torques = model.map(() => [0, 0, 0] as V3);
    for (const [i, joint] of berkeleyJoints(model).entries()) {
        const a = joint.a - 1,
            b = joint.b - 1;
        const hinge = model[b].hinge!;
        const qa = qmul(rotations[a], joint.frameA);
        const qb = qmul(rotations[b], joint.frameB);
        const axis = rotate(qa, [0, 0, 1]);
        const angle = twistAngle(qmul(conjugate(qa), qb)) + model[b].midpoint;
        const target = Math.min(hinge.range[1], Math.max(hinge.range[0], targets[i]));
        const torque = clamp(hinge.kp * (target - angle), hinge.maxForce);
        for (let k = 0; k < 3; k++) {
            torques[a][k] -= torque * axis[k];
            torques[b][k] += torque * axis[k];
        }
    }
    return torques;
}

/** Device targets are radians in MJCF actuator order (one row of 12 per world). */
const identity: Q4 = [0, 0, 0, 1];

export function berkeleyJoints(model = berkeleyModel()) {
    return model.slice(1).map((body, i) => {
        const hinge = body.hinge!;
        // Revolute frames use local +Z as the hinge axis.
        const frameB = conjugate(body.localFrame);
        // Calibrate MJCF damping for an aligned hinge. With swing error,
        // Box3D projects both world inverse inertias onto frame A's world axis,
        // so the effective coefficient can differ. The soft spring's stiffness
        // m omega^2 (~1e-5 N m/rad toward the interval midpoint) is negligible.
        const mobility = (inertia: typeof body.inertia, axis: V3) =>
            dot(
                axis,
                invert(inertia).map((row) => dot(row, axis)),
            );
        const mass =
            1 /
            (mobility(model[body.parent].inertia, rotate(body.rest, Z)) +
                mobility(body.inertia, rotate(frameB, Z)));
        const hertz = 0.01;
        return {
            hertz,
            dampingRatio: hinge.damping / (2 * mass * (2 * Math.PI * hertz)),
            maxMotorTorque: hinge.frictionLoss,
            a: body.parent + 1,
            b: i + 2,
            anchorA: body.offset,
            anchorB: body.anchor,
            frameA: qmul(body.rest, axisAngle(Z, body.midpoint)),
            frameB,
            lower: hinge.range[0] - body.midpoint,
            upper: hinge.range[1] - body.midpoint,
        };
    });
}

export function berkeleyRows(groundHalfExtent = BERKELEY_GROUND_HALF_EXTENT): SceneRows {
    const model = berkeleyModel();
    const definitions = berkeleyJoints(model);
    const bodyCount = model.length + 1;
    const jointCount = definitions.length;
    const bodies = new Float32Array(bodyCount * BODY_FLOATS);
    bodies.set([0, -1, 0, 0, ...identity]);
    bodies.set([0, -1, 0], 60);
    model.forEach((body, i) => {
        const o = (i + 1) * BODY_FLOATS;
        const offset = rotate(body.rotation, body.center);
        bodies.set(
            body.position.map((p, k) => p + offset[k]),
            o,
        );
        bodies.set(body.rotation, o + 4);
        bodies[o + 23] = 1;
        bodies[o + 24] = 1 / body.mass;
        const inv = invert(body.inertia);
        for (let col = 0; col < 3; col++)
            for (let row = 0; row < 3; row++) bodies[o + 40 + 4 * col + row] = inv[row][col];
        bodies.set(body.center, o + 52);
        bodies.set(body.position, o + 60);
    });
    const colors = colorJoints(
        definitions.map(({ a, b }) => [a, b]),
        new Set(model.map((_, i) => i + 1)),
    );
    const joints = new Float32Array(jointCount * JOINT_FLOATS);
    const jointIds = new Uint32Array(joints.buffer);
    definitions.forEach((joint, i) => {
        const o = i * JOINT_FLOATS;
        jointIds.set([joint.a, joint.b, 1, colors[i]], o);
        joints.set(joint.anchorA, o + 4);
        joints.set(joint.anchorB, o + 8);
        joints.set(joint.frameA, o + 12);
        joints.set(joint.frameB, o + 16);
        joints.set([joint.hertz, joint.dampingRatio, joint.maxMotorTorque, 1], o + 56);
        joints.set([joint.lower, joint.upper, 0, 0], o + 60);
    });
    const feet = model.flatMap((body, i) => (body.foot ? [i + 1] : []));
    const shapes = new Float32Array((feet.length + 1) * SHAPE_FLOATS);
    const shapeIds = new Uint32Array(shapes.buffer);
    shapeIds.set([0, SHAPE_KIND.box]);
    shapes.set([groundHalfExtent, 1, groundHalfExtent], 8);
    const contacts = new Uint32Array((feet.length + 1) * CONTACT_FLOATS);
    const materials = new Float32Array(contacts.buffer);
    feet.forEach((body, i) => {
        const s = (i + 1) * SHAPE_FLOATS;
        shapeIds.set([body, SHAPE_KIND.box], s);
        shapes.set(berkeleyFootHalfExtents, s + 8);
        shapes[s + 11] = Math.min(0.05, 0.125 * Math.hypot(...berkeleyFootHalfExtents));
        const c = i * CONTACT_FLOATS;
        contacts.set([0, body, NO_ID, 0, 0, i + 1, 0, 0], c);
        materials[c + 8] = BERKELEY_FRICTION;
    });
    // The two foot boxes share the MJCF collision mask. Their condim=1
    // contact has no friction; only the priority floor gives condim=3.
    contacts.set([feet[0], feet[1], NO_ID, 0, 1, 2, 0, 0], feet.length * CONTACT_FLOATS);
    const ankleColors = new Set(
        definitions.flatMap(({ a, b }, i) =>
            feet.includes(a) || feet.includes(b) ? [colors[i]] : [],
        ),
    );
    let crossFootColor = 0;
    while (ankleColors.has(crossFootColor)) crossFootColor++;
    // Box3D tries color 22 first for static contacts; feet are on different bodies.
    const contactColors = [crossFootColor, 22];
    if (colors.includes(22)) throw new Error("Berkeley joints must leave color 22 free");
    return {
        gravity: [0, -9.81, 0],
        subStepCount: BERKELEY_SUB_STEP_COUNT,
        jointHertz: BERKELEY_JOINT_HERTZ,
        bodyCount,
        jointCount,
        bodies,
        joints,
        contacts,
        shapes,
        colors: [...new Set([...colors, ...contactColors])].sort((a, b) => a - b),
        contactColors,
        dynamicContacts: true,
    };
}
