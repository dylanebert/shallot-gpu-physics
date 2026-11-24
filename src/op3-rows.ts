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
import collisionGeometry from "./op3-collision-meshes.json";
import data from "./op3-model.json";
import { BODY_FLOATS, colorJoints, JOINT_FLOATS, type SceneRows } from "./scene";

type V3 = [number, number, number];
type Q4 = [number, number, number, number];
const identity: Q4 = [0, 0, 0, 1];
// Playground d59156e0, op3_mjx_feetonly.xml, stand_bent_knees key (Apache-2.0).
export const OP3_HOME = [
    0, 0, -0.534072, 0.879648, -0.62832, 0.534072, -0.879648, 0.62832, 0, 0, -0.596904, 1.13098,
    0.534072, 0, 0, 0, 0.596904, -1.13098, -0.534072, 0,
] as const;
// biome-ignore lint/suspicious/noApproximativeNumericConstant: exact authored actuator ctrlrange
export const OP3_CONTROL = 3.141592;
export const OP3_GROUND_HALF_EXTENT = 50;
export const OP3_FRICTION = 0.8;
export const OP3_SUB_STEP_COUNT = 16;
export const OP3_JOINT_HERTZ = 240;

// Menagerie robotis_op3/op3.xml contact excludes, named by MJCF body.
export const OP3_CONTACT_EXCLUDES = [
    ["l_hip_yaw_link", "l_hip_pitch_link"],
    ["r_hip_yaw_link", "r_hip_pitch_link"],
] as const;

/** Dynamic similarity factors. Angles, gravity and the port's fixed step are unchanged. */
export function op3Scale(s: number) {
    if (!(s > 0 && Number.isFinite(s))) throw new Error("Invalid OP3 scale");
    return {
        length: s,
        mass: s ** 3,
        inertia: s ** 5,
        torque: s ** 4,
        damping: s ** 4.5,
        linearVelocity: s ** 0.5,
        angularVelocity: s ** -0.5,
        time: s ** 0.5,
        gravity: 1,
        contactSpeed: 3 * Math.sqrt(s),
    };
}

export function op3Model(scale = 1, includeArmature = true) {
    const f = op3Scale(scale);
    const positions: V3[] = [],
        rotations: Q4[] = [];
    const length = (v: number[]) => v.map((x) => x * f.length) as V3;
    return data.map(
        ({ name, parent, offset: local, axis, center, principal, moments, mass, feet }, i) => {
            const offset = length(local);
            const position = axis
                ? (rotate(rotations[parent], offset).map((x, k) => x + positions[parent][k]) as V3)
                : ([0, 0.243584 * scale, 0] as V3);
            const rotation = axis ? qmul(rotations[parent], axisAngle(axis, OP3_HOME[i - 1])) : UP;
            positions.push(position);
            rotations.push(rotation);
            const [w, x, y, z] = principal;
            const n = Math.hypot(w, x, y, z);
            // Carry the joint-space rotor on the child center inertia, as in Go1.
            const inertia = principalInertia([x / n, y / n, z / n, w / n], moments).map((row, r) =>
                row.map(
                    (m, c) =>
                        f.inertia * (m + (axis && includeArmature ? 0.045 * axis[r] * axis[c] : 0)),
                ),
            );
            return {
                name,
                geometries: menagerieGeometry(collisionGeometry, name, scale),
                parent,
                offset,
                axis,
                position,
                rotation,
                center: length(center),
                mass: mass * f.mass,
                inertia,
                feet: feet.map((foot) => ({
                    center: length(foot.center),
                    halfExtents: length(foot.halfExtents),
                })),
            };
        },
    );
}

const dot = (a: readonly number[], b: readonly number[]) => a.reduce((s, x, i) => s + x * b[i], 0);
const clamp = (x: number, bound: number) => Math.min(bound, Math.max(-bound, x));
export function op3Joints(scale = 1, model = op3Model(scale)) {
    const f = op3Scale(scale);
    return model.slice(1).map((body, i) => {
        const axis = body.axis!;
        const frame = axis[0]
            ? axisAngle([0, 1, 0], (axis[0] * Math.PI) / 2)
            : axis[1]
              ? axisAngle([1, 0, 0], (-axis[1] * Math.PI) / 2)
              : axis[2] > 0
                ? identity
                : axisAngle([1, 0, 0], Math.PI);
        const mobility = (inertia: number[][]) =>
            dot(
                axis,
                invert(inertia).map((row) => dot(row, axis)),
            );
        // Calibrate the revolute spring's damping on an aligned pair; its
        // 0.01 Hz restoring term approximates pure DOF damping.
        const hertz = 0.01 / f.time;
        return {
            a: body.parent + 1,
            b: i + 2,
            anchor: body.offset,
            frame,
            hertz,
            dampingRatio:
                (1.084 *
                    f.damping *
                    (mobility(model[body.parent].inertia) + mobility(body.inertia))) /
                (4 * Math.PI * hertz),
            frictionLoss: 0.03 * f.torque,
            kp: 21.1 * f.torque,
            maxForce: 5 * f.torque,
        };
    });
}

export function op3Torques(rotations: readonly Q4[], targets: ArrayLike<number>, scale = 1): V3[] {
    const torques = rotations.map(() => [0, 0, 0] as V3);
    for (const [i, j] of op3Joints(scale).entries()) {
        const qa = qmul(rotations[j.a - 1], j.frame);
        const qb = qmul(rotations[j.b - 1], j.frame);
        const angle = twistAngle(qmul(conjugate(qa), qb));
        const torque = clamp(j.kp * (clamp(targets[i], OP3_CONTROL) - angle), j.maxForce);
        const axis = rotate(qa, [0, 0, 1]);
        for (let k = 0; k < 3; k++) {
            torques[j.a - 1][k] -= torque * axis[k];
            torques[j.b - 1][k] += torque * axis[k];
        }
    }
    return torques;
}

export function op3Rows(scale = 1, groundHalfExtent = OP3_GROUND_HALF_EXTENT * scale): SceneRows {
    const model = op3Model(scale);
    const defs = op3Joints(scale, model);
    const bodyCount = model.length + 1;
    const bodies = new Float32Array(bodyCount * BODY_FLOATS);
    bodies.set([0, -scale, 0, 0, ...identity]);
    bodies.set([0, -scale, 0], 60);
    for (const [i, body] of model.entries()) {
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
    }
    const colors = colorJoints(
        defs.map(({ a, b }) => [a, b]),
        new Set(model.map((_, i) => i + 1)),
    );
    const joints = new Float32Array(defs.length * JOINT_FLOATS);
    const jointIds = new Uint32Array(joints.buffer);
    for (const [i, j] of defs.entries()) {
        const o = i * JOINT_FLOATS;
        jointIds.set([j.a, j.b, 1, colors[i]], o);
        joints.set(j.anchor, o + 4);
        joints.set(j.frame, o + 12);
        joints.set(j.frame, o + 16);
        joints.set([j.hertz, j.dampingRatio, j.frictionLoss, 1], o + 56);
        joints[o + 63] = 1; // Unlimited: keep spring and friction, omit angular stops.
    }
    const feet = model.flatMap((body, i) => body.feet.map((foot) => ({ ...foot, body: i + 1 })));
    const shapes = new Float32Array((feet.length + 1) * SHAPE_FLOATS);
    const shapeIds = new Uint32Array(shapes.buffer);
    shapeIds.set([0, SHAPE_KIND.box]);
    shapes.set([groundHalfExtent, scale, groundHalfExtent], 8);
    const pairs = feet.map((_, i) => [0, i + 1]);
    for (const [i, a] of feet.entries())
        for (let j = i + 1; j < feet.length; j++)
            if (a.body !== feet[j].body) pairs.push([i + 1, j + 1]);
    const contacts = new Uint32Array(pairs.length * CONTACT_FLOATS);
    const materials = new Float32Array(contacts.buffer);
    for (const [i, foot] of feet.entries()) {
        const o = (i + 1) * SHAPE_FLOATS;
        shapeIds.set([foot.body, SHAPE_KIND.box], o);
        shapes.set(foot.center, o + 4);
        shapes.set(
            [...foot.halfExtents, Math.min(0.05, Math.hypot(...foot.halfExtents) / 8)],
            o + 8,
        );
    }
    for (const [i, [a, b]] of pairs.entries()) {
        const o = i * CONTACT_FLOATS;
        contacts.set(
            [shapeIds[a * SHAPE_FLOATS], shapeIds[b * SHAPE_FLOATS], NO_ID, 0, a, b, 0, 0],
            o,
        );
        materials[o + 8] = OP3_FRICTION;
    }
    // The four dynamic pairs share the same two ankles; they use the first
    // four colors unused by those ankles' joints. Static pairs take 22 and 21.
    const footBodies = new Set(feet.map((foot) => foot.body));
    const ankleColors = new Set(
        defs.flatMap(({ a, b }, i) => (footBodies.has(a) || footBodies.has(b) ? [colors[i]] : [])),
    );
    const contactColors = [
        ...Array.from({ length: 20 }, (_, i) => i)
            .filter((i) => !ankleColors.has(i))
            .slice(0, pairs.length - feet.length),
        21,
        22,
    ];
    return {
        gravity: [0, -9.81, 0],
        subStepCount: OP3_SUB_STEP_COUNT,
        jointHertz: OP3_JOINT_HERTZ,
        contactSpeed: op3Scale(scale).contactSpeed,
        bodyCount,
        jointCount: defs.length,
        bodies,
        joints,
        contacts,
        shapes,
        colors: [...new Set([...colors, ...contactColors])].sort((a, b) => a - b),
        contactColors,
        dynamicContacts: true,
    };
}
