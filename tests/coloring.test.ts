import { expect, test } from "bun:test";
import { colorJoints } from "../src";
import { NO_ID } from "../src/broadphase";
import { CONTACT_FLOATS } from "../src/contacts";
import { bones, ragdollRows } from "../src/ragdoll";
import { JOINT_FLOATS } from "../src/scene";

test("cartpole joints sharing a dynamic cart occupy successive colors", () => {
    expect(
        colorJoints(
            [
                [0, 1],
                [1, 2],
            ],
            new Set([1, 2]),
        ),
    ).toEqual([0, 1]);
});

test("static endpoints do not prevent disjoint dynamic bodies sharing a color", () => {
    expect(
        colorJoints(
            [
                [0, 1],
                [0, 2],
                [1, 3],
                [2, 4],
            ],
            new Set([1, 2, 3, 4]),
        ),
    ).toEqual([0, 0, 1, 1]);
});

test("ragdoll joints own disjoint dynamic bodies; contact rows honor human.c filters and enter uncolored", () => {
    const scene = ragdollRows();
    const joints = new Uint32Array(scene.joints.buffer);
    const used = new Map<number, Set<number>>();
    expect(scene.bodyCount).toBe(15);
    expect(scene.jointCount).toBe(14);
    expect(scene.contacts.length / CONTACT_FLOATS).toBe(89);
    for (let o = 0; o < joints.length; o += JOINT_FLOATS) {
        const occupied = used.get(joints[o + 3]) ?? new Set<number>();
        for (const body of [joints[o], joints[o + 1]]) {
            expect(occupied.has(body)).toBe(false);
            occupied.add(body);
        }
        used.set(joints[o + 3], occupied);
        expect(scene.colors.includes(joints[o + 3])).toBe(true);
    }
    for (let o = 0; o < scene.contacts.length; o += CONTACT_FLOATS) {
        const a = scene.contacts[o],
            b = scene.contacts[o + 1];
        expect(scene.contacts[o + 2]).toBe(NO_ID);
        expect(a).toBeLessThan(b);
        if (a === 0) continue;
        expect(bones[a - 1].parent).not.toBe(b - 1);
        expect(bones[b - 1].parent).not.toBe(a - 1);
        expect(bones[a - 1].negGroup && bones[b - 1].negGroup).toBe(false);
        expect(new Set([a, b])).not.toEqual(new Set([7, 9]));
    }
});
