import { expect, test } from "bun:test";
import { colorJoints } from "../src";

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
